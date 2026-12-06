"""Wikipedia-2018 dense retriever (the MEM1 / Search-R1 setup) on Modal.

e5-base-v2 queries against the flat (exact) index over 21M passages, top-k passages back.

    uv run modal run --detach infra/retriever.py::download   # once: ~70 GB onto the volume
    uv run modal run infra/retriever.py::to_fp16              # once: index vectors -> 32 GB fp16 file
    uv run modal deploy infra/retriever.py                    # HTTP service, scales to zero
    uv run modal run infra/retriever.py::check                # M1 exit check: latency + sanity
    uv run modal run infra/retriever.py::load_test            # throughput with many requests in flight

Search runs on one GPU: the 21M x 768 vectors (fp16, 32 GB) sit in GPU memory and a search is
an exact inner-product matmul + top-k, the same ranking as the FAISS flat index up to fp16
rounding. On 16 CPUs the flat index managed ~1.5 queries/s even with batching, too slow for
eval grids and RL rollouts. Concurrent requests are still merged into one batched search.

POST /retrieve {"queries": ["..."], "topk": 3} with `Authorization: Bearer $TEACHCLM_API_KEY`
-> {"result": [[{"id", "title", "text", "score"}, ...], ...]}
"""

import os

import modal

MINUTES = 60
DATA = "/data"
INDEX = f"{DATA}/e5_Flat.index"
CORPUS = f"{DATA}/wiki-18.jsonl"
OFFSETS = f"{DATA}/wiki-18.offsets.npy"
ENCODER = "intfloat/e5-base-v2"
ENCODER_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
VECTORS_FP16 = f"{DATA}/e5_vectors_fp16.npy"   # the flat index's vectors, written by to_fp16()
GPU = os.environ.get("TEACHCLM_RETRIEVER_GPU", "L40S")  # 48 GB: holds the 32 GB of vectors

# TEACHCLM_RETRIEVER_APP: deploy under another name (e.g. on a shared workspace that already has one)
APP_NAME = os.environ.get("TEACHCLM_RETRIEVER_APP", "teachclm-retriever")
app = modal.App(APP_NAME)
wiki = modal.Volume.from_name("teachclm-wiki18", create_if_missing=True)
hf_cache = modal.Volume.from_name("teachclm-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "faiss-cpu==1.16.0", "numpy<3", "huggingface_hub>=0.34", "hf_transfer",
        "transformers>=4.57,<6", "fastapi[standard]>=0.115",
        "torch", extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
)
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "numpy<3", "torch", "transformers>=4.57,<6", "fastapi[standard]>=0.115",
        "huggingface_hub>=0.34", "hf_transfer",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
)


@app.function(image=image, volumes={DATA: wiki}, timeout=180 * MINUTES, cpu=8, memory=16384)
def download():
    """Fetch the index parts and corpus, join/unpack them, and index passage offsets."""
    import gzip
    import shutil
    import tarfile

    import json

    import faiss
    import numpy as np
    from huggingface_hub import hf_hub_download

    if not os.path.exists(INDEX):
        parts = [
            hf_hub_download("PeterJinGo/wiki-18-e5-index", p, repo_type="dataset", local_dir=f"{DATA}/parts")
            for p in ("part_aa", "part_ab")
        ]
        with open(INDEX + ".tmp", "wb") as out:
            for p in parts:
                with open(p, "rb") as f:
                    shutil.copyfileobj(f, out, length=64 << 20)
        os.rename(INDEX + ".tmp", INDEX)
        shutil.rmtree(f"{DATA}/parts")
        wiki.commit()
    print("index bytes:", os.path.getsize(INDEX))

    if not os.path.exists(CORPUS):
        gz = hf_hub_download("PeterJinGo/wiki-18-corpus", "wiki-18.jsonl.gz", repo_type="dataset", local_dir=f"{DATA}/gz")
        with gzip.open(gz, "rb") as f, open(CORPUS + ".tmp", "wb") as out:
            shutil.copyfileobj(f, out, length=64 << 20)
        os.rename(CORPUS + ".tmp", CORPUS)
        shutil.rmtree(f"{DATA}/gz")
        wiki.commit()
    if tarfile.is_tarfile(CORPUS):
        # Despite its name, the upstream file is a gzipped tar holding one jsonl member.
        with tarfile.open(CORPUS) as tar:
            (member,) = [m for m in tar.getmembers() if m.isfile()]
            with tar.extractfile(member) as f, open(CORPUS + ".tmp", "wb") as out:
                shutil.copyfileobj(f, out, length=64 << 20)
        os.rename(CORPUS + ".tmp", CORPUS)
        if os.path.exists(OFFSETS):
            os.remove(OFFSETS)
        wiki.commit()
    print("corpus bytes:", os.path.getsize(CORPUS))

    if not os.path.exists(OFFSETS):
        offsets, pos = [], 0
        with open(CORPUS, "rb") as f:
            for line in f:
                offsets.append(pos)
                pos += len(line)
        np.save(OFFSETS, np.asarray(offsets, dtype=np.int64))
        wiki.commit()
    offsets = np.load(OFFSETS, mmap_mode="r")
    print("passages:", len(offsets))

    # Passage i must sit on line i, because FAISS returns row numbers.
    with open(CORPUS, "rb") as f:
        for i in (0, len(offsets) // 2, len(offsets) - 1):
            f.seek(int(offsets[i]))
            assert json.loads(f.readline())["id"] == str(i), f"line {i} does not hold passage {i}"
    index_rows = faiss.read_index(INDEX, faiss.IO_FLAG_MMAP).ntotal
    assert index_rows == len(offsets), f"index has {index_rows} vectors, corpus has {len(offsets)} passages"
    print("OK: corpus lines match index rows")


@app.function(image=image, volumes={DATA: wiki}, timeout=60 * MINUTES, cpu=8, memory=81920)
def to_fp16():
    """Write the flat index's vectors as one fp16 .npy (32 GB) for the GPU service. Run once."""
    import faiss
    import numpy as np

    if os.path.exists(VECTORS_FP16):
        print("already there:", os.path.getsize(VECTORS_FP16), "bytes")
        return
    index = faiss.read_index(INDEX)
    n, d = index.ntotal, index.d
    xb = faiss.rev_swig_ptr(index.get_xb(), n * d)
    xb = np.asarray(xb).reshape(n, d)
    out = np.lib.format.open_memmap(VECTORS_FP16 + ".tmp", mode="w+", dtype=np.float16, shape=(n, d))
    step = 1 << 20
    for i in range(0, n, step):
        out[i:i + step] = xb[i:i + step].astype(np.float16)
    out.flush()
    del out
    os.rename(VECTORS_FP16 + ".tmp", VECTORS_FP16)
    wiki.commit()
    check = np.load(VECTORS_FP16, mmap_mode="r")
    for i in (0, n // 2, n - 1):
        assert np.allclose(check[i].astype(np.float32), xb[i], atol=1e-3), i
    print(f"wrote {n} x {d} fp16 vectors ({os.path.getsize(VECTORS_FP16)} bytes)")


# Requests that arrive together are merged into one batched search (see Retriever._batch_loop).
BATCH_WAIT_S = 0.01      # after the first request of a batch arrives, wait this long for more
MAX_BATCH = 512          # queries per batched search
CHUNK_ROWS = 2_000_000   # vectors scored per matmul (bounds GPU memory per batch)
# Raise for big eval grids: TEACHCLM_RETRIEVER_MAX=4 uv run modal deploy infra/retriever.py
MAX_CONTAINERS = int(os.environ.get("TEACHCLM_RETRIEVER_MAX", "1"))


@app.cls(
    image=gpu_image,
    gpu=GPU,
    volumes={DATA: wiki, "/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("teachclm-api-key")],
    cpu=4,
    memory=32768,
    max_containers=MAX_CONTAINERS,
    scaledown_window=10 * MINUTES,   # loading 32 GB of vectors takes a few minutes
    timeout=10 * MINUTES,
    startup_timeout=40 * MINUTES,
)
@modal.concurrent(max_inputs=256)
class Retriever:
    @modal.enter()
    def load(self):
        import queue
        import threading
        import time

        import numpy as np
        import torch
        from transformers import AutoModel, AutoTokenizer

        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(ENCODER, revision=ENCODER_REVISION)
        self.enc = AutoModel.from_pretrained(ENCODER, revision=ENCODER_REVISION).eval().half().cuda()
        self.offsets = np.load(OFFSETS, mmap_mode="r")
        self.corpus_fd = os.open(CORPUS, os.O_RDONLY)   # read with os.pread: no shared file position
        self.corpus_size = os.fstat(self.corpus_fd).st_size
        vecs = np.load(VECTORS_FP16, mmap_mode="r")
        n, d = vecs.shape
        assert n == len(self.offsets), (n, len(self.offsets))
        self.vectors = torch.empty((n, d), dtype=torch.float16, device="cuda")
        step = 1 << 20
        for i in range(0, n, step):
            self.vectors[i:i + step] = torch.from_numpy(np.ascontiguousarray(vecs[i:i + step])).cuda()
        self.jobs = queue.Queue()
        threading.Thread(target=self._batch_loop, daemon=True).start()
        print(f"loaded {n} vectors onto the GPU in {time.time() - t0:.0f}s")

    def _batch_loop(self):
        """Merge queued requests into one index search; hand each request its own rows back."""
        import queue
        import time

        while True:
            jobs = [self.jobs.get()]
            n = len(jobs[0][0])
            deadline = time.monotonic() + BATCH_WAIT_S
            while n < MAX_BATCH:
                try:
                    job = self.jobs.get(timeout=max(0.0, deadline - time.monotonic()))
                except queue.Empty:
                    break
                jobs.append(job)
                n += len(job[0])
            try:
                rows = self.search([q for qs, _, _ in jobs for q in qs], max(k for _, k, _ in jobs))
                start = 0
                for qs, k, future in jobs:
                    future.set_result([r[:k] for r in rows[start:start + len(qs)]])
                    start += len(qs)
            except Exception as exc:  # never let one bad batch kill the loop
                for _, _, future in jobs:
                    if not future.done():
                        future.set_exception(exc)

    def _embed(self, queries):
        import torch

        batch = self.tok([f"query: {q}" for q in queries], padding=True, truncation=True,
                         max_length=256, return_tensors="pt")
        batch = batch.to("cuda")
        with torch.no_grad():
            hidden = self.enc(**batch).last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        emb = (hidden * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(emb, dim=-1).half()

    def _passage(self, idx):
        import json

        start = int(self.offsets[idx])
        end = int(self.offsets[idx + 1]) if idx + 1 < len(self.offsets) else self.corpus_size
        doc = json.loads(os.pread(self.corpus_fd, end - start, start))
        title, _, text = doc["contents"].partition("\n")
        return {"id": doc["id"], "title": title.strip('"'), "text": text}

    def search(self, queries, topk):
        """Exact inner-product top-k over all vectors, scored chunk by chunk on the GPU."""
        import torch

        with torch.no_grad():
            q = self._embed(queries)
            best_s = best_i = None
            for start in range(0, self.vectors.shape[0], CHUNK_ROWS):
                v, i = (q @ self.vectors[start:start + CHUNK_ROWS].T).float().topk(topk, dim=1)
                i = i + start
                if best_s is None:
                    best_s, best_i = v, i
                else:
                    best_s, pos = torch.cat([best_s, v], 1).topk(topk, dim=1)
                    best_i = torch.cat([best_i, i], 1).gather(1, pos)
            scores, ids = best_s.cpu().numpy(), best_i.cpu().numpy()
        return [
            [{**self._passage(i), "score": float(s)} for i, s in zip(row_ids, row_scores)]
            for row_ids, row_scores in zip(ids, scores)
        ]

    @modal.asgi_app()
    def web(self):
        import asyncio
        import concurrent.futures

        from fastapi import FastAPI, Header, HTTPException
        from pydantic import BaseModel

        api = FastAPI()

        class Query(BaseModel):
            queries: list[str]
            topk: int = 3

        @api.post("/retrieve")
        async def retrieve(q: Query, authorization: str = Header(default="")):
            if authorization != f"Bearer {os.environ['TEACHCLM_API_KEY']}":
                raise HTTPException(401, "bad or missing API key")
            if not q.queries:
                return {"result": []}
            future = concurrent.futures.Future()
            self.jobs.put((q.queries, q.topk, future))
            return {"result": await asyncio.wrap_future(future)}

        return api


def _client():
    """URL of the deployed service and a `post(queries) -> (result, seconds)` helper."""
    import json
    import time
    import urllib.request

    from dotenv import load_dotenv

    load_dotenv()
    url = modal.Cls.from_name("teachclm-retriever", "Retriever")().web.get_web_url()
    headers = {"Authorization": f"Bearer {os.environ['TEACHCLM_API_KEY']}", "Content-Type": "application/json"}

    def post(queries, topk=3):
        req = urllib.request.Request(f"{url}/retrieve", json.dumps({"queries": queries, "topk": topk}).encode(), headers)
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=45 * MINUTES) as resp:
            return json.load(resp)["result"], time.time() - t0

    return url, post


def _wait_until_up(post):
    """Loading the 65 GB index takes minutes; Modal answers 303 while the container is still starting."""
    import time
    import urllib.error

    start = time.time()
    while True:
        try:
            res, _ = post(["who wrote the novel Moby-Dick"])
            print(f"first answer after {time.time() - start:.0f}s (includes cold start)")
            return res
        except urllib.error.HTTPError as e:
            if e.code not in (303, 502, 503, 504) or time.time() - start > 45 * MINUTES:
                raise
            print(f"still starting ({e.code}) after {time.time() - start:.0f}s")


@app.local_entrypoint()
def check(max_latency: float = 2.0):
    """M1 exit check against the deployed service: sane results and warm single-query latency.

    Latency is measured from the caller, so it includes the network: from a laptop the same
    service measured 0.8-1.8 s per single query. Throughput under load is what matters for
    evals and RL; `load_test` measures that.
    """
    _, post = _client()
    res = _wait_until_up(post)
    for hit in res[0]:
        print(f"  {hit['score']:.3f} {hit['title']}: {hit['text'][:90]}")
    assert any("Melville" in h["text"] or "Moby" in h["title"] for h in res[0]), "top hits look wrong"

    times = [post([q])[1] for q in ("capital of Australia", "when did the Berlin Wall fall",
                                    "who discovered penicillin", "tallest mountain in Africa", "author of Dune")]
    print("warm latencies (s):", [round(t, 2) for t in times])
    assert max(times) < max_latency, f"warm latency above {max_latency} s"
    print("PASS: retriever")


@app.local_entrypoint()
def load_test(n: int = 256, concurrency: int = 64):
    """Throughput: n single-query requests, `concurrency` in flight at once (like parallel evals)."""
    import statistics
    import time
    from concurrent.futures import ThreadPoolExecutor

    _, post = _client()
    _wait_until_up(post)
    subjects = ["the Eiffel Tower", "penicillin", "the Berlin Wall", "Mount Kilimanjaro", "Dune",
                "the Apollo 11 mission", "the Treaty of Versailles", "Marie Curie", "the Great Fire of London",
                "the Nile", "Pride and Prejudice", "the Higgs boson", "Alan Turing", "the Panama Canal"]
    prefixes = ["who built", "when was", "where is", "what is known about", "history of", "who discovered"]
    queries = [f"{prefixes[i % len(prefixes)]} {subjects[i % len(subjects)]} {i}" for i in range(n)]

    t0 = time.time()
    with ThreadPoolExecutor(concurrency) as pool:
        results = list(pool.map(lambda q: post([q]), queries))
    wall = time.time() - t0
    lat = sorted(dt for _, dt in results)
    assert all(len(r[0]) == 3 for r, _ in results), "some request returned fewer than 3 passages"
    print(f"{n} requests, {concurrency} in flight: {wall:.1f}s wall, {n / wall:.1f} queries/s")
    print(f"latency p50 {statistics.median(lat):.2f}s  p95 {lat[int(0.95 * (n - 1))]:.2f}s  max {lat[-1]:.2f}s")
    print("serialized baseline was about 1 query/s")
