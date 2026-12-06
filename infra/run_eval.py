"""Run a task x policy grid of agent episodes on Modal, results as JSONL on a volume.

    uv run modal run infra/run_eval.py --config configs/m5_grid.yaml
    uv run modal run infra/run_eval.py --config configs/m5_grid.yaml --summary-only

A grid config names the episode function (import path), the policies, the task files and how
many tasks per file. Every (policy, task) pair runs once; results go to the `teachclm-runs`
volume under <run_name>/<policy>/<task file stem>/<shard>.jsonl, one JSON object per episode
(one file per shard, so containers never write the same file). Re-running
the same config skips episodes that are already there, so a crashed or stopped grid resumes.

Episode function contract (async):
    episode(task: Mem1Task, policy: str, *, lm, retriever_url: str, cfg: dict) -> dict
returning at least: task_id, policy, n, score, success. Anything else it returns (FLOPs, edit
records, per-call token counts, stop reason) is stored as is.

The model server (infra/serve_vllm.py) and retriever (infra/retriever.py) must be deployed in the
same Modal workspace; raise TEACHCLM_VLLM_MAX before big grids so episodes spread over GPUs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

MINUTES = 60
CLM_PIN = "clm @ git+https://github.com/facebookresearch/context-language-models.git@4831982"
ROOT = Path(__file__).parent.parent

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install("transformers>=4.57,<6", "tiktoken>=0.7", "pyyaml>=6", "pydantic>=2", "python-dotenv>=1",
                    "numpy<3", "pytest>=8", "jinja2>=3.1")
    .run_commands(f"pip install --no-deps '{CLM_PIN}'")
    .env({"HF_HOME": "/root/.cache/huggingface", "PYTHONUNBUFFERED": "1"})
)


def with_local_code(img: modal.Image) -> modal.Image:
    """Local files go last (Modal mounts them at container start instead of rebuilding)."""
    return (img.add_local_python_source("teachclm", "infra").add_local_dir(ROOT / "data", "/root/data")
            .add_local_dir(ROOT / "configs", "/root/configs"))


image = with_local_code(base_image)

app = modal.App("teachclm-eval")
runs = modal.Volume.from_name("teachclm-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("teachclm-hf-cache", create_if_missing=True)


def _load_fn(path: str):
    import importlib

    module, _, attr = path.partition(":")
    return getattr(importlib.import_module(module), attr)


@app.function(image=image, volumes={"/runs": runs, "/root/.cache/huggingface": hf_cache},
              secrets=[modal.Secret.from_name("teachclm-api-key")],
              cpu=4, memory=8192, timeout=120 * MINUTES, max_containers=32)
def run_shard(cfg: dict, items: list[dict]) -> list[dict]:
    """Run episodes concurrently in one container; append each result to its JSONL as it finishes."""
    import asyncio
    import traceback
    import uuid

    shard_id = uuid.uuid4().hex[:12]

    from teachclm.agent.lm import VllmCompletions
    from teachclm.tasks.mem1_qa import Mem1Task

    episode = _load_fn(cfg["episode_fn"])
    lm = VllmCompletions(cfg["vllm_url"], model=cfg.get("served_model", "qwen35-9b"), temperature=cfg["temperature"],
                         top_p=cfg["top_p"], concurrency=cfg.get("concurrency", 16))

    async def one(item, sem):
        task = Mem1Task.from_dict(item["task"])
        async with sem:
            try:
                res = await episode(task, item["policy"], lm=lm, retriever_url=cfg["retriever_url"], cfg=cfg)
                if not isinstance(res, dict):
                    raise TypeError(f"episode returned {type(res).__name__}, not dict")
            except Exception as exc:
                res = {"task_id": task.id, "policy": item["policy"], "n": task.n, "score": 0.0,
                       "success": False, "error": f"{type(exc).__name__}: {exc}",
                       "traceback": traceback.format_exc()[-2000:]}
        res["file"] = item["file"]
        out = Path("/runs") / cfg["run_name"] / item["policy"] / item["file"] / f"{shard_id}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")
        return {k: res.get(k) for k in ("task_id", "policy", "n", "file", "score", "success", "error")}

    async def committer(stop: asyncio.Event):
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=30)
            except asyncio.TimeoutError:
                pass
            await runs.commit.aio()

    async def main():
        sem = asyncio.Semaphore(cfg.get("concurrency", 16))
        stop = asyncio.Event()
        bg = asyncio.create_task(committer(stop))
        try:
            return await asyncio.gather(*[one(i, sem) for i in items])
        finally:
            stop.set()
            await bg

    return asyncio.run(main())


@app.function(image=image, volumes={"/runs": runs})
def done_ids(run_name: str) -> dict:
    """{policy/file: [task ids already finished]} for resuming."""
    out = {}
    base = Path("/runs") / run_name
    for f in base.glob("*/*/*.jsonl") if base.exists() else []:
        ids = []
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not d.get("error"):
                ids.append(d["task_id"])
        out.setdefault(f"{f.parent.parent.name}/{f.parent.name}", []).extend(ids)
    return out


@app.function(image=image, volumes={"/runs": runs})
def collect(run_name: str) -> list[dict]:
    best: dict[tuple, dict] = {}  # one row per (policy, file, task): a success over an error, else the last
    for f in sorted((Path("/runs") / run_name).glob("*/*/*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            row = {k: d.get(k) for k in ("task_id", "policy", "n", "file", "score", "success", "error",
                                         "cache_aware_flops", "n_calls", "n_edits", "stop_reason",
                                         "completion_tokens", "prompt_tokens")}
            key = (row["policy"], row["file"], row["task_id"])
            if key not in best or not row.get("error") or best[key].get("error"):
                best[key] = row
    return list(best.values())


def summarize(rows: list[dict]) -> str:
    from collections import defaultdict

    cells = defaultdict(list)
    for r in rows:
        cells[(r["policy"], r["file"])].append(r)
    lines = [f"{'policy':<12}{'tasks':<24}{'eps':>5}{'err':>5}{'score':>8}{'success':>9}{'GFLOPs':>12}{'edits':>7}"]
    for (policy, file), rs in sorted(cells.items()):
        ok = [r for r in rs if not r.get("error")]
        mean = lambda k: sum(r.get(k) or 0 for r in ok) / max(len(ok), 1)
        lines.append(f"{policy:<12}{file:<24}{len(ok):>5}{len(rs) - len(ok):>5}{mean('score'):>8.3f}"
                     f"{mean('success'):>9.3f}{mean('cache_aware_flops') / 1e9:>12.1f}{mean('n_edits'):>7.2f}")
    return "\n".join(lines)


@app.local_entrypoint()
def main(config: str, summary_only: bool = False, shard_size: int = 16, limit: int = 0, allow_dirty: bool = False):
    import yaml
    from dotenv import load_dotenv

    from teachclm.tasks.mem1_qa import load_tasks

    load_dotenv()
    cfg = yaml.safe_load(Path(config).read_text())
    if cfg.get("prompt_addendum_file"):  # extra CLM prompt text (e.g. Sahil's compact-early advice), sent inline
        cfg["prompt_addendum"] = (ROOT / cfg["prompt_addendum_file"]).read_text(encoding="utf-8").strip()
    run_name = cfg["run_name"]
    stems = [Path(f).stem for f in cfg["task_files"]]
    assert len(set(stems)) == len(stems), "task files must have distinct names"
    assert all("/" not in p and p for p in cfg["policies"]), "policy names must not contain '/'"
    if not summary_only:
        import subprocess

        from teachclm.rl.qwen_chat import REVISION

        cfg["git_sha"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                        cwd=ROOT).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "teachclm", "infra"], capture_output=True,
                               text=True, cwd=ROOT).stdout.strip()
        if dirty and not allow_dirty:
            raise SystemExit("uncommitted changes in teachclm/ or infra/: commit first (or --allow-dirty for a smoke test)")
        cfg["git_sha"] += "+dirty" if dirty else ""
        cfg["model_revision"] = REVISION
        cfg["vllm_url"] = modal.Function.from_name(cfg.get("vllm_app", "teachclm-vllm"), "serve").get_web_url()
        cfg["retriever_url"] = modal.Cls.from_name(cfg.get("retriever_app", "teachclm-retriever"), "Retriever")().web.get_web_url()
        done = done_ids.remote(run_name)
        items = []
        for policy in cfg["policies"]:
            for file in cfg["task_files"]:
                stem = Path(file).stem
                have = set(done.get(f"{policy}/{stem}", []))
                off = int(cfg.get("task_offset", 0))  # skip the first tasks (e.g. a second snapshot batch)
                tasks = load_tasks(ROOT / file)[off: off + cfg["tasks_per_file"]]
                if limit:
                    tasks = tasks[:limit]
                items += [{"policy": policy, "file": stem, "task": t.to_dict()} for t in tasks if t.id not in have]
        print(f"{run_name}: {len(items)} episodes to run ({sum(len(v) for v in done.values())} already done)")
        shards = [items[i:i + shard_size] for i in range(0, len(items), shard_size)]
        n_err = n_failed_shards = 0
        for res in run_shard.map([cfg] * len(shards), shards, return_exceptions=True):
            if isinstance(res, BaseException):
                n_failed_shards += 1
                print(f"shard failed: {type(res).__name__}: {str(res)[:200]}")
                continue
            n_err += sum(1 for r in res if r.get("error"))
        print(f"finished; {n_err} episodes errored, {n_failed_shards} shards failed (re-run to resume)")
    rows = collect.remote(run_name)
    print(summarize(rows))
