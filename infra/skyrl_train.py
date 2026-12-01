"""Train Qwen3.5-9B with GRPO on single context edits, scored by the teacher (SkyRL, one Modal node).

    uv run modal deploy infra/reward.py                                   # the reward service, once
    uv run modal run infra/teacher_check.py::pool --name <run of episodes> --pool <pool> --setup <setup>
    uv run modal run --detach infra/skyrl_train.py::main --run <name> --pool <pool> --steps 10 --groups 32
    uv run modal run infra/skyrl_train.py::status --run <name>

One training step: take `groups` contexts from the pool, sample 8 replies to each from the current
policy, score every reply with the teacher, and do one GRPO update on the 8 x `groups` rows. The
generator that runs inside SkyRL is infra/skyrl_clm/main.py. The reward comes from the deployed
`teachclm-reward` function; the trainer reaches it through a small relay in this process, which
also holds the gold data (it arrives here as a function argument and is never written to disk).

Everything a run produces is under /runs/train/<run>/ on the volume teachclm-bcp-runs:
train.log, logs/groups.jsonl (every group of every step, with scores) and adapters/step_NNNN/
(the LoRA adapter after that step, in the form the vLLM engine loads).

Settings follow the paper's recipe (Appendix E) where it applies: clip range [0.2, 0.28], KL
weight 0.01, truncated importance sampling, weight decay 0.1, temperature 0.7, top-p 0.95, up to
4,096 new tokens. Ours: LoRA rank 32 at learning rate 1e-5, groups of 8 replies to one context,
and groups whose scores span less than the grader's noise (0.05) are left out of the loss.
"""

import json
import os

import modal

SKYRL_REPO = "https://github.com/NovaSky-AI/SkyRL.git"
SKYRL_COMMIT = "8adc1e53465e2766ac8e8f5ec652e633d17e2279"  # tag skyrl-v0.4.0
BASE_IMAGE = (
    "novaskyai/skyrl-train-ray-2.57.0-py3.12-cu13.0"
    "@sha256:609b7df001fa41a657d1d6a3607cb78af9290208d2f3397e4c7ce7182ec1d622"
)
REPO_DIR = "/root/SkyRL"
PY = f"{REPO_DIR}/.venv/bin/python"
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"   # as infra/serve_vllm.py
RUNS = "/runs"
RELAY_PORT = 8765
MINUTES = 60

# The same layers as infra/skyrl_smoke.py, so the built image is shared; then our generator.
image = (
    modal.Image.from_registry(BASE_IMAGE)
    .run_commands(
        f"git clone {SKYRL_REPO} {REPO_DIR} && cd {REPO_DIR} && git checkout {SKYRL_COMMIT}",
        f"cd {REPO_DIR} && uv sync --frozen --extra fsdp --python 3.12",
    )
    .env({"HF_HOME": "/root/.cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_dir("infra/skyrl_clm", f"{REPO_DIR}/skyrl_clm")
)

app = modal.App("teachclm-skyrl-train")
runs = modal.Volume.from_name("teachclm-bcp-runs")
hf_cache = modal.Volume.from_name("teachclm-skyrl-hf-cache", create_if_missing=True)


def overrides(steps: int, groups: int, gpus: int, lr: float, rank: int, out: str, pool_path: str, colocate: bool,
              engine_share: float, adapter_every: int) -> list[str]:
    policy_gpus = gpus if colocate else max(gpus - 1, 1)
    engines = gpus if colocate else 1
    return [
        # --- the model (Qwen3.5 flags from SkyRL's own example, as in infra/skyrl_smoke.py) ---
        f"trainer.policy.model.path={MODEL}",
        "trainer.policy.language_model_only=true",
        "trainer.ref.language_model_only=true",
        "generator.inference_engine.language_model_only=true",
        "trainer.remove_microbatch_padding=false",
        f"trainer.policy.model.lora.rank={rank}",
        f"trainer.policy.model.lora.alpha={rank}",
        # --- GRPO, with the paper's loss settings ---
        "trainer.algorithm.advantage_estimator=grpo",
        "trainer.algorithm.eps_clip_low=0.2",
        "trainer.algorithm.eps_clip_high=0.28",
        "trainer.algorithm.use_kl_loss=true",
        "trainer.algorithm.kl_loss_coef=0.01",
        "trainer.algorithm.off_policy_correction.tis_ratio_type=token",
        "trainer.algorithm.zero_variance_filter=true",          # groups with nothing to learn from
        "trainer.algorithm.zero_variance_filter_tol=0.05",      # ... up to the grader's noise
        f"trainer.policy.optimizer_config.lr={lr}",
        "trainer.policy.optimizer_config.weight_decay=0.1",
        # --- one step: `groups` contexts x 8 replies, one update ---
        f"trainer.train_batch_size={groups}",
        f"trainer.policy_mini_batch_size={groups}",
        "generator.n_samples_per_prompt=8",
        "trainer.micro_forward_batch_size_per_gpu=1",
        "trainer.micro_train_batch_size_per_gpu=1",
        "trainer.update_epochs_per_batch=1",
        "trainer.epochs=1",
        f"trainer.max_training_steps={steps}",
        "data.dataloader.num_workers=0",
        # --- sampling as in the harness and the paper ---
        "generator.sampling_params.temperature=0.7",
        "generator.sampling_params.top_p=0.95",
        "generator.sampling_params.max_generate_length=4096",
        "generator.sampling_params.logprobs=1",
        "generator.max_turns=1",
        "trainer.max_prompt_length=28672",
        "generator.max_input_length=28672",
        "trainer.algorithm.max_seq_len=32768",
        # --- placement on this node ---
        "trainer.strategy=fsdp",
        f"trainer.placement.colocate_all={'true' if colocate else 'false'}",
        f"trainer.placement.policy_num_gpus_per_node={policy_gpus}",
        f"trainer.placement.ref_num_gpus_per_node={policy_gpus}",
        "generator.inference_engine.backend=vllm",
        "generator.inference_engine.run_engines_locally=true",
        f"generator.inference_engine.num_engines={engines}",
        "generator.inference_engine.tensor_parallel_size=1",
        f"generator.inference_engine.gpu_memory_utilization={engine_share}",
        f"generator.inference_engine.engine_init_kwargs.revision={REVISION}",
        "generator.inference_engine.engine_init_kwargs.max_model_len=32768",
        # --- ours ---
        f"generator.pool_path={pool_path}",
        f"generator.reward_url=http://127.0.0.1:{RELAY_PORT}",
        f"generator.log_dir={out}/logs",
        f"generator.adapter_dir={out}/adapters",
        f"generator.adapter_every={adapter_every}",
        # --- no evaluation or full checkpoints (the adapters are kept by the generator) ---
        "trainer.eval_before_train=false",
        "trainer.eval_interval=-1",
        "trainer.ckpt_interval=-1",
        "trainer.hf_save_interval=-1",
        "trainer.resume_mode=none",
        "trainer.logger=console",
        "trainer.project_name=teachclm",
        "trainer.run_name=edit-groups",
        "trainer.log_path=/tmp/skyrl-logs",
        "trainer.ckpt_path=/tmp/skyrl-ckpts",
        "trainer.export_path=/tmp/skyrl-exports",
    ]


def _relay(contexts: dict, gold: dict):
    """A local HTTP server the generator posts {uid, replies} to; it adds the context and the gold
    data and calls the deployed reward function."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    score = modal.Function.from_name("teachclm-reward", "score")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                context = contexts[body["uid"]]
                known = gold[context["query_id"]]
                result = score.remote({k: context[k] for k in ("messages", "prompt_tokens", "commands")},
                                      {"query": known["query"], "answer": known["answer"]}, known["oracle"], body["replies"])
            except Exception as exc:  # noqa: BLE001 - reported to the generator, which leaves the group out
                result = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            payload = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", RELAY_PORT), Handler)
    server.daemon_threads = True
    return server


@app.function(image=image, gpu="H200", timeout=24 * 60 * MINUTES, cpu=16, memory=131072,
              volumes={RUNS: runs, "/root/.cache/huggingface": hf_cache}, max_containers=4)
def train(run: str, pool: str, gold: dict, flags: list[str], limit: int = 0) -> dict:
    import glob
    import shutil
    import subprocess
    import threading
    import time

    out = f"{RUNS}/train/{run}"
    os.makedirs(f"{out}/logs", exist_ok=True)
    os.chdir(REPO_DIR)
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True, check=True)

    # ---- the pool: every part written by infra/teacher_check.py::pool
    runs.reload()
    contexts: dict = {}
    for part in sorted(glob.glob(f"{RUNS}/pools/{pool}/part-*.jsonl")):
        with open(part, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["query_id"] in gold:
                    contexts[row["uid"]] = row
    uids = sorted(contexts)[:limit or None]
    contexts = {uid: contexts[uid] for uid in uids}
    with open("/tmp/pool.jsonl", "w", encoding="utf-8") as f:
        for uid in uids:
            row = contexts[uid]
            f.write(json.dumps({"uid": uid, "messages": row["messages"]}, ensure_ascii=False) + "\n")
    print(f"POOL {pool}: {len(uids)} contexts from {len({c['query_id'] for c in contexts.values()})} questions", flush=True)

    server = _relay(contexts, gold)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    cmd = [PY, "-m", "skyrl_clm.main", *flags]
    print("RUN:", " ".join(cmd), flush=True)
    env = {**os.environ, "SKYRL_DUMP_INFRA_LOG_TO_STDOUT": "1"}
    started = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)

    peak: dict = {}

    def save() -> None:                       # the volume shows the run's state while it goes
        ticks = 0
        while proc.poll() is None:
            time.sleep(30)
            ticks += 1
            used = subprocess.run("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits", shell=True,
                                  capture_output=True, text=True, check=False).stdout
            for line in used.strip().splitlines():
                index, mib = (part.strip() for part in line.split(","))
                peak[index] = max(peak.get(index, 0), int(mib))
            if ticks % 4 == 0:
                try:
                    runs.commit()
                except Exception as exc:  # noqa: BLE001
                    print("commit failed:", exc, flush=True)

    threading.Thread(target=save, daemon=True).start()
    with open(f"{out}/train.log", "a", encoding="utf-8") as log:
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            if "trainer/global_step" in line:
                log.write(f"GPU_PEAK_MIB so far (sampled every 30 s): {json.dumps(peak)}\n")
            log.flush()
        log.write(f"GPU_PEAK_MIB at the end: {json.dumps(peak)}\n")
    code = proc.wait()
    sync = next((flag.split("=", 1)[1] for flag in flags if flag.startswith("trainer.policy.model.lora.lora_sync_path=")),
                "/tmp/skyrl_lora_sync")
    if code == 0 and os.path.isdir(sync):
        shutil.copytree(sync, f"{out}/adapters/final", dirs_exist_ok=True)
    if code != 0:
        for path in glob.glob("/tmp/skyrl-logs/*.log"):
            print(f"===== tail {path} =====")
            subprocess.run(["tail", "-n", "150", path], check=False)
    runs.commit()
    return {"returncode": code, "minutes": round((time.time() - started) / 60, 1), "contexts": len(uids), "gpu_peak_mib": peak}


@app.function(image=modal.Image.debian_slim(python_version="3.12"), volumes={RUNS: runs}, timeout=10 * MINUTES)
def state(run: str, tail: int = 40) -> dict:
    """What a run has written so far: per step, the reward statistics of its groups; the log's tail."""
    import collections
    import statistics

    runs.reload()
    out = f"{RUNS}/train/{run}"
    steps: dict = collections.defaultdict(list)
    groups_file = f"{out}/logs/groups.jsonl"
    if os.path.exists(groups_file):
        with open(groups_file, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                steps[row["step"]].append(row)
    summary = []
    for step in sorted(steps):
        rows = steps[step]
        totals = [[r["total"] for r in g["replies"]] for g in rows if g["replies"]]
        flat = [t for group in totals for t in group if t is not None]
        spans = [max(t for t in group if t is not None) - min(t for t in group if t is not None)
                 for group in totals if any(t is not None for t in group)]
        kinds = collections.Counter(r["kind"] for g in rows if g["replies"] for r in g["replies"])
        summary.append({
            "step": step, "groups": len(rows), "groups_failed": sum(bool(g["error"]) for g in rows),
            "mean_reward": round(statistics.mean(flat), 3) if flat else None,
            "share_zero": round(sum(t == 0 for t in flat) / max(len(flat), 1), 3),
            "groups_span_above_0.05": sum(s > 0.05 for s in spans), "no_verdict": sum(t is None for g in totals for t in g),
            "kinds": dict(kinds), "mean_prompt_tokens": round(statistics.mean(g["prompt_tokens"] for g in rows)),
            "mean_response_tokens": round(statistics.mean(t for g in rows for t in g["response_tokens"])),
            "max_group_seconds": max(g["total_seconds"] for g in rows),
            "teacher_input_tokens": sum((g.get("usage") or {}).get("input", 0) for g in rows),
            "teacher_output_tokens": sum((g.get("usage") or {}).get("output", 0) for g in rows),
        })
    log = []
    if os.path.exists(f"{out}/train.log"):
        with open(f"{out}/train.log", encoding="utf-8", errors="replace") as f:
            log = f.readlines()[-tail:]
    adapters = sorted(os.listdir(f"{out}/adapters")) if os.path.isdir(f"{out}/adapters") else []
    return {"steps": summary, "adapters": adapters, "log_tail": [line.rstrip()[:400] for line in log]}


def _gold() -> dict:
    """Question, answer and oracle text of every training question (not held out, not validation)."""
    from pathlib import Path

    from teachclm.tasks import browsecomp
    from teachclm.teacher import bcp

    evidence, gold_docs = bcp.load_qrels()
    apart = browsecomp.held_out() | browsecomp.validation()
    rows = [json.loads(line) for line in Path("third_party/BrowseComp-Plus/data/questions.jsonl").read_text().splitlines() if line.strip()]
    return {str(r["query_id"]): {"query": r["query"], "answer": r["answer"],
                                 "oracle": bcp.oracle(r["query"], r["answer"], evidence.get(str(r["query_id"]), ()),
                                                      gold_docs.get(str(r["query_id"]), ()))}
            for r in rows if str(r["query_id"]) not in apart}


@app.local_entrypoint()
def main(run: str, pool: str, steps: int = 1, groups: int = 4, gpus: int = 1, lr: float = 1e-5, rank: int = 32,
         colocate: bool = True, engine_share: float = 0.4, adapter_every: int = 5, limit: int = 0, extra: str = "",
         ckpt_every: int = 0):
    """`--extra "key=value key=value"` adds or replaces SkyRL settings. With more than one GPU and
    `--no-colocate`, one GPU serves the engine and the rest train. `--ckpt-every N` writes SkyRL's
    full checkpoint to the volume every N steps (the last one is kept) and resumes from it if the
    container is restarted."""
    out = f"{RUNS}/train/{run}"
    flags = overrides(steps, groups, gpus, lr, rank, out, "/tmp/pool.jsonl", colocate, engine_share, adapter_every)
    if ckpt_every:
        extra = (f"trainer.ckpt_interval={ckpt_every} trainer.ckpt_path={out}/ckpt trainer.max_ckpts_to_keep=1 "
                 f"trainer.resume_mode=latest {extra}")
    for item in extra.split():
        key = item.split("=", 1)[0]
        flags = [flag for flag in flags if flag.split("=", 1)[0] != key] + [item]
    size = {"gpu": f"H200:{gpus}", "cpu": 8 * gpus + 8, "memory": 65536 * gpus + 65536} if gpus > 1 else {"gpu": "H200"}
    result = train.with_options(**size).remote(run, pool, _gold(), flags, limit)
    print("TRAIN_RESULT", json.dumps(result))


@app.local_entrypoint()
def status(run: str, tail: int = 30):
    result = state.remote(run, tail)
    for row in result["steps"]:
        print(json.dumps(row))
    print("adapters:", result["adapters"])
    print("\n".join(result["log_tail"]))
