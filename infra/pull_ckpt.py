"""Copy an exported LoRA checkpoint between Modal workspaces and write its eval config.

    uv run python infra/pull_ckpt.py armt-mem1-yash-main 60            # arm T, Tejas's lab -> Yash's
    uv run python infra/pull_ckpt.py armt-mem1-yash-main 60 --serve    # also deploy its LoRA server

Training runs on the lab workspace (profile `teel-lab-ace-ai`), evals on Yash's (`ylothe`, where the
retriever and the eval runner live). This downloads `teachclm-ckpts:/<arm>/<run>/export/global_step_<N>/policy`
from the source profile, uploads it to the same path on the destination profile, and writes
configs/eval_<run>_s<N>.yaml (same tasks and settings as the M5 grid and arm A's evals). With
--serve it deploys the adapter on its own vLLM app (`teachclm-vllm-<short>`), so evals of different
checkpoints never share a server. Then:

    uv run modal run infra/run_eval.py --config configs/eval_<run>_s<N>.yaml
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONFIG = """# Checkpoint eval: {run} step {step} ({arm}), on the M5 grid's 300 tasks and settings.
run_name: {run}-step{step}
episode_fn: teachclm.agent.loop:eval_episode
vllm_app: {app}
served_model: {served}
policies: [clm]
task_files:
  - data/mem1/eval_hotpotqa_n2.jsonl
  - data/mem1/eval_nq_n2.jsonl
  - data/mem1/eval_hotpotqa_n4.jsonl
  - data/mem1/eval_nq_n4.jsonl
  - data/mem1/eval_hotpotqa_n8.jsonl
  - data/mem1/eval_nq_n8.jsonl
tasks_per_file: 50
context_budget_tokens: 8192
reserve_tokens: 2048
temperature: 0.7
top_p: 0.95
concurrency: 8
"""


def modal(profile: str, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "MODAL_PROFILE": profile, "PYTHONIOENCODING": "utf-8", "MSYS_NO_PATHCONV": "1"}
    return subprocess.run(["uvx", "modal", *args], env=env, capture_output=True, text=True, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("step", type=int)
    ap.add_argument("--arm", default="arm-t")
    ap.add_argument("--src", default="teel-lab-ace-ai")
    ap.add_argument("--dst", default="ylothe")
    ap.add_argument("--serve", action="store_true")
    a = ap.parse_args()
    remote = f"{a.arm}/{a.run}/export/global_step_{a.step}/policy"
    tmp = Path(tempfile.mkdtemp(prefix="ckpt_"))
    try:
        r = modal(a.src, "volume", "get", "teachclm-ckpts", remote, str(tmp))
        files = [p for p in tmp.rglob("adapter_model.safetensors")]
        if r.returncode or not files:
            raise SystemExit(f"download failed: {r.stderr[-500:] or r.stdout[-500:]}")
        local = files[0].parent
        print("downloaded", local, sum(p.stat().st_size for p in local.iterdir()) // 2**20, "MB")
        r = modal(a.dst, "volume", "put", "--force", "teachclm-ckpts", str(local), remote)
        if r.returncode:
            raise SystemExit(f"upload failed: {r.stderr[-500:]}")
        print("uploaded to", a.dst, remote)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    short = a.run.replace("armt-mem1-yash-", "t").replace("arm-a-9b-", "a")[:20]
    app, served = f"teachclm-vllm-{short}-s{a.step}", f"{short}-s{a.step}"
    cfg = ROOT / "configs" / f"eval_{a.run}_s{a.step}.yaml"
    cfg.write_text(CONFIG.format(run=a.run, step=a.step, arm=a.arm, app=app, served=served), encoding="utf-8")
    print("wrote", cfg.relative_to(ROOT))
    if a.serve:
        env = {**os.environ, "MODAL_PROFILE": a.dst, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
               "MSYS_NO_PATHCONV": "1", "TEACHCLM_VLLM_APP": app, "TEACHCLM_VLLM_MAX": "4",
               "TEACHCLM_VLLM_LORA_MODULES": f"{served}=/ckpts/{remote}"}
        r = subprocess.run(["uv", "run", "modal", "deploy", "infra/serve_vllm.py"], env=env, cwd=ROOT,
                           capture_output=True, text=True)
        print("deploy:", "ok" if r.returncode == 0 else r.stderr[-500:])


if __name__ == "__main__":
    main()
