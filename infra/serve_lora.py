"""Qwen3.5-9B with trained LoRA adapters, for evaluating checkpoints with the usual episode runner.

    uv run modal deploy infra/serve_lora.py
    TEACHCLM_MAX_CONTAINERS=4 TEACHCLM_TARGET_INPUTS=24 uv run modal deploy infra/serve_lora.py    # for a big eval

The same server as infra/serve_vllm.py (same vLLM version, model revision and flags), plus every
adapter listed in ADAPTERS, read from the volume teachclm-bcp-runs where infra/skyrl_train.py
leaves them (/runs/train/<run>/adapters/<step>). A request names the adapter as its model, e.g.
`openai/short10-step_0010`; the base model stays available as `qwen35-9b`.

Which adapters to load is set at deploy time:  TEACHCLM_ADAPTERS="short10/step_0005,short10/final"
"""

import os
import subprocess

import modal

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SERVED_NAME = "qwen35-9b"
MAX_MODEL_LEN = 65536
PORT = 8000
MINUTES = 60
RUNS = "/runs"
ADAPTERS = [a for a in os.environ.get("TEACHCLM_ADAPTERS", "").split(",") if a]      # "<run>/<step folder>"
RANK = int(os.environ.get("TEACHCLM_LORA_RANK", "32"))

app = modal.App("teachclm-vllm-lora")

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.33.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "TEACHCLM_ADAPTERS": ",".join(ADAPTERS), "TEACHCLM_LORA_RANK": str(RANK)})
)

hf_cache = modal.Volume.from_name("teachclm-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("teachclm-vllm-cache", create_if_missing=True)
runs = modal.Volume.from_name("teachclm-bcp-runs")


def adapter_name(adapter: str) -> str:
    """`short10/step_0010` is served as `short10-step_0010`."""
    return adapter.replace("/", "-")


@app.function(
    image=image,
    gpu=os.environ.get("TEACHCLM_GPU", "H100"),
    max_containers=int(os.environ.get("TEACHCLM_MAX_CONTAINERS", "1")),
    scaledown_window=5 * MINUTES,
    timeout=60 * MINUTES,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache, RUNS: runs},
    secrets=[modal.Secret.from_name("teachclm-api-key")],
)
@modal.concurrent(max_inputs=64, target_inputs=int(os.environ.get("TEACHCLM_TARGET_INPUTS", "64")))
@modal.web_server(port=PORT, startup_timeout=20 * MINUTES)
def serve():
    cmd = [
        "vllm", "serve", MODEL,
        "--revision", REVISION,
        "--served-model-name", SERVED_NAME,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--max-model-len", str(MAX_MODEL_LEN),
        "--api-key", os.environ["TEACHCLM_API_KEY"],
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
        "--language-model-only",
    ]
    if ADAPTERS:
        cmd += ["--enable-lora", "--max-lora-rank", str(RANK), "--max-loras", str(len(ADAPTERS)), "--lora-modules",
                *[f"{adapter_name(a)}={RUNS}/train/{a.split('/')[0]}/adapters/{a.split('/')[1]}" for a in ADAPTERS]]
    subprocess.Popen(cmd)
