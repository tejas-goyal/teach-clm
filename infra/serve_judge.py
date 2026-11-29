"""Qwen3.6-27B behind a vLLM server on Modal: the judge for the paper's zero-shot BrowseComp-Plus numbers.

The paper judges with a Qwen 27B model at temperature 0 and the BrowseComp-Plus grading template
(it writes "Qwen3.5-27B"; we read that as Qwen3.6-27B, the 27B it uses everywhere else).

    uv run modal run infra/serve_judge.py::download    # once: 56 GB of weights onto the volume
    uv run modal deploy infra/serve_judge.py            # one H200, scales to zero when idle
    uv run python -m teachclm.tasks.browsecomp judge runs/bcp/figure17 --model qwen36-27b \
        --api-base https://<workspace>--teachclm-judge-serve.us-east.modal.run/v1

Requests need `Authorization: Bearer $TEACHCLM_API_KEY`, as for infra/serve_vllm.py.
"""

import os
import subprocess

import modal

MODEL = "Qwen/Qwen3.6-27B"
REVISION = "1cda14dd71a3f47115850eb790f416f165da1cb5"
SERVED_NAME = "qwen36-27b"
MAX_MODEL_LEN = 16384        # a judge prompt is the question, the answer file and the template
PORT = 8000
MINUTES = 60

app = modal.App("teachclm-judge")

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.33.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

hf_cache = modal.Volume.from_name("teachclm-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("teachclm-vllm-cache", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache}


@app.function(image=image, volumes=VOLUMES, timeout=120 * MINUTES, cpu=8, memory=16384)
def download():
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, revision=REVISION)
    hf_cache.commit()
    print("downloaded", MODEL, REVISION)


@app.function(
    image=image,
    gpu="H200",                # 56 GB of weights plus activations do not fit an 80 GB H100
    max_containers=1,
    scaledown_window=5 * MINUTES,
    timeout=60 * MINUTES,
    volumes=VOLUMES,
    secrets=[modal.Secret.from_name("teachclm-api-key")],
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=PORT, startup_timeout=30 * MINUTES)
def serve():
    subprocess.Popen([
        "vllm", "serve", MODEL,
        "--revision", REVISION,
        "--served-model-name", SERVED_NAME,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--max-model-len", str(MAX_MODEL_LEN),
        "--api-key", os.environ["TEACHCLM_API_KEY"],
        "--reasoning-parser", "qwen3",
        "--language-model-only",
    ])
