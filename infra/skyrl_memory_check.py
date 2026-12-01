"""How much GPU memory does one training pass of Qwen3.5-9B take at our sequence lengths?

Our training sequences are whole contexts (up to about 28,000 tokens) plus one reply. This loads the
model the way SkyRL's trainer does (its HFModelWrapper, language model only), runs one forward and
backward pass on a random sequence of each length with the loss on the last 1,000 tokens, and
reports the peak memory: LoRA and full fine-tuning, with and without gradient checkpointing.

    uv run modal run infra/skyrl_memory_check.py --gpu H200

The optimizer's own state is not allocated here; for full fine-tuning AdamW adds two more copies of
the weights on top of the peak reported.
"""

import json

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

# The same layers as infra/skyrl_smoke.py, so the built image is shared.
image = (
    modal.Image.from_registry(BASE_IMAGE)
    .run_commands(
        f"git clone {SKYRL_REPO} {REPO_DIR} && cd {REPO_DIR} && git checkout {SKYRL_COMMIT}",
        f"cd {REPO_DIR} && uv sync --frozen --extra fsdp --python 3.12",
    )
    .env({"HF_HOME": "/root/.cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

app = modal.App("teachclm-skyrl-memory-check")
hf_cache = modal.Volume.from_name("teachclm-skyrl-hf-cache", create_if_missing=True)

PROBE = r"""
import gc, json, sys, time
import torch
from huggingface_hub import snapshot_download
from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper

model_id, revision, out = sys.argv[1:4]
lengths = [int(x) for x in sys.argv[4].split(",")]
path = snapshot_download(model_id, revision=revision)
rows = []
gib = lambda n: round(n / 2**30, 1)

def load(rank):
    wrapper = HFModelWrapper(path, bf16=True, lora_rank=rank, lora_alpha=2 * rank if rank else 16,
                             target_modules="all-linear" if rank else None, language_model_only=True)
    model = wrapper.model.to("cuda")
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return wrapper, model, trainable, total

for rank in (32, 0):
    try:
        wrapper, model, trainable, total = load(rank)
    except Exception as error:
        rows.append({"mode": f"lora r={rank}" if rank else "full", "error": f"load: {type(error).__name__}: {error}"[:300]})
        continue
    weights = gib(torch.cuda.memory_allocated())
    vocab = model.get_input_embeddings().weight.shape[0]
    for checkpointing in (True, False):
        if checkpointing:
            wrapper.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        for length in lengths:
            row = {"mode": f"lora r={rank}" if rank else "full", "trainable_params": trainable, "total_params": total,
                   "weights_gib": weights, "gradient_checkpointing": checkpointing, "tokens": length}
            try:
                torch.cuda.reset_peak_memory_stats()
                ids = torch.randint(1000, vocab - 1000, (1, length), device="cuda")
                started = time.time()
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
                loss = torch.nn.functional.cross_entropy(logits[0, -1001:-1].float(), ids[0, -1000:])
                loss.backward()
                torch.cuda.synchronize()
                row.update(peak_gib=gib(torch.cuda.max_memory_allocated()), seconds=round(time.time() - started, 1),
                           loss_finite=bool(torch.isfinite(loss)))
            except torch.OutOfMemoryError:
                row["error"] = "out of memory"
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"[:300]
            model.zero_grad(set_to_none=True)
            del ids
            gc.collect(); torch.cuda.empty_cache()
            print("ROW", json.dumps(row), flush=True)
            rows.append(row)
    del wrapper, model
    gc.collect(); torch.cuda.empty_cache()
json.dump(rows, open(out, "w"))
"""


@app.function(image=image, gpu="H200", timeout=60 * 60, volumes={"/root/.cache/huggingface": hf_cache}, max_containers=1)
def probe(lengths: str) -> dict:
    import os
    import subprocess

    os.chdir(REPO_DIR)
    gpu = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                         capture_output=True, text=True).stdout.strip()
    with open("/tmp/probe.py", "w") as f:
        f.write(PROBE)
    done = subprocess.run([PY, "/tmp/probe.py", MODEL, REVISION, "/tmp/rows.json", lengths])
    rows = json.load(open("/tmp/rows.json")) if os.path.exists("/tmp/rows.json") else []
    return {"gpu": gpu, "returncode": done.returncode, "rows": rows}


@app.local_entrypoint()
def main(gpu: str = "H200", lengths: str = "8000,16000,28000", out: str = "runs/skyrl_memory_check.json"):
    result = probe.with_options(gpu=gpu).remote(lengths)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print("GPU:", result["gpu"], "| exit", result["returncode"])
    for r in result["rows"]:
        print(f"{r['mode']:12s} checkpointing {str(r.get('gradient_checkpointing')):5s} {r.get('tokens', ''):>6} tokens: "
              + (r["error"] if "error" in r else f"peak {r['peak_gib']} GiB (weights {r['weights_gib']}), {r['seconds']} s"))
    print("MEMORY_CHECK written:", out)
