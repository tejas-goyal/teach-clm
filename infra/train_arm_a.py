"""Arm A (CLM recipe) training on Modal: SkyRL step-wise GRPO + LoRA with our generator.

    # M8 rewritten-context test: toy agent on Qwen3.5-0.8B, 3 steps, 1 GPU
    uv run modal run infra/train_arm_a.py

    # later: the real agent (rollout = the team's loop), bigger model and more GPUs
    uv run modal run infra/train_arm_a.py --model Qwen/Qwen3.5-2B --rollout <module:fn> --steps 20

Uses the same pinned SkyRL image as infra/skyrl_smoke.py, plus the CLM repo's light modules
(FLOPs, tool schema; installed without their heavy dependencies) and this repo's `teachclm`.
PASS (toy) = >=2 optimizer steps, finite loss, more training rows than trajectories, the
CLM step-bonus path ran, and some rows have prompts that do not extend the previous turn.
"""

from pathlib import Path

import modal

SKYRL_REPO = "https://github.com/NovaSky-AI/SkyRL.git"
SKYRL_COMMIT = "8adc1e53465e2766ac8e8f5ec652e633d17e2279"  # tag skyrl-v0.4.0, as in skyrl_smoke.py
BASE_IMAGE = (
    "novaskyai/skyrl-train-ray-2.57.0-py3.12-cu13.0"
    "@sha256:609b7df001fa41a657d1d6a3607cb78af9290208d2f3397e4c7ce7182ec1d622"
)
CLM_PIN = "clm @ git+https://github.com/facebookresearch/context-language-models.git@4831982"
REPO_DIR = "/root/SkyRL"
PY = f"{REPO_DIR}/.venv/bin/python"
SRC = "/root/teachclm_src"
MINUTES = 60

image = (
    modal.Image.from_registry(BASE_IMAGE)
    .run_commands(
        f"git clone {SKYRL_REPO} {REPO_DIR} && cd {REPO_DIR} && git checkout {SKYRL_COMMIT}",
        f"cd {REPO_DIR} && uv sync --frozen --extra fsdp --python 3.12",
    )
    .run_commands(f"uv pip install --python {PY} --no-deps '{CLM_PIN}'")
    .env({"HF_HOME": "/root/.cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": SRC})
    .add_local_dir(Path(__file__).parent.parent / "teachclm", f"{SRC}/teachclm")
)

app = modal.App("teachclm-arm-a")
hf_cache = modal.Volume.from_name("teachclm-skyrl-hf-cache", create_if_missing=True)
ckpts = modal.Volume.from_name("teachclm-ckpts", create_if_missing=True)

TOY_PROMPTS = [
    f"What is {a} + {b}? Reply with only the number." for a, b in
    [(2, 3), (7, 5), (10, 4), (6, 9), (12, 8), (3, 14), (9, 9), (20, 5),
     (11, 7), (4, 16), (13, 6), (8, 8), (15, 2), (5, 18), (17, 3), (1, 19)]
]


def _overrides(model, steps, data_dir, n_gpus, batch, n_samples, run_name):
    return [
        f"data.train_data=['{data_dir}/train.parquet']",
        f"data.val_data=['{data_dir}/train.parquet']",
        "environment.env_class=gsm8k",                 # unused by our generator; must be a registered env
        # --- arm A: step-wise GRPO, our generator emits one row per LM call ---
        "generator.step_wise_trajectories=true",
        "generator.merge_stepwise_output=false",
        "trainer.algorithm.advantage_estimator=grpo",
        "trainer.policy.model.lora.rank=32",
        "trainer.policy.model.lora.alpha=64",
        # --- Qwen3.5 ---
        f"trainer.policy.model.path={model}",
        "trainer.policy.language_model_only=true",
        "generator.inference_engine.language_model_only=true",
        "trainer.remove_microbatch_padding=false",
        "generator.chat_template_kwargs.enable_thinking=false",
        # --- placement: colocated FSDP trainer + vLLM on n_gpus ---
        "trainer.strategy=fsdp",
        "trainer.placement.colocate_all=true",
        f"trainer.placement.policy_num_gpus_per_node={n_gpus}",
        f"trainer.placement.ref_num_gpus_per_node={n_gpus}",
        "generator.inference_engine.backend=vllm",
        "generator.inference_engine.run_engines_locally=true",
        f"generator.inference_engine.num_engines={n_gpus}",
        "generator.inference_engine.tensor_parallel_size=1",
        "generator.inference_engine.weight_sync_backend=nccl",
        "generator.inference_engine.gpu_memory_utilization=0.5",
        # --- job size ---
        f"trainer.max_training_steps={steps}",
        "trainer.epochs=100",
        f"trainer.train_batch_size={batch}",
        f"trainer.policy_mini_batch_size={batch}",
        "trainer.micro_forward_batch_size_per_gpu=8",
        "trainer.micro_train_batch_size_per_gpu=4",
        "trainer.update_epochs_per_batch=1",
        f"generator.n_samples_per_prompt={n_samples}",
        "generator.batched=false",
        "generator.use_conversation_multi_turn=true",
        "generator.max_turns=50",   # multi-turn mode for SkyRL's config checks; our rollout owns the loop
        "trainer.max_prompt_length=512",
        "generator.max_input_length=2048",
        "generator.sampling_params.max_generate_length=64",
        "trainer.policy.optimizer_config.lr=1.0e-5",
        "trainer.algorithm.use_kl_loss=false",
        # --- no eval / wandb ---
        "trainer.eval_before_train=false",
        "trainer.eval_interval=-1",
        "trainer.ckpt_interval=-1",
        "trainer.hf_save_interval=-1",
        "trainer.resume_mode=null",
        "trainer.logger=console",
        "trainer.project_name=teachclm-arm-a",
        f"trainer.run_name={run_name}",
        "trainer.log_path=/tmp/skyrl-logs",
        "trainer.ckpt_path=/tmp/skyrl-ckpts",
        "trainer.export_path=/ckpts/arm-a",
    ]


@app.function(image=image, gpu="L40S", timeout=60 * MINUTES, max_containers=1,
              volumes={"/root/.cache/huggingface": hf_cache, "/ckpts": ckpts})
def train(model: str, steps: int, rollout: str, w_eff: float, batch: int, n_samples: int) -> dict:
    import os
    import re
    import subprocess
    import time

    data_dir = "/tmp/data/toy"
    os.makedirs(data_dir, exist_ok=True)
    rows = repr([{"prompt": [{"role": "user", "content": p}], "env_class": "gsm8k"} for p in TOY_PROMPTS])
    subprocess.run([PY, "-c", f"import pandas as pd; pd.DataFrame({rows}).to_parquet('{data_dir}/train.parquet')"],
                   check=True)

    env = {**os.environ, "SKYRL_DUMP_INFRA_LOG_TO_STDOUT": "1", "TEACHCLM_ROLLOUT": rollout,
           "TEACHCLM_W_EFF": str(w_eff), "PYTHONPATH": SRC}
    cmd = [PY, "-m", "teachclm.rl.stepwise_skyrl",
           *_overrides(model, steps, data_dir, 1, batch, n_samples, "toy-rewrite")]
    print("RUN:", " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=REPO_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    log = "".join(lines)

    num = r"(-?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf))"
    batch_num_seq = [int(x) for x in re.findall(r"batch_num_seq: (\d+)", log)]
    losses = [float(x) for x in re.findall(r"policy_loss['\"]?[:=]\s*" + num, log, flags=re.I)]
    bonus_lines = re.findall(r"CLM_STEP_BONUS n=(\d+) nonzero=(\d+) mean=(\S+)", log)
    non_prefix = [float(x) for x in re.findall(r"clm/frac_non_prefix_steps['\"]?[:=]\s*['\"]?" + num, log)]
    n_traj = batch * n_samples
    finite = bool(losses) and all(x == x and abs(x) != float("inf") for x in losses)
    result = {
        "returncode": rc,
        "wall_s": round(time.time() - t0, 1),
        "trajectories_per_step": n_traj,
        "batch_num_seq_per_step": batch_num_seq,
        "policy_losses": losses,
        "step_bonus_lines": bonus_lines,
        "frac_non_prefix_steps": non_prefix,
        "training_done": "Training done!" in log,
    }
    result["PASS"] = (
        rc == 0 and result["training_done"] and len(losses) >= 2 and finite
        and bool(batch_num_seq) and all(n > n_traj for n in batch_num_seq)
        and len(bonus_lines) >= 2
        and (not non_prefix or max(non_prefix) > 0)
    )
    print("ARM_A_RESULT", result, flush=True)
    return result


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3.5-0.8B", steps: int = 3, rollout: str = "teachclm.rl.toy:toy_rollout",
         w_eff: float = 0.25, batch: int = 4, n_samples: int = 4):
    result = train.remote(model, steps, rollout, w_eff, batch, n_samples)
    print("ARM_A_RESULT", result)
    print("PASS" if result["PASS"] else "FAIL")
