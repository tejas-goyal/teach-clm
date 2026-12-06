"""Arm A (CLM recipe) training on Modal: SkyRL step-wise GRPO + LoRA with our generator.

    # M8 rewritten-context test (done): toy agent on Qwen3.5-0.8B, 3 steps, 1 L40S
    uv run modal run infra/train_arm_a.py

    # MEM1 QA, real agent loop (teachclm.agent.loop) as the rollout
    uv run modal run infra/train_arm_a.py --task mem1 --model Qwen/Qwen3.5-9B --gpu H100:4 \\
        --steps 3 --batch 4 --n-samples 8 --n-questions 4 --budget 8192 --run-name a-test

Uses the same pinned SkyRL image as infra/skyrl_smoke.py, plus the CLM repo's light modules
(FLOPs, tool schema, context env; installed without their heavy dependencies), this repo's
`teachclm` and its MEM1 task files. MEM1 episodes search through the deployed retriever
(infra/retriever.py) in this workspace. Checkpoints (LoRA) go to the `teachclm-ckpts` volume.
"""

import json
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
ROOT = Path(__file__).parent.parent
MINUTES = 60

image = (
    modal.Image.from_registry(BASE_IMAGE)
    .run_commands(
        f"git clone {SKYRL_REPO} {REPO_DIR} && cd {REPO_DIR} && git checkout {SKYRL_COMMIT}",
        f"cd {REPO_DIR} && uv sync --frozen --extra fsdp --python 3.12",
    )
    .run_commands(f"uv pip install --python {PY} --no-deps '{CLM_PIN}'",
                  f"uv pip install --python {PY} 'tiktoken>=0.7' 'pyyaml>=6' 'python-dotenv>=1'")
    .env({"HF_HOME": "/root/.cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": SRC})
    .add_local_dir(ROOT / "teachclm", f"{SRC}/teachclm")
    .add_local_dir(ROOT / "data", f"{SRC}/data")
)

app = modal.App("teachclm-arm-a")
hf_cache = modal.Volume.from_name("teachclm-skyrl-hf-cache", create_if_missing=True)
ckpts = modal.Volume.from_name("teachclm-ckpts", create_if_missing=True)

TOY_PROMPTS = [
    f"What is {a} + {b}? Reply with only the number." for a, b in
    [(2, 3), (7, 5), (10, 4), (6, 9), (12, 8), (3, 14), (9, 9), (20, 5),
     (11, 7), (4, 16), (13, 6), (8, 8), (15, 2), (5, 18), (17, 3), (1, 19)]
]


def _arm(a: dict) -> str:
    return "arm-t" if a["task"] == "mem1-edit" else "arm-a"


def _overrides(a: dict, data_dir: str) -> list[str]:
    n_gpus = a["n_gpus"]
    return [
        f"data.train_data=['{data_dir}/train.parquet']",
        f"data.val_data=['{data_dir}/train.parquet']",
        "environment.env_class=gsm8k",                 # unused by our generator; must be a registered env
        # --- arm A: step-wise GRPO, our generator emits one row per LM call ---
        "generator.step_wise_trajectories=true",
        "generator.merge_stepwise_output=false",
        "trainer.algorithm.advantage_estimator=grpo",
        f"trainer.policy.model.lora.rank={a['lora_rank']}",
        f"trainer.policy.model.lora.alpha={2 * a['lora_rank']}",
        # --- Qwen3.5 ---
        f"trainer.policy.model.path={a['model']}",
        "trainer.policy.language_model_only=true",
        "generator.inference_engine.language_model_only=true",
        "trainer.remove_microbatch_padding=false",
        "generator.chat_template_kwargs.enable_thinking=false",
        # --- placement: colocated FSDP trainer + vLLM engines ---
        "trainer.strategy=fsdp",
        "trainer.placement.colocate_all=true",
        f"trainer.placement.policy_num_gpus_per_node={n_gpus}",
        f"trainer.placement.ref_num_gpus_per_node={n_gpus}",
        "generator.inference_engine.backend=vllm",
        "generator.inference_engine.run_engines_locally=true",
        f"generator.inference_engine.num_engines={n_gpus}",
        "generator.inference_engine.tensor_parallel_size=1",
        "generator.inference_engine.weight_sync_backend=nccl",
        f"generator.inference_engine.gpu_memory_utilization={a['gpu_mem_util']}",
        # --- job size ---
        f"trainer.max_training_steps={a['steps']}",
        "trainer.epochs=100",
        f"trainer.train_batch_size={a['batch']}",
        f"trainer.policy_mini_batch_size={a['batch']}",
        f"trainer.micro_forward_batch_size_per_gpu={a['micro_fwd']}",
        f"trainer.micro_train_batch_size_per_gpu={a['micro_train']}",
        "trainer.update_epochs_per_batch=1",
        f"generator.n_samples_per_prompt={a['n_samples']}",
        "generator.batched=false",
        "generator.use_conversation_multi_turn=true",
        "generator.max_turns=200",   # multi-turn mode for SkyRL's config checks; our rollout owns the loop
        f"trainer.max_prompt_length={a['max_prompt']}",
        f"generator.max_input_length={a['max_input']}",
        f"generator.sampling_params.max_generate_length={a['max_generate']}",
        f"generator.sampling_params.temperature={a['temperature']}",
        f"generator.sampling_params.top_p={a['top_p']}",
        f"trainer.policy.optimizer_config.lr={a['lr']}",
        "trainer.algorithm.use_kl_loss=false",
        "trainer.algorithm.eps_clip_low=0.2",
        "trainer.algorithm.eps_clip_high=0.28",
        # --- checkpoints (LoRA) to the volume, no eval inside training, console logs ---
        "trainer.eval_before_train=false",
        "trainer.eval_interval=-1",
        f"trainer.ckpt_interval={a['ckpt_every']}",
        f"trainer.hf_save_interval={a['ckpt_every']}",
        f"trainer.resume_mode={'latest' if a.get('resume') else 'null'}",
        "trainer.logger=console",
        "trainer.project_name=teachclm-arm-a",
        f"trainer.run_name={a['run_name']}",
        "trainer.log_path=/tmp/skyrl-logs",
        f"trainer.ckpt_path=/ckpts/{_arm(a)}/{a['run_name']}/ckpt",
        f"trainer.export_path=/ckpts/{_arm(a)}/{a['run_name']}/export",
    ]


def _write_data(a: dict, data_dir: str) -> int:
    import random
    import subprocess

    if a["task"] == "toy":
        rows = [{"prompt": [{"role": "user", "content": p}], "env_class": "gsm8k"} for p in TOY_PROMPTS]
    elif a["task"] == "mem1-edit":  # arm T: one row per near-full snapshot (teachclm.rl.snapshots)
        snaps = [json.loads(line) for line in open(f"{SRC}/{a['snapshots']}", encoding="utf-8") if line.strip()]
        random.Random(a["seed"]).shuffle(snaps)
        rows = [{"prompt": [{"role": "user", "content": s["id"]}], "env_class": "gsm8k",
                 "snapshot_json": json.dumps(s)} for s in snaps]
    else:
        from teachclm.tasks.mem1_qa import load_tasks  # noqa: PLC0415 (runs in the container)

        tasks = []
        for src in ("hotpotqa", "nq"):
            tasks += load_tasks(f"{SRC}/data/mem1/train_{src}_n{a['n_questions']}.jsonl")
        random.Random(a["seed"]).shuffle(tasks)
        tasks = tasks[: max(a["batch"] * (a["steps"] + 2), 16)]
        rows = [{"prompt": [{"role": "user", "content": t.instruction()}], "env_class": "gsm8k",
                 "task_json": json.dumps(t.to_dict())} for t in tasks]
    path = f"{data_dir}/rows.json"
    Path(path).write_text(json.dumps(rows))
    subprocess.run([PY, "-c", f"import json, pandas as pd; pd.DataFrame(json.load(open('{path}')))"
                              f".to_parquet('{data_dir}/train.parquet')"], check=True)
    return len(rows)


@app.function(image=image, gpu="L40S", cpu=8, memory=32768, timeout=24 * 60 * MINUTES, max_containers=1,
              volumes={"/root/.cache/huggingface": hf_cache, "/ckpts": ckpts},
              secrets=[modal.Secret.from_name("teachclm-api-key")])
def train(a: dict) -> dict:
    import os
    import re
    import subprocess
    import threading
    import time

    import sys
    sys.path.insert(0, SRC)
    data_dir = f"/tmp/data/{a['run_name']}"
    os.makedirs(data_dir, exist_ok=True)
    n_rows = _write_data(a, data_dir)

    stop = threading.Event()

    def committer():  # LoRA checkpoints survive a crash or a stopped run
        while not stop.wait(300):
            try:
                ckpts.commit()
            except Exception as exc:  # noqa: BLE001
                print("ckpt commit failed:", exc, flush=True)

    threading.Thread(target=committer, daemon=True).start()

    def memlog():  # container RAM (cgroup), to see a slow leak before the OOM killer does
        while not stop.wait(120):
            for f in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
                if os.path.exists(f):
                    print(f"CONTAINER_MEM_GB {int(open(f).read()) / 2**30:.1f}", flush=True)
                    break

    threading.Thread(target=memlog, daemon=True).start()
    # a container restart (e.g. Modal retrying after a crash) continues from the latest checkpoint
    # instead of starting over and overwriting it
    latest = f"/ckpts/{_arm(a)}/{a['run_name']}/ckpt/latest_ckpt_global_step.txt"
    if os.path.exists(latest) and not a.get("resume"):
        print(f"AUTO-RESUME: found checkpoint at step {open(latest).read().strip()} for {a['run_name']}", flush=True)
        a["resume"] = True
    env = {**os.environ, "SKYRL_DUMP_INFRA_LOG_TO_STDOUT": "1", "TEACHCLM_ROLLOUT": a["rollout"],
           "TEACHCLM_W_EFF": str(a["w_eff"]), "PYTHONPATH": SRC,
           "TEACHCLM_EPISODE_CFG": json.dumps(a["episode_cfg"]),
           "TEACHCLM_SUCCESS_THRESHOLD": str(a["success_threshold"]),
           "TEACHCLM_EDIT_REWARD": a.get("edit_reward") or "formula",
           "TEACHCLM_ARMT_COMPACT_NOTICE": "1" if a.get("compact_notice") else "0",
           "TEACHCLM_ARMT_ANSWER_REWARD": a.get("answer_reward") or "zero",
           "TEACHCLM_ARMT_SPACE_RULE": a.get("space_rule") or "comfort",
           "TEACHCLM_TEACHER_BACKEND": a.get("teacher_backend") or "sail",
           "TEACHCLM_RETRIEVER_URL": a.get("retriever_url") or "",
           "TEACHCLM_SANDBOX_BASE": "/var/tmp/teachclm"}
    t0 = time.time()
    lines, step_times, last_step_t = [], [], None
    # Ray's GCS has died mid-run twice (arm A step 28, arm T ablation step 7) with no memory or disk
    # sign; when the trainer exits without finishing, clean up Ray and retry in this container,
    # resuming from the latest checkpoint.
    for attempt in range(int(a.get("max_attempts", 3))):
        if attempt:
            subprocess.run([f"{REPO_DIR}/.venv/bin/ray", "stop", "--force"], capture_output=True)
            time.sleep(10)
            ckpts.commit()
            if os.path.exists(latest):
                a["resume"] = True
            print(f"RETRY {attempt}: trainer exited without finishing; resume={a.get('resume')}", flush=True)
        cmd = [PY, "-m", "teachclm.rl.stepwise_skyrl", *_overrides(a, data_dir)]
        print(f"RUN ({n_rows} prompts):", " ".join(cmd), flush=True)
        proc = subprocess.Popen(cmd, cwd=REPO_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, env=env)
        done_this = False
        for line in proc.stdout:
            print(line, end="", flush=True)
            lines.append(line[:2000])
            done_this = done_this or "Training done!" in line
            if "batch_num_seq:" in line:
                now = time.time()
                if last_step_t is not None:
                    step_times.append(round(now - last_step_t, 1))
                last_step_t = now
        rc = proc.wait()
        if rc == 0 or done_this:
            break
    stop.set()
    ckpts.commit()
    log = "".join(lines)

    num = r"(-?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf))"
    batch_num_seq = [int(x) for x in re.findall(r"batch_num_seq: (\d+)", log)]
    losses = [float(x) for x in re.findall(r"policy_loss['\"]?[:=]\s*" + num, log, flags=re.I)]
    rewards = [float(x) for x in re.findall(r"avg_final_rewards: " + num, log)]
    bonus_lines = re.findall(r"CLM_STEP_BONUS n=(\d+) nonzero=(\d+) mean=(\S+)", log)
    metric = lambda k: [float(x) for x in re.findall(re.escape(k) + r"['\"]?[:=]\s*['\"]?" + num, log)]
    n_traj = a["batch"] * a["n_samples"]
    finite = bool(losses) and all(x == x and abs(x) != float("inf") for x in losses)
    result = {
        "returncode": rc, "wall_s": round(time.time() - t0, 1), "trajectories_per_step": n_traj,
        "batch_num_seq_per_step": batch_num_seq, "step_seconds": step_times, "policy_losses": losses,
        "avg_final_rewards": rewards, "step_bonus_lines": bonus_lines,
        "frac_non_prefix_steps": metric("clm/frac_non_prefix_steps"),
        "frac_a_eff_nonzero": metric("clm/frac_a_eff_nonzero"),
        "success_rate": metric("clm/success_rate"), "score": metric("clm/score"),
        "steps_per_episode": metric("clm/steps_per_episode"), "frac_edit_steps": metric("clm/frac_edit_steps"),
        "format_failure_rate": metric("clm/format_failure_rate"),
        "training_done": "Training done!" in log,
    }
    if a["task"] == "mem1-edit":
        for k in ("mean_reward", "frac_groups_with_signal", "frac_excluded", "frac_edit", "mean_space", "mean_retention", "mean_faithful", "frac_search",
                  "frac_answer", "frac_no_tool_call", "frac_format_error"):
            result[f"armt_{k}"] = [float(x) for x in re.findall(rf"armt/{k}=" + num, log)]
    result["PASS"] = (rc == 0 and result["training_done"] and len(losses) >= min(2, a["steps"]) and finite
                      and bool(batch_num_seq) and len(bonus_lines) >= 1
                      and all(n > n_traj if a["task"] == "mem1" else n >= 1 for n in batch_num_seq))
    print("ARM_A_RESULT", json.dumps(result), flush=True)
    return result


@app.local_entrypoint()
def main(task: str = "toy", model: str = "Qwen/Qwen3.5-0.8B", gpu: str = "L40S", steps: int = 3,
         batch: int = 4, n_samples: int = 4, n_questions: int = 4, budget: int = 8192, lr: float = 1e-5,
         lora_rank: int = 32, w_eff: float = 0.25, success_threshold: float = 1.0, ckpt_every: int = -1,
         run_name: str = "toy-rewrite", seed: int = 0, gpu_mem_util: float = 0.5, memory_gb: int = 32,
         micro_train: int = 1, micro_fwd: int = 2, resume: bool = False, snapshots: str = "",
         edit_reward: str = "formula", teacher_secret: str = "teachclm-teacher", compact_notice: bool = False,
         max_hours: float = 0.0, answer_reward: str = "zero", teacher_backend: str = "sail", cpu: int = 0,
         prompt_addendum_file: str = "", space_rule: str = "comfort", retriever_app: str = "teachclm-retriever"):
    n_gpus = int(gpu.split(":")[1]) if ":" in gpu else 1
    mem1 = task in ("mem1", "mem1-edit")
    arm_t = task == "mem1-edit"
    if arm_t:
        assert snapshots and (ROOT / snapshots).exists(), "--snapshots data/mem1/<file>.jsonl (teachclm.rl.snapshots)"
        w_eff = 0.0  # no CLM efficiency term in arm T
    episode_cfg = {"context_budget_tokens": budget, "max_tokens_per_turn": 2048, "max_steps": 40,
                   "enable_thinking": False, "edit_gate": "shrink",
                   "flops_model_key": "9b" if "9B" in model else None}
    if prompt_addendum_file:  # extra CLM prompt text; arm A episodes use it, arm T snapshots already carry it
        episode_cfg["prompt_addendum"] = (ROOT / prompt_addendum_file).read_text(encoding="utf-8").strip()
    assert space_rule in ("comfort", "half"), space_rule
    a = {
        "task": task, "model": model, "n_gpus": n_gpus, "steps": steps, "batch": batch, "n_samples": n_samples,
        "n_questions": n_questions, "lr": lr, "lora_rank": lora_rank, "w_eff": w_eff,
        "success_threshold": success_threshold, "ckpt_every": ckpt_every, "run_name": run_name, "seed": seed,
        "resume": resume, "gpu_mem_util": gpu_mem_util, "micro_train": micro_train, "micro_fwd": micro_fwd,
        "rollout": ("teachclm.rl.edit_rollout:edit_rollout" if arm_t else
                    "teachclm.rl.mem1_rollout:clm_rollout" if mem1 else "teachclm.rl.toy:toy_rollout"),
        "snapshots": snapshots, "edit_reward": edit_reward, "compact_notice": compact_notice,
        "answer_reward": answer_reward, "teacher_backend": teacher_backend, "space_rule": space_rule,
        "episode_cfg": episode_cfg,
        # lengths: the dataset prompt is just the task; a turn's prompt is the whole context (budget + template)
        "max_prompt": 2048 if mem1 else 512,
        "max_input": budget + 6144 if mem1 else 2048,
        "max_generate": 2048 if mem1 else 64,
        "temperature": 1.0, "top_p": 1.0,
        "retriever_url": (modal.Cls.from_name(retriever_app, "Retriever")().web.get_web_url()
                          if mem1 and not arm_t else ""),
    }
    opts = {}
    if arm_t and edit_reward != "formula":
        # the LLM teacher's endpoint and key (TEACHER_BASE_URL / TEACHER_API_KEY / TEACHER_MODEL); create once per
        # workspace: modal secret create teachclm-teacher TEACHER_BASE_URL=... TEACHER_API_KEY=... TEACHER_MODEL=...
        opts["secrets"] = [modal.Secret.from_name("teachclm-api-key"), modal.Secret.from_name(teacher_secret)]
    if max_hours:
        # hard spend cap: Modal kills the job after this wall time (checkpoints every --ckpt-every
        # steps survive). Cost ~ hours x the GPUs' hourly rate (~$20/h for 4 x H100).
        opts["timeout"] = int(max_hours * 3600)
        print(f"wall-clock cap: {max_hours} h")
    fn = train.with_options(gpu=gpu, memory=memory_gb * 1024, cpu=cpu or (16 if mem1 else 8), **opts)
    result = fn.remote(a)
    print("ARM_A_RESULT", json.dumps(result))
    print("PASS" if result["PASS"] else "FAIL")
