# Yash's part of teach-clm: infra + baselines + arm A + analysis

## CLEANUP (DONE Sun Dec 6 ~10:10: secret deleted and confirmed gone after R4 stopped)
- ~~`MODAL_PROFILE=teel-lab-ace-ai uv run modal secret delete teachclm-teacher-yash` (re-created Sun Dec 6 ~05:30 ET for R4).~~

## SAHIL'S PROMPT RUNS (Sun Dec 6, for the final report): all on Tejas's lab workspace (`teel-lab-ace-ai`)
- **Prompt:** `configs/prompts/compact_early.md` (Sahil's "compact early" advice), appended to the end of CLM's
  "Managing your context" section (`policies.with_addendum`); logged per row as `prompt_addendum_sha256`.
- **Infra (Yash's own apps there, no name clash with Tejas's):** `teachclm-vllm-yash`,
  `teachclm-vllm-yash-tmain-s50` (arm T s50 LoRA), `teachclm-retriever-yash` (fp16 vectors written to the
  shared `teachclm-wiki18` volume).
- **R1** `prompt-zs`: zero-shot CLM + prompt, 300 eval tasks (`configs/eval_prompt_zs.yaml`).
- **R2** `prompt-tmain-s50`: arm T step 50 (trained without the prompt) + prompt (`configs/eval_prompt_tmain_s50.yaml`).
- **R4** `armt-mem1-prompt`: arm T trained from the prompt. Same settings as `armt-mem1-yash-main`, except:
  - snapshots: `snap-prompt` (same 400 training tasks as snap-mem1, states past half the wall, >= 3200 tokens):
    1,199 snapshots, median 4,464 tokens; the untrained agent edits at 14% of them;
  - space rule `half` (`teachclm.teacher.mem1.space_for`): an edit is due once past half the wall, to match the prompt.
  - Compare at the checkpoint nearest arm A's training time, as before.
- **R5** `arm-a-prompt`: arm A (CLM recipe) trained from the prompt, 25 steps, same settings as arm-a-9b-run1.
- R3 (arm A s25 + prompt) skipped: arm A barely differs from zero-shot.
- Snapshot collection (zero-shot + prompt, training tasks, temp 1.0): score 0.385 HotpotQA / 0.395 NQ at N=4;
  3.9 / 1.7 edits per episode.
- **Status ~09:00 Sun Dec 6:**
  - R1 and R2 done (R1: 0.515/0.370/0.244 vs zero-shot 0.465/0.340/0.207; R2: 0.475/0.403/0.331, no gain over arm T s50 alone).
  - R5 done: 25 steps, 3.22 h summed step time. Eval `prompt-aprompt-s25` (server `teachclm-vllm-yash-aprompt-s25`,
    `configs/eval_prompt_aprompt_s25.yaml`) launched 08:30.
  - R4 step 50 = 3.23 h summed step time = compute-matched to R5. Eval `prompt-tprompt-s50` (server
    `teachclm-vllm-yash-tprompt-s50`, `configs/eval_prompt_tprompt_s50.yaml`) launched ~09:00.
  - **R5 result (09:06), N=2/4/8:** 0.500 / 0.385 / 0.280 (context-limit endings at N=8: 11%).
    - vs prompt-only (R1): -0.015 / +0.015 / +0.036 [-0.006, +0.077]; none significant.
    - vs arm A without the prompt (arm-a-run1-step25): +0.000 / +0.005 / +0.069 [+0.025, +0.113]; N=8 significant
      (context-limit endings 39% -> 11%): the prompt helps arm A as it helps zero-shot; arm A training adds little on top.
    - arm T s50 + prompt (R2) - prompt-only at N=8: +0.087 [+0.036, +0.138].
  - **R4 step 50 eval collapsed** (partial, 224/300 at 09:45): 0.17 / 0.06 / 0.02 at N=2/4/8. 170/224 episodes hit
    max_iters, 76 edits per episode: an edit loop (rewrite the whole file with `cat > ... <<EOF`; the command itself
    lands in the context, which looks big again, so it rewrites again; context never past ~3.2K tokens).
    Likely cause: every training snapshot had >= 3200 tokens, above the half rule's 3072 threshold, so an edit was
    (almost) always "due" and rewarded; the policy never saw a state where not editing is right ("always edit").
    The main arm T run (comfort rule) did see such states.
  - R4 training stopped ~10:06 during step 66 (laptop lost network; Modal cancelled the detached runs). Last
    checkpoint: step 60. Not restarted. R4 s50 eval resumed ~10:10.
  - **R4 step 50 eval, complete (10:31), 300/300:** 0.155 / 0.048 / 0.011 at N=2/4/8; 62-88 edits per episode.
  - R4 steps 10/20/30 evals launched 10:35 (`configs/eval_prompt_tprompt_s{10,20,30}.yaml`, one server
    `teachclm-vllm-yash-tprompt-early` with all three adapters), to see when the loop starts.
  - **R4 steps 10/20 results (13:50), N=2/4/8; edits per episode at N=8 in brackets:**
    - step 10 (0.52 h of training): 0.510 / 0.372 / 0.315 [9.3]; vs prompt-only at N=8 +0.071 [+0.026, +0.116],
      significant; vs R5 (arm A + prompt, 3.22 h) at N=8 +0.035 [-0.009, +0.081].
    - step 20 (1.11 h): 0.450 / 0.370 / 0.270 [27.4]; N=2 -0.065 [-0.100, -0.030] vs prompt-only (significant drop).
    - step 50 (3.23 h): 0.155 / 0.048 / 0.011 [~85].
    - Story: arm T + prompt helps early (step 10 ~ arm T s50 without prompt-training: +0.071 vs +0.087), then the
      "always edit" habit grows (9 -> 27 -> 85 edits) and the agent collapses into the rewrite loop.
  - **R4 step 30 (1.69 h), done 16:30:** 0.435 / 0.315 / 0.152 [58 edits at N=8]; vs prompt-only -0.080 / -0.055 /
    -0.091, all significant. (12 N=8 NQ tasks ran twice on resume; paired.py keeps one per task.)
  - All R4 evals done. Full curve at N=8: s10 0.315 > s20 0.270 > s30 0.152 > s50 0.011 (prompt-only 0.244).

## CLEANUP (DONE Mon Nov 30 ~3:40 AM: secret deleted and confirmed gone)
- ~~Delete Yash's SAIL key from Tejas's shared lab workspace: `MODAL_PROFILE=teel-lab-ace-ai uvx modal secret delete teachclm-teacher-yash` (created Nov 29 ~17:30 for arm T on MEM1).~~

## HEADLINE (Mon Nov 30, ~1:50 AM): arm T beats arm A at N=8, compute-matched

Same 300 eval tasks and harness for every row; arm T = step 50 of `armt-mem1-yash-main` (~3.1 h of training, vs arm A's 3.25 h).

| N | zero-shot CLM | arm A step 25 | **arm T step 50** | T - A (paired, 95% CI) |
|---|---|---|---|---|
| 2 | 0.465 | 0.500 | 0.485 | -0.015 [-0.055, +0.030] |
| 4 (trained) | 0.340 | 0.380 | 0.383 | +0.003 [-0.045, +0.048] |
| **8** | 0.207 | 0.211 | **0.318** | **+0.106 [+0.064, +0.150]** |

Baselines at N=8: Summarize 0.191, Truncate 0.170, Full 0.109.

**More training, arm T step 90:**

| N | step 90 | T(90) - A (paired, 95% CI) |
|---|---|---|
| 2 | 0.505 | +0.005 [-0.045, +0.055] |
| 4 | 0.395 | +0.015 [-0.030, +0.060] |
| 8 | 0.301 | +0.090 [+0.046, +0.134] |

- The N=8 gain holds; step 50 -> 90 adds nothing more at N=8 (within noise).
- At N=4, step 90 is significantly above zero-shot (+0.055 [+0.005, +0.107]), but not above arm A.
- Step 100 was not evaluated, to stay within Yash's Modal budget ($163.92 spent of ~$170). Figure: `analysis/figures/armt_vs_arma.png`.

**Mechanism at N=8:**

| | zero-shot | arm A | arm T |
|---|---|---|---|
| episodes ended by the context limit | 44% | 39% | **0%** |
| edits per episode | 2.7 | 2.6 | 10.1 |
| questions answered (of 8) | 4.0 | 4.0 | 6.0 |
| submitted | 17% | 13% | 65% |

**Edit quality** (all CLM edits in the 300-task evals, scored with the same sheet):

| | edits | teacher: harmful | teacher: good | checker (no LLM): harmful |
|---|---|---|---|---|
| zero-shot CLM | 611 | 49.4% | 40.6% | 54.3% |
| arm A step 25 | 622 | 42.6% | 46.0% | 50.2% |
| **arm T step 50** | 1,803 | **16.0%** | **82.1%** | **33.8%** |

- The teacher sheet uses DeepSeek with the earlier rubric (v2), not Tejas's training prompts. It is still the same model family as arm T's training teacher, so some of the drop could be judge-pleasing.
- The string-matching checker shares nothing with training and agrees on the direction.
- Yash's hand audit would settle it.

**Caveats:**
- More inference FLOPs at N=8 (928 vs 654 TF per episode), because episodes run longer instead of dying at the wall.
- One seed per arm.
- Arm T trained only on N=4 contexts (it generalizes to N=8).
- Training (in teacher score) at step 50: reward 0.17 -> 0.66; edit rate at near-full contexts 33% -> 96%; retention of needed facts 0.55 -> 0.74-0.83; faithfulness ~0.9.

## ARM T (launched Sun Nov 29 ~8:40 PM on Tejas's lab workspace, profile `teel-lab-ace-ai`)
- **Design (Tejas's teacher, unchanged code in `teachclm/teacher/`):** single-turn GRPO groups.
  - Start from a near-full snapshot of a training episode (< 1 search of room left, >= 5644 tokens; the harness's urgent nudge is already there in 99% of them).
  - Sample 8 replies, execute each edit on a copy, score with the teacher: space (computed) x retention x faithfulness (DeepSeek V4.1 Flash on SAIL, structured JSON, Tejas's prompts).
  - Non-edits score 0. Teacher failures are left out of the loss.
- **MEM1 adapter (`teachclm/teacher/mem1.py`):** oracle = open sub-questions + gold answers + supporting sentences; search = 500 tokens; wall = 6144; trail check on search queries.
- **Data:** 920 snapshots from 450 training questions (configs/snapshots_mem1*.yaml; never eval tasks).
- **Pilot (2 steps):** 56-63% of groups have differing scores (Tejas's BCP pilot: 12-20%); 24-34% of replies are edits; 2.5-4 min/step.
- **Runs** (9B, LoRA 32, lr 1e-5, group 8, 16 snapshots/step, temp 1.0, thinking off = arm A's settings; up to 100 steps, ckpt every 10, cap 6.5 h):
  - `armt-mem1-yash-main`: answer replies score 0 (reward is only about editing). **The poster's arm T.**
  - `armt-mem1-yash-ansem`: answer replies score 1 if correct (Tejas's BCP rule). Ablation.
- **Command:** `MODAL_PROFILE=teel-lab-ace-ai uv run modal run --detach infra/train_arm_a.py --task mem1-edit --model Qwen/Qwen3.5-9B --gpu H100:4 --steps 100 --batch 16 --n-samples 8 --run-name <name> --memory-gb 384 --ckpt-every 10 --snapshots data/mem1/snapshots_mem1_all.jsonl --edit-reward teachclm.teacher.mem1:reward --teacher-secret teachclm-teacher-yash --teacher-backend sail --answer-reward {zero|em} --max-hours 6.5`
- **Checkpoints:** Tejas's workspace, volume `teachclm-ckpts:/arm-t/<run>/export/global_step_N/policy`.
- **GPU queue incident (8:55-9:35 PM):** both runs were launched together, and the workspace's GPU limit only had room for one (Tejas's BCP jobs hold ~6 GPUs). The ablation got the GPUs and main was queued. I stopped the ablation (8 steps lost, with Yash's OK); main started at ~9:35 PM; the ablation was re-queued after main had its GPUs.
  - **Lesson:** on a shared workspace, launch the second run only after the first is training.
- **Ablation dropped for tonight:** `armt-mem1-yash-ansem` crashed 4 times, each within 1-8 steps, with Ray's GCS dying ("Failed to connect to GCS within 60 seconds"). Memory was flat (~205 of 384 GB), and 32 CPUs didn't help. Retrying inside the same container fails at startup (leftover processes: "VLLMRouter exited"), so only a fresh-container relaunch with `--resume` recovers. The main run had 0 crashes in its first 30+ steps on the same code. Not diagnosed; possibly host-specific.
- **Compute-matched comparison:** arm A trained 3.25 h (sum of its 25 step times, 4 x H100). The headline arm T checkpoint is the one nearest 3.25 h of arm T step time; the final checkpoint is reported as "more training".
- **Evals:** copy the adapter to Yash's volume, then `run_eval` + `compare.py` on the same 300 tasks.
  - main: the compute-matched checkpoint (~3.5 h, same as arm A) + the final one;
  - ansem: final only.

## MORNING REPORT (overnight Sun Nov 29; updated as work progresses)

**Status at ~09:45: A–D done; arm A trained 25 steps (stopped at the budget cap); checkpoint evals running; teacher sheet ready**

**1. Arm A run `arm-a-9b-run1`: final checkpoint = step 25**
- **Settings:** 9B, LoRA 32, group 8, 4 tasks × 8 samples per step, lr 1e-5, MEM1 N=4, 8K budget, thinking off, success = ≥ 2 of 4 correct (see the deviation below).
- **Command (resumable):** `modal run --detach infra/train_arm_a.py --task mem1 --model Qwen/Qwen3.5-9B --gpu H100:4 --steps 30 --batch 4 --n-samples 8 --n-questions 4 --budget 8192 --run-name arm-a-9b-run1 --memory-gb 384 --gpu-mem-util 0.5 --ckpt-every 5 --success-threshold 0.5 --resume`
- **Checkpoints:** every 5 steps on volume `teachclm-ckpts`. Under `arm-a/arm-a-9b-run1/`:
  - `export/global_step_{5,10,15,20,25}/policy`: PEFT adapters, servable by vLLM;
  - `ckpt/`: the full resume state.
- **Three infrastructure incidents; the checkpoints survived each:**
  1. **04:10 launch:** 128 GB host RAM was OOM-killed at step 8 (sleeping vLLM engines back up ~18 GB each to CPU). Modal restarted it from scratch.
     - **Fix (`d7416d9`):** 384 GB; auto-resume from the latest checkpoint on any container restart; RAM logging. RAM then held flat at ~206 GB.
  2. **08:45:** preempted by Modal at step 26. Auto-resume worked and continued from step 25.
  3. **09:10:** Ray's control process (GCS) died during step 28's rollout, and training exited.
     - **Not resumed:** arm A had cost $106 by then (test + OOM waste + preemption), above the planned $85. 5 more steps (~$15) plus evals plus the retriever reserve would exceed the cap.
     - **To finish 30 steps later (~$15, ~45 min):** rerun the command above. It resumes from step 25.
- **Training curve** (`analysis/figures/arm_a_run1_train.png`, data in `arm_a_run1_train_curve.json`):
  - Per-step rollout score is noisy (only 4 tasks per step) and **flat**. 5-step means: 0.41, 0.34, 0.41, 0.35, 0.43.
  - Edit-only calls stay ~4% of LM calls; the efficiency bonus fires on ~45% of episodes' edit steps.
  - Read: 25 steps × 32 episodes at lr 1e-5 with LoRA is a small amount of RL; the paper used group 32 and far more steps. The checkpoint evals below are the real test.
- **Checkpoint evals (running):** steps 20 and 25 on all 300 grid tasks (same settings as the zero-shot CLM row), LoRA served by `teachclm-vllm-lora`. Results → section 1b.
- **Spend (Modal billing, whole account, at 09:20):** $135.

  | Item | Cost |
  |---|---|
  | arm A (test + run + incidents) | $106 |
  | retriever (eval + arm A rollouts) | $15 |
  | vLLM for the grid | $9.4 |
  | eval workers | $2.7 |
  | LoRA servers | $1.4 |

  - Billing lags about an hour.
  - With the 2 evals (~$8), expect ~$150. That leaves ~$20 under $170, about the $15 retriever reserve for MEM1 arm T.
  - **Any further arm A compute should go on Tejas's credits** (see the resume note in item 4).
**1b. Arm A checkpoint evals (done): same 300 grid tasks and settings as the zero-shot rows**

| N | zero-shot CLM | arm A step 20 | arm A step 25 (final) | step 25 − zero-shot (paired, 95% CI) |
|---|---|---|---|---|
| 2 | 0.465 · 32% edit · 213 TF | 0.515 · 30% · 210 TF | 0.500 · 29% · 218 TF | +0.035 [−0.005, +0.075] |
| 4 (trained) | 0.340 · 53% · 409 TF | 0.360 · 57% · 413 TF | 0.380 · 54% · 400 TF | +0.040 [−0.003, +0.083] |
| 8 | 0.207 · 55% · 640 TF | 0.170 · 54% · 651 TF | 0.211 · 53% · 654 TF | +0.004 [−0.040, +0.046] |

- **Read:**
  - 25 LoRA steps of the CLM recipe give a small, consistent gain at N=2 and N=4 (+3.5–4 points), not significant at 95%, and none at N=8.
  - Edit rate and FLOPs are unchanged. The policy has not learned to edit differently yet.
  - Step 25 is now the best policy at N=4 (0.38 vs. Summarize 0.325, Truncate 0.34) at a third of Truncate's FLOPs, but within the CIs.
- **For the poster:** "arm A (the CLM recipe, reproduced at our scale) barely moves the zero-shot policy in 25 steps". That is the baseline arm T has to beat, and it motivates denser per-edit credit.
  - Caveat to state: 800 training episodes vs. the paper's far larger run.
- Figure: `analysis/figures/arm_a_vs_grid.png`. Table: `uv run python analysis/compare.py gate-8k arm-a-run1-step20 arm-a-run1-step25`.
- **Edit quality, zero-shot vs. arm A step 25** (all CLM edits in the 300-task evals; teacher = DeepSeek V4.1 Flash):

  | | edits | checker: harmful | teacher: harmful | teacher: good |
  |---|---|---|---|---|
  | zero-shot CLM | 611 | 54.3% | 49.4% | 40.6% |
  | arm A step 25 | 622 | 50.2% | 42.6% | 46.0% |

  - Arm A edits are somewhat less often harmful: −7 points by the teacher (naive z ≈ 2.4), −4 points by the checker (not significant). Edits cluster within episodes, so the true uncertainty is larger than the naive z suggests. Treat it as suggestive.
  - Still, over 40% of edits are harmful after arm A. That's the headroom for arm T's per-edit reward.
  - Data: `analysis/out/arm-a-run1-step25_edits.jsonl`.
- **Arm T must be evaluated with exactly this harness:** `run_eval` + `compare.py`, the same 300 tasks, temperature 0.7, 8K budget.
- **Checkpoint serving verified:** vLLM 0.33 loads the adapters next to the base model. Recipe in `configs/eval_arm_a.yaml`; per-checkpoint configs in `configs/eval_arm_a_s*.yaml`.
- **Deviation: success threshold 0.5 (not all-correct).** In the 3-step test with all-correct, `frac_a_eff_nonzero` was 0 at every step (success rate 0–3%), so CLM's efficiency term never fired and arm A reduced to plain GRPO. With "≥ 2 of 4 sub-questions correct" the a_eff gate gets groups with ≥ 2 successes. This is decision 1's planned fallback. **Arm T on MEM1 must use the same threshold** (it's a CLI flag: `--success-threshold 0.5`).
- **Test run (3 steps, PASS):** finite losses; 666–881 training rows per step from 32 trajectories (step-wise works); 460–583 s per step; 21–28 LM calls per episode; ~4% edit-only steps; 0–3% format failures.

**2. M5 baseline grid (`gate-8k`, done): 50 tasks × 6 files (HotpotQA + NQ, N = 2/4/8) × 4 policies, 9B zero-shot, 8K budget**

| N | Full | Truncate | Summarize | CLM (zero-shot) |
|---|---|---|---|---|
| 2 | 0.425 [.35,.50] · 94 TF | 0.470 · 601 TF | 0.470 · 225 TF | 0.465 [.40,.54] · 213 TF |
| 4 | 0.220 [.16,.28] · 150 TF | 0.340 · 1209 TF | 0.325 · 432 TF | 0.340 [.28,.39] · 409 TF |
| 8 | 0.109 [.08,.15] · 175 TF | 0.170 · 1828 TF | 0.187 · 689 TF | 0.207 [.17,.25] · 640 TF |

Score = fraction of sub-questions correct (EM), with 95% bootstrap CI; TF = inference TFLOPs per episode (cache-aware, the paper's counter). Figure: `analysis/figures/m5.png`. Per-file table: `uv run python analysis/runs.py table gate-8k --by policy,file`.
- **Readout:**
  - Full collapses as N grows; 72–97% of its episodes hit the context limit at N ≥ 4.
  - Zero-shot CLM matches Summarize and Truncate on accuracy, uses ~3× fewer FLOPs than Truncate (whose rewrites break the prefix cache every turn), and is about even with Summarize on FLOPs.
  - So zero-shot CLM is **not yet better** than a summarizer. That's the gap RL (arms A and T) should open. For the poster: "trained CLM vs these four" is the headline comparison.
  - CLM edits in 53–55% of episodes at N ≥ 4 (2.3–2.7 edits per episode). At N = 8, 44% of CLM episodes still end on the context limit, so there is room to improve.

**3. Teacher on the grid's CLM edits (T-prep, done)**
- **Coverage:** all 611 zero-shot CLM edits, scored by the checker (string-matching oracle) and the teacher (DeepSeek V4.1 Flash on SAIL). 0 parse failures. About 4.1M prompt + 1.0M completion tokens.

  | checker ↓ / teacher → | harmful | neutral | good |
  |---|---|---|---|
  | harmful | 215 | 6 | 111 |
  | neutral | 6 | 52 | 0 |
  | good | 81 | 3 | 137 |

  - Sign agreement is 0.66. On "harmful", the teacher's precision against the checker is 0.71 and its recall 0.65.
  - Teacher scores: −2: 253, −1: 49, 0: 61, +1: 86, +2: 162.
- **Headline (poster-worthy if the hand audit agrees):** about half of zero-shot CLM edits are harmful by both judges. The checker flags 332/611; the teacher flags 302/611. The edits are huge compactions (e.g. 4000 → 200 tokens) that often drop facts still needed. That's the problem arm T's per-edit reward targets.
- **What the disagreements look like** (spot-checked 6):
  - **Teacher harmful, checker good (81):** the teacher catches semantic damage the checker can't see. Examples: a note adding a false fact ("Arataca is in Venezuela"), a key clue dropped that string matching didn't tie to the question, a wrong conclusion kept.
  - **Checker harmful, teacher good (111):** the checker flags a dropped supporting paragraph, but the agent often kept the needed fact in its short note. The checker's fact-retention test (60-char prefix / 80% content words) misses paraphrases.
  - Overall, the teacher looks *more* right than the checker in the cases sampled, but 6 is anecdotal. The hand audit decides.
- **Your morning job (~1 h):**
  1. Hand-label the 100 rows of `analysis/out/gate-8k_audit.csv`: column `YOUR_LABEL`, values −1 / 0 / +1. Half the rows are disagreements; it's git-ignored, so it's only on this laptop.
  2. Run `uv run python analysis/teacher_sheet.py --score-audit analysis/out/gate-8k_audit.csv`.
  3. That prints both judges' agreement with you. It's the number that justifies the teacher as arm T's reward, and goes on the poster.
- All edits with both labels: `analysis/out/gate-8k_edits.jsonl`.

**4. To check when you wake up:**
- `modal app logs teachclm-arm-a` (or the Modal dashboard): is it still running, and is the reward rising?
- The billing page: actual spend.
- **To extend or resume:** run the same command with `--resume --steps <new total>`. SkyRL resumes from the latest checkpoint in `ckpt/`.
  - On Tejas's account, first copy the checkpoint over: `modal volume get teachclm-ckpts arm-a/arm-a-9b-run1 .` on yours, then `modal volume put teachclm-ckpts arm-a-9b-run1 arm-a/arm-a-9b-run1` on his.

**Earlier status (~03:25)**
- **Phase A (agent loop) built and pushed** (`84837b6`).
  - It reproduces ClmAgent.run turn for turn in token space, for CLM + Full / Truncate / Summarize.
  - 10/10 Linux loop tests pass on Modal; 55 local tests pass.
  - Round 1: 3 independent reviewers (correctness, fidelity, completeness + integration). All must-fixes done; round 2 is running.
- **Phase B (MEM1 task) built and pushed** (`937242a`, `6324b55`).
  - Reviewed by 2 reviewers (correctness, validity); all must-fixes done.
  - The live 9B episode runs end to end through the eval runner (smoke-1: CLM and Full both 0.5 on an N=2 task).
- **Bug found by the smoke test and fixed:** the 9B called `search` as its own tool instead of via `bash`, losing its first 1–2 turns. The task text now says to run them through bash. Probe: 6/6 correct first calls.
- **CLM settings switched to the paper's search-QA config** (bcp.yaml): shrink gate, urgent nudge from 90%, 6 rollback retries. Margin scaled to 1024 for 8K.

**Tejas's `agent-loop` branch (pushed 03:17)**
- **What it is:** it wraps the *unmodified* upstream ClmAgent (only the model call swapped), one Modal Sandbox per episode. Replay of the M2 runs: 636/636 contexts identical. It adds an edit extractor and viewer, and `preview_edit` (try an edit on a snapshot). Very good for arm T and BCP.
- **Decision tonight:** MEM1 baselines + arm A run on OUR loop (`teachclm/agent/loop.py`).
  - His wrapper covers the CLM agent only (no Full/Truncate/Summarize).
  - Ours already does token-level RL and has light dependencies for the SkyRL image.
  - All MEM1 policies stay on one loop, so the comparison is fair.
- **To reconcile with Tejas:**
  1. **Merge conflicts.** His branch was cut before tonight's pushes; both add `teachclm/agent/sandbox.py` and `teachclm/metrics/edits.py`. Suggested: rename his to `teachclm/agent/modal_sandbox.py`, and merge his Edit extractor/viewer with our checker in `metrics/` (different functions, same file name).
  2. **Parity check before comparing arm T and arm A.** Run his upstream wrapper and our loop on the same MEM1 tasks with scripted replies: identical contexts. Then evaluate ALL checkpoints (A and T) with ONE harness (`infra/run_eval.py`).
- **Arm T on MEM1:** needs branching. Use his `preview_edit`, or add a fork/snapshot to our loop (see the review notes).

## Team decisions, Sun Nov 29, ~2 AM (after a call with Tejas)

- **Sahil is out** (traveling). M6 (prompt evolution) is dropped: all RL arms start from CLM's default prompt. The teacher and checker (M7) move to Yash.
- **Datasets:** Yash runs **MEM1 multi-question QA**. Tejas runs **BrowseComp-Plus**, the paper's benchmark for its 9B numbers. Results on two datasets.
- **Tonight (Yash's Modal credits, ~$170):**
  - phases A–D: loop, task, eval runner, baseline grid (100 tasks per cell, N ∈ {2, 4, 8});
  - **a shortened arm A run on MEM1** (~$85).
  - Budget: smoke $10 · grid $50 · arm A test steps $25 · arm A run ~$85 · ~$15 kept for the retriever during tomorrow's MEM1 arm T.
- **Tomorrow (Tejas's credits):** arm T on MEM1 (Yash) and arm T on BCP (Tejas), both on this repo's loop.
  - The MEM1 arm T uses exactly arm A's settings (`configs/base.yaml`).
  - BCP's arm T is compared against the paper's number, labelled as not matched.
- **Teacher:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` on SAIL (`https://api.sailresearch.com/v1`, course credits, $500). Tested: 1.4 s per call. Configured in `.env` as `TEACHER_BASE_URL` / `TEACHER_API_KEY` / `TEACHER_MODEL`.
  - Yash builds `reward/teacher.py` + the MEM1 checker after phase D and runs them on the grid's CLM edits.
  - The hand audit (~100 edits) is Yash's, Monday morning, before arm T launches.
- **Thinking mode OFF everywhere.** Context-limit rule: 8K cap; pass if ≥50% of CLM episodes edit at N=4 and Full drops ≥10 points from N=2 to N=8; else retry at 4K once, else stop.

## Revised plan, Sun Nov 29, 1 AM

There has been no teammate activity on GitHub since Nov 11, so Yash takes M3 (stub + agent loop) and M4 (multi-question task) from Tejas and Sahil (announced in the group chat).
- **Goal for Monday morning:** baselines (M5) + arm A on Qwen3.5-9B. That is the worst-case poster.
- **Asked of teammates:** Tejas does arm T; Sahil does the teacher (M7) + starting prompt (M6). If they come through, they plug into the same loop.
- **Poster framing:** arm A is labelled as CLM's recipe that *we reproduced* on multi-question QA; our method (teacher reward) is the next step, with results in the report.

**Design choice that saves time:** one LM path for eval and RL. The loop renders prompts locally (`rl/qwen_chat.py`) and calls the model in token space: vLLM's `/v1/completions` for evals, SkyRL's engine for training. Exact token ids then come for free, so FLOPs are exact and eval behaves exactly like training.

### Block A: Stub + agent loop (M3), ~3–4 h
- [ ] `teachclm/trajectory.py`: `LMCall` (messages sent, prompt ids, response ids, logprobs, parsed message, edit-only flag, context tokens before/after) and `Episode` (task id, policy, calls, final answers, score, FLOPs, aux tokens, stop reason)
- [ ] `teachclm/tasks/base.py`: `Task(id, instruction, gold, steps, meta)`, `grade(task, answers) -> score`
- [ ] `teachclm/agent/lm.py`: `LMClient` protocol (`async generate(prompt_ids) -> (ids, logprobs, stop)`, like `EngineLLM`); `VllmCompletions` client over `/v1/completions` with token-id prompts
- [ ] `teachclm/agent/sandbox.py`: `LocalSandbox`, a per-episode dir, async exec/upload/download, mapping CLM's `/tmp/.live_ctx` paths (Linux only: runs on Modal)
- [ ] `teachclm/agent/policies.py`: `Policy` interface (system prompt, uses-context-file flag, `before_call(messages)` hook + aux tokens); `Clm` (CLM's prompt + `clm_harness` `ContextEnv`); `Full`; wrappers for Truncate / Summarize
- [ ] `teachclm/agent/loop.py`: `run_episode(task, policy, lm, ...) -> Episode`; edit-only detection as CLM's `ctx_turn_is_free`
- [ ] Tests: `context_string` round-trip; a fake-LM episode with one edit; first request uses CLM's exact system prompt
- [ ] Smoke: one toy QA episode on Modal against the 9B server

### Block B: Multi-question task (M4), ~2 h
- [ ] `teachclm/tasks/mem1_qa.py`: build N-question tasks from FlashRAG HotpotQA + NQ (dev/test splits), keep sub-questions, gold aliases, supporting facts if present
- [ ] Grader: per-sub-question EM (SQuAD normalization, like MEM1's `qa_multiple.py`, with the None check first); score = fraction correct
- [ ] `search` command inside the sandbox: POST to the retriever, prints MEM1-format passages; answers are written to a file, then submitted
- [ ] One real 9B episode end to end (search + edits + graded answers)

### Block C: Eval runner + gates, ~2 h
- [ ] `infra/run_eval.py`: grid YAML → Modal shards → `run_episode` → JSONL (episode, score, FLOPs, edits) on volume `teachclm-runs`; summary table per cell
- [ ] Mem1Loop policy (raw-completion text protocol)
- [ ] Gates: pick N + context cap so the CLM policy must edit and Full degrades; measure the zero-shot edit rate

### Block D: Baseline grid + arm A prep, ~3 h hands-on
- [ ] Launch the M5 grid: Full, Truncate, Summarize, Mem1Loop, CLM zero-shot × N ∈ {2, 4, 8} × ~100 tasks
- [ ] Arm A rollout = `run_episode` with `EngineLLM`; a few 2B steps; a few 9B steps → step time, memory; size steps/GPUs to Yash's remaining credits
- [ ] Starting prompt for all arms = CLM's default (unless Sahil's M6 prompt is ready first)

### Block E: Overnight + Monday morning
- [ ] Launch arm A on the 9B (Sunday evening), checkpoints to volume `teachclm-ckpts`
- [ ] Monday morning: evaluate the checkpoints on held-out tasks; plots (accuracy vs FLOPs per N; arm A training curve; edit behaviors)

## Context

teach-clm trains Context Language Models (CLMs) to edit their own context, rewarded by an answer-aware teacher scoring each edit (arm T). We compare that against the paper's recipe (arm A). The team split puts Yash on:
- infra: retriever throughput, eval fan-out, FLOPs;
- the harness-side baselines (Truncate, Summarize, Mem1Loop);
- arm A: the CLM recipe with SkyRL step-wise GRPO;
- the analysis: plots, behavior tagging (M10).

**State on Sat Nov 28.**
- GitHub `main` still has only the two Nov 11 commits. There is no types stub (H0), no loop (H1) and no task (H2) yet.
- Nothing is deployed in Yash's Modal account. The wiki index is downloaded and verified (21,015,324 passages).
- The SkyRL container image hasn't been built yet.
- **Hard deadline:** results by Monday morning. That means arm A launches Sunday morning and finishes Sunday night.

**Design principle: never block on teammates.** Everything Yash builds is written so it can be tested before H0, H1 and H2 land:
- baseline logic as pure functions over message lists;
- the SkyRL generator tested first with a toy agent that rewrites its own history;
- `run_eval` takes the episode function as an import path.

Once a teammate's piece lands, wiring it in takes about an hour.

## Progress log

- **Sat Nov 28.**
  - **Chunk 0 done:**
    - retriever deployed (results correct);
    - vLLM deployed, tool-call round trip PASS (cold start ~5 min);
    - SkyRL smoke PASS on Yash's account (3 steps, finite loss, image cached).
  - **Chunk 1 finding:** batching on CPU gave only 1.5 queries/s (p50 43 s at 64 in flight). The CPU flat search is compute-bound, so search moves to a GPU: fp16 vectors (32 GB) on an L40S, exact matmul + top-k. Needs a one-time `to_fp16`. vLLM options done (`TEACHCLM_VLLM_MAX`, `TEACHCLM_VLLM_LORA`, `TEACHCLM_VLLM_APP`; settings forwarded to the container via a Secret).
  - **Chunk 2 done:** `metrics/flops.py` calls the paper's `compute_trajectory_flops` on exact `prompt_token_ids` (6 tests, including a hand-computed value).
  - **Chunk 3 done:** `agent/baselines.py` (Truncate, Summarize, Mem1Loop with MEM1's verbatim prompt and pruning), 9 tests. Note: Mem1Loop must call the raw completions API (its `<think>` tags clash with Qwen's reasoning parser).
  - **Chunk 1 done (GPU retriever):** 87.7 queries/s at 64 in flight (was 1.5), p50 0.60 s, warm single query 0.17 s; same top-3 and scores as the CPU flat index. Cold start ~50 s.
  - **Chunk 4 in progress:** `rl/qwen_chat.py` done. The live test PASS: our prompt token count = the server's; our tool-call parse = vLLM's `qwen3_coder`.
  - **Chunk 4 code:**
    - `rl/advantage.py` (6 tests);
    - `rl/stepwise.py` (pure builder, 6 tests);
    - `rl/stepwise_skyrl.py` (generator + `ClmTrainer` adding `w_eff·a_eff` on edit-only rows after SkyRL's GRPO broadcast);
    - `rl/toy.py`;
    - `infra/train_arm_a.py` (Modal launcher; SkyRL image + CLM leaf modules `--no-deps` + teachclm).
  - **Chunk 4 done, M8 rewritten-context test PASS** (Qwen3.5-0.8B, 1×L40S, 8.5 min):
    - 16 trajectories → 48 rows/step;
    - 2/3 of the rows have non-prefix prompts;
    - 3 steps, finite loss, reward 0.81 → 0.97 → 0.88;
    - CLM bonus applied on 7/7/4 of 48 rows.
  - **Finding:** with Qwen3.5 even a plain append is not a token-prefix extension, because the template drops the empty `<think>` block from earlier assistant turns when it re-renders history. Per-call (step-wise) samples are needed for this model regardless of context edits.
  - **Open question for the team:** CLM runs Qwen with thinking ON by default (`enable_thinking=True`). Decide on/off once, in `configs/base.yaml`, for evals and RL alike.

## Research findings this plan relies on

- **SkyRL @8adc1e5, step-wise mode:** each LM call is a standalone (prompt, response) sample, and the docs say prompt N+1 need not extend prompt N. So rewritten context is fine, but only through a custom generator, because the built-in gym generator owns its chat history.
  - Generator interface: `GeneratorInterface.generate(GeneratorInput) -> GeneratorOutput`, with `trajectory_ids` and `is_last_step`.
  - Plug it in with `BasePPOExp.get_generator` (`skyrl/train/entrypoints/main_base.py`).
  - Template to copy: `examples/train_integrations/harbor/harbor_generator.py::build_step_wise_generator_output`.
  - Inference: `inference_engine_client.generate(InferenceEngineInput(prompt_token_ids=..., sampling_params=...), model=resolve_policy_model_name(cfg))` returns `response_ids` and `response_logprobs`.
  - Step-wise advantages are computed on last-step rows and broadcast to all steps. A per-step bonus needs a trainer subclass: override `convert_to_training_input` and `compute_advantages_and_returns`, following `examples/train/algorithms/dapo/main_dapo.py`.
  - Keep `merge_stepwise_output=false`. Qwen3.5 needs `language_model_only=true` on trainer and engine, `remove_microbatch_padding=false`, and `enable_thinking=false`.
- **CLM repo @4831982:**
  - **FLOPs:** `clm_harness.flops_metrics.compute_trajectory_flops(traj, model_key="9b" | n_body=...)` on an ATIF-CTX `Trajectory`. It is exact if every agent step has `Metrics.prompt_token_ids`. There are no 2b or 4b constants, so pass `n_body` for those.
  - **Arm A formula (`clm/clm_rl/README.md`):** `A[i,t] = r_i + w_eff * a_eff_i * m_i[t]`, where `a_eff_i = clip((mean_flops - flops_i)/mean_flops, -1, 1)` over the group's successful trajectories. It is 0 for failures and for groups with fewer than 2 successes. `m_i[t]` = 1 only on edit-only turns.
  - Edit-only turn: `ctx_changed and return_code == 0 and task_output_empty` (`ctx_turn_is_free`).
  - Use `w_eff = 0.25` explicitly. Their code defaults to 1.0.
  - Penalties: 0.3 for no tool call, 0.2 for a format failure (failed trajectories only).
  - Settings: lr 1e-6, KL 0.01, clip 0.2/0.28, group 32. They trained full weights on 64 H200s; we adapt the scale (below).
  - The repo ships **no** Summarize, Truncate or Full baseline, so we write them.
- **MEM1 (`MIT-MI/MEM1`):** one user prompt. The memory lives in `<think>`; actions are `<search>q</search>` or `<answer>a1; a2</answer>`; observations are `<information>`.
  - Context kept each turn: the prompt, the last response and the newest `<information>`. Everything earlier is dropped.
  - Stop strings `</search>`, `</answer>`; top-3 passages formatted as `Doc i(Title: t) text`; a `[HINT]You have n turns left.[/HINT]` line.
  - The prompt template is in `Mem1/gen_data/data_process/qa_search_*_merge_multi.py::make_prefix`. Copy it verbatim.

## Files (new unless noted)

To avoid merge conflicts, Yash's code lives in its own files and plugs into Tejas's and Sahil's files with one-line registrations.

| File | What |
|---|---|
| `infra/retriever.py` (edit) | Thread-safe reads with `os.pread`, no global lock, `max_containers` from an env var, plus a `load_test` entrypoint |
| `infra/serve_vllm.py` (edit) | `max_containers` from env (`TEACHCLM_VLLM_MAX`), optional LoRA adapters from a volume (for checkpoint evals) |
| `teachclm/metrics/flops.py` | Our per-call records → ATIF-CTX `Trajectory` (with `prompt_token_ids` from the Qwen3.5 tokenizer, so counts are exact) → `compute_trajectory_flops`; summary calls counted via `aux_*` |
| `teachclm/agent/baselines.py` | Truncate, Summarize, Mem1Loop as pure functions + Policy wrappers after H0 (Full is Tejas's, part of H1) |
| `teachclm/rl/qwen_chat.py` | Render messages + bash tool with the Qwen3.5 chat template; parse the `qwen3_coder` tool-call XML from generated text |
| `teachclm/rl/engine_client.py` | LMClient that calls SkyRL's inference engine and returns token IDs + logprobs (**H3 → Tejas**) |
| `teachclm/rl/stepwise.py` | `ClmStepwiseGenerator(GeneratorInterface)` + `ClmPPOExp(BasePPOExp)` + `ClmTrainer(RayPPOTrainer)` with the a_eff bonus |
| `teachclm/rl/advantage.py` | `clm_recipe(...)` pure functions (reward with penalties, a_eff, success gate). Tejas adds T/O/H functions below it in the same file. |
| `infra/run_eval.py` | Modal fan-out: grid YAML → shards → `run_episode` (import path) → trajectories JSONL on volume `teachclm-runs` |
| `infra/train_arm_a.py` | Modal launcher for SkyRL with our generator on N×H100; seed/steps/GPUs as args |
| `teachclm/metrics/behaviors.py` | Behavior tagger for edit diffs (separate from Sahil's `edits.py`) |
| `configs/base.yaml`, `configs/m5_grid.yaml`, `configs/arm_a.yaml` | Shared base + run configs |
| `analysis/plot_m5.py`, `analysis/plot_rl.py`, `analysis/plot_behaviors.py` | Poster plots |
| `tests/test_flops.py`, `test_baselines.py`, `test_qwen_chat.py`, `test_advantage.py`, `test_stepwise_output.py`, `test_behaviors.py` | Unit tests |

## Decisions in this plan (flag to the team; change if they object)

1. **Arm A success** = all sub-questions correct (needed for the a_eff gate). Reward = fraction of sub-questions correct (EM), minus the CLM penalties. Log the a_eff-nonzero rate; if success is too rare, use reward ≥ 0.5 and say so.
2. **Scale:** LoRA (rank 32) instead of full fine-tuning; group size 8 instead of 32. LR, KL, clip and lengths are fixed **jointly with Tejas** in `configs/base.yaml`, so A and T are matched.
3. **No DAPO dynamic sampling:** groups with zero variance get zero advantage anyway, and the SkyRL notes say dynamic sampling can drop custom keys. Document this as a deviation.
4. **Trainer backend:** FSDP + LoRA first (that's what the smoke test used). If 9B memory or step time is bad, switch to Megatron as in `examples/train/megatron/run_megatron_dapo_qwen3.5_9b.sh`.
5. **Compute account:** cost = GPUs × hours × the hourly rate, and the Sunday-night deadline caps the hours. Rough range for 3 seeds is $300–700, decided by the 9B step-time run (Chunk 6). If it exceeds Yash's remaining credits, launch on Tejas's or Sahil's account (the code doesn't depend on the account).

## Step-by-step checklist

Each **chunk** is one unit to hand to Claude in auto mode. 🔒 = waits on a teammate.

**Git rule:** no PRs. Every "Commit + push to main" means: `uv run pytest` passes, then `git pull --rebase`, then commit and push. Yash only touches his own files, plus one-line registrations in shared ones.

### Chunk 0: Messages + deploys (now, ~30 min)
- [x] Send the team status message (H0/H1/H2 ETAs)
- [x] `uv run modal deploy infra/retriever.py` and `uv run modal run infra/retriever.py::check` → PASS
- [x] `uv run modal deploy infra/serve_vllm.py` and `uv run modal run infra/serve_vllm.py` → PASS
- [x] Start `uv run modal run --detach infra/skyrl_smoke.py` (builds the SkyRL image and confirms the baseline still trains)

### Chunk 1: Retriever + vLLM scaling (~1.5 h)
- [x] `retriever.py`: replace the shared file handle + lock with `os.pread(fd, ...)`; keep FAISS batch search; `max_containers` from env; add a `load_test` entrypoint (64 concurrent queries, prints queries/s and p50/p95)
- [x] `serve_vllm.py`: `max_containers` from env; optional `--enable-lora --lora-modules` from a volume path
- [x] Redeploy; check passes; load test shows ≥10× the serialized throughput
- [x] Commit + push to main

### Chunk 2: FLOPs (~1 h)
- [x] `metrics/flops.py`: `to_atif(calls, model_key) -> Trajectory` (cut a segment wherever a prompt doesn't extend the previous one); `episode_flops(...)`; summary calls via `aux_prefill_tokens` / `aux_gen_tokens`
- [x] `tests/test_flops.py`: an append-only episode matches a hand-computed value; an edited episode cuts segments; the aux term adds correctly
- [ ] Commit + push to main

### Chunk 3: Baselines as pure functions (~2 h)
- [x] `truncate(messages, cap, tokenizer)`: drop the oldest whole turns after the pinned system + task until under the cap
- [x] `summarize(messages, cap, lm, ratio=0.9, keep_recent=2)`: past 0.9×cap, one LM call writes a factual summary of older turns (open questions, found answers, failed searches); returns new messages + aux token counts
- [x] `mem1_prompt(questions)`: MEM1's prompt verbatim; `mem1_step(state, response, info)` keeps only the last response + newest `<information>`; parse `<search>` / `<answer>`; `[HINT]` lines; stop strings
- [x] `tests/test_baselines.py`: truncate keeps pinned messages and gets under the cap; summarize triggers only past the threshold; MEM1 pruning keeps exactly the prompt, last response and newest info
- [ ] Commit + push to main

### Chunk 4: Arm A generator, tested with a toy agent (~3 h). This is the M8 rewritten-context test.
- [x] `rl/qwen_chat.py`: render with the stock Qwen3.5 template + bash tool; parse `qwen3_coder` tool calls; test parsing against a real reply from our vLLM server
- [x] `rl/advantage.py`: `clm_reward(em_frac, no_tool_call, format_fail)`, `a_eff(flops, success)` with the success gate and clip; unit tests on hand-made groups (fewer than 2 successes → 0, clip bounds, failures → 0)
- [x] `rl/stepwise.py`: generator emitting one sample per LM call (`is_last_step`, `trajectory_ids`, reward on the last step, `step_bonus` on edit-only steps); `ClmTrainer` adds `w_eff * step_bonus` to advantages after `super()`; `ClmPPOExp.get_generator` / `get_trainer`
- [x] Toy agent: a 3-turn episode whose turn 2 **deletes turn 1 from its own history** (prompt 2 is not a prefix extension)
- [x] `infra/train_arm_a.py`: Modal launcher (SkyRL image + our package); run toy on Qwen3.5-0.8B for 3 steps
- [x] **Exit:** ≥2 optimizer steps, finite loss, more training sequences than trajectories, the bonus visible in logged advantages → the M8 rewritten-context risk is closed
- [x] Commit + push to main

### Chunk 5 🔒 H0/H1 (types stub + loop): wire into the team's code (~2 h)
- [ ] If no stub by 14:00, push one from `implementation_plan.md` (with Tejas's OK) and tell the team
- [ ] Policy wrappers for Truncate / Summarize / Mem1Loop; register in `policies.py`
- [ ] `rl/engine_client.py`: LMClient on SkyRL's engine (token IDs + logprobs, tool calls via `qwen_chat`) → **H3 to Tejas**
- [ ] `infra/run_eval.py`: grid YAML → shards → `run_episode` → JSONL (trajectory, EM, FLOPs, edit records) on volume `teachclm-runs`; resumable; per-cell summary table
- [ ] Smoke: 2 tasks × all policies on ContextBench or a toy task via `run_eval`
- [ ] Swap the toy agent in `stepwise.py` for the real `run_episode` + `engine_client`

### Chunk 6 🔒 H2 (task + N/cap): M5 grid + 2B + 9B sizing (~3 h hands-on, then runs overnight)
- [ ] `configs/m5_grid.yaml`: Full, Truncate, Summarize, Mem1Loop, Clm zero-shot, Sahil's skills × N ∈ {2,4,8,16} × ~200 tasks; launch with `TEACHCLM_VLLM_MAX` raised
- [ ] 2B: arm A on ~16 easy tasks → reward rises (overfit); hand-check token IDs vs logged prompt/response and the edit-turn mask on 3 samples
- [ ] 9B: 3–5 steps to measure step time, memory, a_eff-nonzero rate → pick steps / GPUs per seed so arm A ends by Sun ~22:00 → **send numbers to the team** (Tejas sizes T/O/H the same way)

### Chunk 7 🔒 H4 (starting prompt + teacher + oracle, Sun AM): launch arm A
- [ ] `configs/arm_a.yaml` with the M6 starting prompt; launch 3 seeds (on the account chosen in decision 5); checkpoints every K steps to a volume
- [ ] Watch the first 2 steps of each seed (loss finite, rewards non-degenerate), then leave it running

### Chunk 8: While RL runs (Sun day)
- [ ] `metrics/behaviors.py`: rule-based tags (drops observation / summarizes / notes ledger / prunes after checkpoint / rewrites plan) + `tests/test_behaviors.py`; hand-check 30 edits
- [ ] `analysis/plot_m5.py`: accuracy vs FLOPs per N; check whether the paper's ordering (CLM ≥ Summarize at fewer FLOPs) appears
- [ ] Checkpoint eval path: serve the first arm-A checkpoint (LoRA) → `run_eval` on held-out tasks → works end to end; share it with Tejas for T/O/H

### Chunk 9: Results (Sun night → Mon morning)
- [ ] Evaluate every arm-A checkpoint on full episodes
- [ ] `analysis/plot_rl.py`: accuracy vs compute per arm, compute to reach A's final accuracy (with T/O/H results from Tejas)
- [ ] Harmful-deletion rate over training (Sahil's oracle on checkpoint rollouts); behavior frequencies per policy and across checkpoints (M10)
- [ ] Plots into the poster; notes for the write-up (baselines + results)

## Verification

- **Unit tests:** `uv run pytest tests/` (flops, baselines, qwen_chat, advantage, stepwise output shape, behaviors).
- **Infra:** `retriever.py::check` + `load_test`; `serve_vllm.py` check; a `run_eval` smoke on 2 tasks writes JSONL with EM + FLOPs per episode.
- **Arm A:** the toy run on 0.8B (rewritten context trains); 2B overfit on 16 tasks; the token-ID / mask hand check; 9B step-time run.
- **End to end:** one arm-A checkpoint served with LoRA and scored by `run_eval` before Monday.

## Risks and fallbacks

- **H0/H1 late:** Chunks 1–4 need nothing from teammates. If there's no stub by 14:00, Yash pushes it.
- **H2 late:** the M5 grid starts later and runs overnight; it doesn't block RL.
- **9B FSDP+LoRA OOM or too slow:** use Megatron (SkyRL's Qwen3.5-9B example), then a shorter context or fewer steps. The plan's own fallback order (fewer steps → fewer seeds → 4B for RL) applies only if the 9B can't finish by Sunday night.
- **Cost too high (worst case):** in order:
  - fewer GPUs per seed (2 instead of 4) with fewer steps;
  - ~100 tasks per M5 grid cell instead of 200;
  - a shorter context cap;
  - 2 seeds for arm A;
  - Qwen3.5-4B for RL only.

  Also set a Modal spending limit and a hard GPU-hour cap per seed in `train_arm_a.py`.
- **Success too rare for a_eff:** the threshold fallback from decision 1, documented.
