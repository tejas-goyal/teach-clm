# BrowseComp-Plus: every number so far

Written 30 Nov 2026 for the poster. Each number is marked **measured**, **estimate** or **projected**.
Nothing here is from MEM1.

Setup, unless a row says otherwise: Qwen3.5-9B, thinking on, 28K context budget (the harness stops at 26,624
tokens), up to 80 task turns, temperature 0.7. Judge: GPT-5.4-nano with the DeepSearchQA rubric, as in the
CLM paper's RL table. An unanswered question counts as wrong. Compute is the paper's metric: prefix-reuse
PFLOPs per question (1 PFLOP = 10^15 FLOPs), computed from logged token counts.

Question sets: 200 held-out questions (never trained on), 100 validation questions (never trained on, used
to check training), 530 training questions.

---

## 1. Zero-shot accuracy and compute (measured)

200 held-out questions.

| Setup | Accuracy | ± 95% | Answered | Edits per episode | Model calls per episode | Episodes that died at the limit | PFLOPs per question |
|---|---|---|---|---|---|---|---|
| CLM, released settings | 13.5% | 4.7 | 28 | 0.7 | 18.2 | 175 | 2.79 |
| + adaptive reminder | 23.0% | 5.8 | 48 | 6.0 | 35.6 | 124 | 3.72 |
| + guided brief (prompt only) | 38.5% | 6.7 | 84 | 13.7 | 72.5 | 17 | 5.92 |
| + adaptive reminder and guided brief | 38.5% | 6.7 | 86 | 18.7 | 79.0 | 0 | 5.32 |

- "Adaptive reminder": the harness tells the model to compact when fewer than two recent search results
  still fit. It is the CLM code's own default; the released config uses a later, fixed point.
- "Guided brief": a paragraph in the task prompt telling the model when and how to compact.
- The 2.79 was computed on all 830 questions. On all 830, released settings score 14.6% ± 2.4.
- Paired against released settings on the same 200: adaptive +9.5 points (p = 0.003), guided +25.0,
  adaptive + guided +25.0.

CLM paper's own numbers, for reference (830 questions): 28.8% at 1.52 PFLOPs before RL, 42.5% at 1.34 after.

## 2. Ceiling: a stronger model writes the edits (measured)

Same agent and searches. Whenever the harness asks for a compaction, Claude Sonnet 5.5 writes that one
reply; the 9B does everything else. Adaptive reminder, no guided brief, 100 held-out questions.

| Who writes the edits | Accuracy | PFLOPs per question |
|---|---|---|
| The 9B itself | 24% (23.0% on all 200) | 3.72 |
| Stronger model | 71% ± 8.9 | 3.19 (the 9B's calls only) |

- The stronger model never saw the gold answer.
- It wrote 63% of the edit turns (722 of 1,141); on the rest the API declined and the 9B's own edit stood.
  So 71% comes from replacing about two thirds of the edits.
- Its edits shrank the context on 94% of turns, to a median 27% of its size. The 9B's shrank it on 50%.

## 3. Baselines on the 100 validation questions (measured)

These are what trained models are compared against.

| Untrained model | Accuracy | Answered | Calls | Edits | PFLOPs per question |
|---|---|---|---|---|---|
| Unguided (adaptive reminder) | 19.0% ± 7.7 | 22 | 34.4 | 6.2 | 3.68 |
| Guided (adaptive reminder + guided brief) | 40.0% ± 9.6 | 46 | 72.0 | 16.9 | 4.83 |

---

## 4. The reward and how it changed

Arm T scores each sampled reply to one frozen, near-full context. A reply that is not an applied edit
scores 0.

| Version | Formula | What changed, and why |
|---|---|---|
| v3 (first) | space × retention × faithfulness | space: 1 if two search results fit after the edit. retention: gold facts kept, plus a record check (past queries and opened document ids still listed, weight 0.5). |
| v3, tweak 1 | same | Space credit only once the context is past half the budget, to match the prompt's advice. |
| v3, tweak 2 | same | Teacher moved from Claude Sonnet 5.5 to DeepSeek V4.1 Flash. The two agree: correlation 0.92 on 120 edits. |
| v4 (current) | size × retention × faithfulness | size: charges the context left **plus the reply's own tokens**; full credit up to 15% of the budget, none from 30%. Record check replaced by the teacher's own list of work already done (weight 0.25, no gold data). |

Why v4: training on v3 raised the teacher's score but lowered accuracy and raised compute (section 6).
The record check paid for listing every query and document id, with no limit, and nothing charged for
longer notes.

## 5. Checks on the reward (measured, no training involved)

| Check | Result |
|---|---|
| v3 on real edits: stronger model's against the 9B's (150 each) | 0.74 against 0.42 |
| v4 on the same 300 edits | 0.78 against 0.29 |
| v3 pilot, guided setup: groups of 8 replies whose scores differ beyond noise | 34 of 40 (85%) |
| v4 pilot, unguided setup: groups with any signal | 8 of 40 (20%); only 7% of replies score above 0 |
| v4 hand-built notes: good / padded with ids / queries without results / wipe | 1.00 / 1.00 / 0.27 / 0.00 |
| v4 grader noise: same edit graded twice | 0.02 |

Reward options compared on 1,280 identical replies (trained and untrained model, both kinds of context).
"Trained minus untrained" should not be positive, because the v3-trained model is worse on the task.

| Rule | Trained minus untrained | Longer notes score lower? | Groups with signal |
|---|---|---|---|
| v3 | +0.06 | no (+0.02) | 19 of 40 |
| Fixed size lines + queries-only record | −0.09 | yes (−0.90) | 24 of 40 |
| Size compared inside the group + queries-only record | +0.05 | weakly (−0.37) | 22 of 40 |
| Fixed size lines + teacher's work list (became v4) | −0.15 | yes (−0.69) | 26 of 40 |

That table used tighter size lines (2,500 / 5,000 tokens) and did not charge reply tokens; v4 as trained
uses about 4,000 / 8,000 and charges them.

---

## 6. RL results so far: the first reward, v3 (measured)

Guided setup, LoRA rank 32, 32 contexts × 8 replies per step, 10 steps. Evaluated on the 100 validation
questions against the untrained model in the same setup.

| Model | Teacher score, 40 unseen contexts | Accuracy | Answered | Calls | Edits | Reply tokens per episode | PFLOPs per question |
|---|---|---|---|---|---|---|---|
| Untrained | 0.756 | 40.0% | 46 | 72.0 | 16.9 | 19.8K | 4.83 |
| After 5 steps | 0.836 | 32.0% | 38 | 85.6 | 22.2 | 47.2K | 6.48 |
| After 10 steps | 0.897 | 34.0% | 43 | 82.2 | 21.9 | 105.1K | 7.01 |

- Accuracy differences are not significant (p = 0.13 and 0.33). The compute rise is.
- The whole teacher-score gain was the record check (0.71 → 0.86); gold facts kept stayed at 0.86.
- A first 10-step run at learning rate 1e-5 did not move the model at all (probe 0.753 against 0.756).
  The table is the second run, at 1e-4 with four updates per step.
- This is the reason for v4. It is a negative result for v3, not for arm T.

## 7. RL with the current reward, v4 (measured, 10-step check)

Unguided setup (adaptive reminder, plain prompt), so the model has to learn to compact without being told
how. 10 steps on 2 H200s, about 7 GPU-hours in all (about 3.7 for the first 5 steps). 100 validation
questions, one run per model.

| Model | Accuracy | ± 95% | Answered | Calls | Edits | Died at the limit | Reply tokens per episode | PFLOPs per question | PFLOPs per correct answer |
|---|---|---|---|---|---|---|---|---|---|
| Untrained, plain prompt | 19.0% | 7.7 | 22 | 34.4 | 6.2 | 60 | 8.8K | 3.68 | 19.4 |
| Arm T, 5 steps | 46.0% | 9.8 | 62 | 65.2 | 15.4 | 0 | 27.9K | 4.49 | 9.8 |
| Arm T, 10 steps | 45.0% | 9.8 | 61 | 78.5 | 20.4 | 0 | 46.2K | 5.68 | 12.6 |
| Untrained, guided prompt | 40.0% | 9.6 | 46 | 72.0 | 16.9 | 0 | 19.8K | 4.83 | 12.1 |

- Against untrained with the same plain prompt: +27 points at 5 steps, +26 at 10 (both p < 0.001).
- Against the guided prompt: +6 and +5 points, not significant (p = 0.24 and 0.41).
- Compute per question went up, not down: the untrained model is cheap because 60 of 100 episodes die
  at the context limit. Per correct answer, 5 steps halves it.
- Steps 6 to 10 added compute (+27%) and no accuracy; replies kept getting longer.

Teacher score on 40 unseen contexts: 0.120 untrained, 0.431 at 5 steps, 0.564 at 10. Share of replies
that are applied edits when told to compact: 27%, 85%, 93%. Edits with a misstatement: 0%, 5%, 7%.

Not yet done: the full 70-step run, and the 200 held-out questions.

---

## 8. Training compute (teacher cost left out)

| Per training step | Arm T (ours) | Outcome recipe at the paper's batch size | Ratio |
|---|---|---|---|
| Sampled | 256 single replies | 256 full episodes | |
| Model calls trained on | 256 | 9,200–18,400 | 36–72× |
| Tokens trained on | about 5M | about 96–192M | 19–38× |
| GPU-hours | 0.62 (guided); 0.74 (unguided, with resampling) | about 17–33 | 27–53× |
| Rough FLOPs, in PFLOPs | about 465 | about 9,500–18,700 | 20–40× |
| 70 steps, GPU-hours | about 43–52 | about 1,200–2,300 | |

- Arm T: **measured** on H200s (9.25 minutes per step on 4 GPUs; 22 minutes on 2 GPUs in the unguided
  setup, where about five batches are sampled to find 32 groups with signal).
- Outcome recipe: **estimate** from our own measurements (36–72 model calls per episode, about 10,400
  tokens per call, our time per sequence). It was not run at this size. The paper used 64 H200s for 70
  steps and does not report the duration.
- FLOPs: **estimate**, 2 × parameters × tokens, about five forward passes' worth per trained token.
- Teacher (DeepSeek V4.1 Flash): about 1 cent per group of 8 replies.

## 9. Projections for arm T on BrowseComp-Plus (projected, not measured)

| | Zero-shot, unguided | Arm T, projected | Prompt-only baseline | Ceiling (section 2) |
|---|---|---|---|---|
| Accuracy | 23.0% | 35–40% | 38.5% | 71% |
| PFLOPs per question | 3.7 | 3.2–5.3 | 5.3 | 3.2 |
| Training cost | none | about 45–70 GPU-hours for 70 steps | none | none |

Basis: untrained, the model compacts on only about a quarter of the turns where it is told to. The prompt
alone fixes that and gives 38.5%. v4's main signal is "compact when told, and keep it small", so matching
the prompt-only number without the prompt is the realistic first target. The compute range is bounded by
the ceiling run (3.2) and the prompt-only run (5.3). No convergence time has been measured; the training
cost is the measured step time multiplied out.

---

## 10. Ready-made poster lines

- **23% → 71%**: accuracy when a stronger model writes the edits; same agent, same searches (measured).
- **30–50×**: less GPU time per training step, 0.6 against about 17–33 GPU-hours (ours measured, theirs
  estimated).
- **13.5% → 38.5%**: zero-shot accuracy from prompt and reminder changes alone (measured).
- **19% → 46%**: arm T after 5 training steps, about 4 GPU-hours, no prompt help (measured, 100
  validation questions, one run).
- The 35–40% projection in section 9 was written before this result; section 7 replaces it.
