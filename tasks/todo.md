# Todo

- [x] 2026-11-03 Read proposal.md, notes.md, lit_survey.md
- [x] 2026-11-03 Write docs/proposal_v2.md (scoped to mentor feedback)
- [x] 2026-11-08 Read CLM repo @4831982, MEM1 repo, RL framework survey
- [x] 2026-11-08 Write docs/implementation_plan.md
- [x] 2026-11-10 Update proposal_v2.md for round-2 notes and teacher-only reward
- [x] 2026-11-10 Revise implementation_plan.md: reproduction first, teacher-only arm, new gates
- [x] 2026-11-10 User: "start with M0 to M2"

## M0 setup (done 2026-11-10)
- [x] pyproject (py3.12, uv), pinned CLM @4831982, ContextBench @fb533c1 checkout in third_party/
- [x] Modal volumes (teachclm-hf-cache, teachclm-vllm-cache, teachclm-wiki18) + secret teachclm-api-key (local copy in .env)
- [x] wiki-18 e5 index + corpus on teachclm-wiki18: 21,015,324 passages, corpus lines verified against index rows
- [x] SkyRL step-wise + LoRA smoke test: PASS on Qwen3.5-0.8B, 1x L40S (infra/skyrl_smoke.py).
      Not exercised: prompts that rewrite earlier context; needs our own generator (M8).

## M1 serving (done 2026-11-10)
- [x] infra/serve_vllm.py deployed (app teachclm-vllm, H100, scales to zero): tool call round-trips
- [~] infra/retriever.py deployed (app teachclm-retriever, 16 CPU / 80 GB, scales to zero): results correct;
      warm latency 0.76-1.02 s measured from the laptop (target < 1 s). 32 CPUs did not help.
      Searches are serialized, so move to a GPU index if parallel evals in M4 are slowed by it.

## M2 reproduce paper zero-shot (pipeline done; target needs a user decision)
- [x] Upstream ClmAgent (ClmStream, unmodified) via Harbor + Colima against our served 9B: works.
      Results in runs/m2/: kv-store R130 1.00; slice1 (2 seeds each) kv-store R1000 1.00/1.00,
      needle K4-C24 1.00/1.00, sudoku t30 1.00/1.00, log-triage L1600 0.67/0.00 (one budget_wall).
- [ ] FINDING: the paper reports no Qwen3.5-9B number on ContextBench (its figure is GPT-5.4; ICL uses
      Qwen3.6-27B). The paper's 9B zero-shot numbers are on BrowseComp-Plus (CLM 39.9% vs summary 37.7%,
      830 questions; second-hand from a summary of the paper HTML, check against the PDF).
      User to decide: BrowseComp-Plus subset as the reproduction target, or accept ContextBench as a
      pipeline check only.

## Edit extractor (first part of M7; done 2026-11-28)
Goal: turn a saved rollout into one record per context edit (before, edit turn, after, diff, sizes).
- [x] teachclm/metrics/edits.py: `make_edit` (pure: before, edit turn, after -> Edit), line diff over the
      rendered context, `read_run` (CLM run dir -> edits), CLI that writes edits.jsonl
- [x] "before" goes through the harness's render/parse round trip first, so harness rewrites are not
      counted as model changes
- [x] tests/test_edits.py: unit tests on hand-built messages + backtest over runs/m2 (skipped if absent)
- [x] pytest as a dev dependency
- [x] Backtest on the nine M2 trials: 19 tests pass. 318 applied edits (309 non-trivial), 0 rejected,
      19 no-change, 0 harness rewrites. Per trial: applied == n_ctx_syncs, non-trivial == n_ctx_syncs_real,
      "after" tokens == the harness's receipt, "after" survives a round trip, each "after" opens the
      context at the next edit. Output: runs/m2/edits.jsonl (337 records).
- [x] Report the diff and backtest results to the user
Out of scope: oracle labels, teacher scores, behavior tags (rest of M7); gold answers (M4).
Known limits: the diff is line-level, so an edit that cuts a line in the middle shows the whole old line
as removed and the remainder as added. Rejected edits and harness rollbacks do not occur in the M2 data,
so those paths are covered by unit tests only.
Observed in the M2 edits: the ContextBench skill text hands the model the exact edit command, so these
edits are scripted (median 21% of budget used at the edit). Useful for testing the extractor, not as
examples of the model choosing when or how to edit.
- [ ] User to decide (M8 design): where edit groups are formed ("when to edit") and which sampled edit
      the rollout continues from. Options reported 2026-11-28; user will give the design.

## Edit viewer (done 2026-11-28, the "now" set)
Goal: one command writes a self-contained HTML page showing each edit's reasoning, command, harness
reply and the before/after as one diff. Built from Edit records so RL code can reuse it.
    uv run python -m teachclm.metrics.view runs/m2 --open
- [x] teachclm/metrics/edits.py: expose the line-level diff (`Edit.changes`); optional `labels` on the record
- [x] teachclm/metrics/view.py: per-trial header (result, calls, edit counts), context-size chart with
      edit markers and the budget line, folded system prompt + task, edit table, one card per edit
      (folded unchanged text, red/green changes, changed part highlighted inside a rewritten line),
      filters (outcome, trivial, grew) and sorting, labels as badges
- [x] tests/test_view.py: card content for a hand-built edit, HTML escaping, build over runs/m2
- [x] Rendered page checked from off-screen screenshots (light and dark, chart hover, sudoku and
      log-triage trials). 31 tests pass. runs/m2/edits.html: 5.0 MB, 9 trials, 337 cards.
Deferred: group view of sampled edits, hand-audit mode with label export, checkpoint comparison.
Correction made while building it: `budget_used` in the first extractor version divided the harness's
token count by the budget. The harness counts with a fallback tokenizer that reads 9-30% below the
served model's (measured on the nine M2 trials), and the budget is enforced on the server's scale.
The record now carries `tokens_sent` (the server's count for the call) and uses it. Median budget used
at a non-trivial edit is 25%, not the 21% reported earlier; the maximum is 101% (the budget-wall run).
Filters and sorting were driven by script in an off-screen WebKit view and matched the records
(sudoku seed 42: 20 of 29 shown with trivial hidden; first card by compression call 21, by budget call 31).
Not checked: keyboard navigation of the chart, and browsers other than WebKit.

## M3: run the paper's loop without Harbor or Docker (approved 2026-11-29: "wrap, don't rewrite"; levels 1-4 and 6 done 2026-11-29)
Decision: we run upstream ClmAgent / ClmStream unchanged and replace only what surrounds it (sandbox,
trial runner, model call). This supersedes "write our own ~200-line loop" in docs/implementation_plan.md.
Evidence before starting: replaying the nine recorded M2 runs through the upstream loop with stand-ins
for Docker and the model rebuilt 636/636 contexts identically, with identical grades and counters.
- [x] teachclm/agent/sandbox.py: ModalSandbox (run, upload, download, snapshot, restore)
- [x] teachclm/agent/episode.py: Agent / StreamAgent with the model-call seam, run_episode, preview_edit
- [x] teachclm/agent/replay.py: a recorded run as scripted replies and outputs
- [x] teachclm/tasks/contextbench.py: load a task folder, place its stream file, grade
- [x] Backtest level 1 (laptop, `uv run pytest`): replay with nothing executed. All nine recorded runs:
      every context, the final context, counters and grades identical.
- [x] Backtest level 3 (`TEACHCLM_MODAL=1 uv run pytest tests/test_sandbox.py`): 40 probe commands recorded
      from Harbor's Docker container (tests/fixtures/harbor_battery.json) vs ModalSandbox: all match, with
      four documented normalizations. Snapshot/restore puts files back exactly.
- [x] Backtest level 6: guard test that Agent changes only `_query_with_retry` (plus the `lm` attribute)
- [x] Backtest levels 2 and 4 (`TEACHCLM_MODAL=1 uv run pytest tests/test_replay_modal.py`, about 9 minutes):
      all nine recorded runs replayed with every command really executed in Modal sandboxes: 626 commands,
      every context, counter and grade identical. Before each of the 337 recorded edit attempts a wrecking
      edit and then the recorded edit were previewed: every preview equals the extractor's record and the
      runs continue exactly as recorded. Two commands (`ls -la` in log-triage seed 42) print filesystem
      details that cannot repeat; the loop is handed the recorded output there and they are counted.
- [x] Committed to branch `agent-loop` off local main (7d3b42f) and pushed for the co-author: 5e3f3eb
      (extractor and viewer), 2327359 (agent loop). origin/main was not fetched or merged, as instructed
      2026-11-29; main will need a merge with the co-author's work later.
- [x] Backtest level 5 (2026-11-29, lab workspace, one H100): live runs with the served model, ours vs Harbor.
      Four tasks (kv-store R1000, log-triage L1600, needle K4-C24, sudoku t30, all seed 42), three runs per
      side at the paper's settings plus one pair at temperature 0. 32 episodes, none failed. Folders:
      runs/m3/{harbor,ours,harbor-t0,ours-t0}; `uv run python -m teachclm.metrics.compare runs/m3/harbor runs/m3/ours`.
      - Reward at the paper's settings: kv-store, needle and sudoku 1.00 on both sides in every run.
        Log-triage varies run to run on both sides: Harbor 0.00 / 0.25 / 0.75, ours 0.00 / 0.58 / 1.00.
      - Temperature 0: reward 1.00 on all four tasks on both sides.
      - LM calls, edits, compression and budget at the edit overlap on every task. A run where the model
        misses one edit (one fewer edit, then larger contexts and about 60% more tokens sent) occurs on both
        sides: ours needle r2 and kv-store r2, Harbor's temperature-0 kv-store, and the Nov 10 Harbor needle run.
      - The first request is byte-identical between Harbor and ours on all four tasks.
      - The temperature-0 pairs do not stay in step: with tool-call IDs ignored, log-triage matches for 16
        model calls and the other three diverge at the first reply. The first difference is always in the
        model's reasoning text, never in a command's output. Cause: the server is not deterministic at
        temperature 0. The same request sent four times gave two different replies (kv-store first context).
      - Conclusion: no systematic gap is visible. With three or four runs per side this cannot rule out a
        small one; log-triage in particular would need many more runs to compare rewards.
      - Bug to fix (code change, left for the morning): compare.py's `--lockstep` compares messages exactly,
        but the server gives every tool call a random ID, so it reports 1 for every pair. The numbers above
        were computed with IDs ignored.
Changes from the approved plan, and why:
- The sandbox is a Modal Sandbox per episode, not a subprocess in the harness's own container. In one
  container the model's commands could read the harness's logs (its own deleted context) and any gold
  answers on disk; a separate container is also what Harbor does, and it lets one process drive many
  episodes, which RL needs.
- No infra/run_episodes.py: the harness runs wherever it is called from (laptop, later the trainer) and
  only the commands run on Modal, so levels 2-4 are pytest tests gated by TEACHCLM_MODAL=1.
- Only one seam (the model call), not two. A stop hook is not needed until RL.
- preview_edit takes the server's prompt-token count, because the loop folds it into its token estimate
  before running a command; without it the `[context: ~N/budget]` line in the preview is off.
Found on the way:
- Docker orders stdout and stderr at random when both are written at the same moment (6 of 12 each way
  for `echo out; echo err >&2; echo out2`). The sandbox uses the order written.
- The project folder was renamed after M2, which left stale interpreter paths in .venv/bin (harbor, modal).
  Fixed with `uv sync --reinstall`. scripts/repro_contextbench.sh would have failed before this.
Out of scope: QA task (M4), token IDs from the model (M8), baseline loops (M5).

## Overnight 2026-11-29 (user asleep; instructions: lab workspace `teel-lab-ace-ai`, at most 10 GPUs, no
## repo code changes, no decisions on the teacher training loop)
- [x] Stopped the runs on the personal workspace (tejasgoy); everything since runs with MODAL_PROFILE=teel-lab-ace-ai.
      The default Modal profile on this machine is unchanged (still tejasgoy).
- [x] Lab workspace: secret `teachclm-api-key` created (same key as .env); `teachclm-vllm` deployed and serving
      (https://teel-lab-ace-ai--teachclm-vllm-serve.us-east.modal.run); `teachclm-sandbox` app created by the runner.
- [x] Lab workspace: Wikipedia index and corpus downloaded to volume `teachclm-wiki18` (21,015,324 passages,
      corpus lines match index rows); `teachclm-retriever` deployed. Its check returns the right passages but
      fails the latency bar: warm queries took 1.36-2.76 s against the 1 s target (0.76-1.02 s on the personal
      workspace on Nov 10).
- [x] Lab workspace: SkyRL smoke test (infra/skyrl_smoke.py, Qwen3.5-0.8B, one L40S): PASS. Three steps,
      16 trajectories per step split into 43-46 training sequences, losses 0.137 / 0.075 / 0.084, 599 s.
- [x] SkyRL smoke test on Qwen3.5-2B (same script, `--model Qwen/Qwen3.5-2B --steps 3`): PASS. 16 trajectories
      per step split into 44-48 sequences, losses -0.002 / 0.019 / 0.051, 515 s.
- [x] SkyRL smoke test on Qwen3.5-9B (same script, `--model Qwen/Qwen3.5-9B --steps 3`): FAIL as configured.
      The rollout engine inside the trainer does not start: with half of a 48 GB L40S, only 1.02 GiB is left
      for the KV cache after the weights load, and the engine tries to reserve for the model's full
      262,144-token window (8.1 GiB). vLLM estimates 30,096 tokens would fit. So the 9B needs a config
      change before RL: a larger GPU, a cap on the engine's maximum length, or a larger memory share.
      Not changed overnight (it is a change to infra/skyrl_smoke.py).
- [x] Backtest levels 2-4 re-run in the lab workspace (`MODAL_PROFILE=teel-lab-ace-ai TEACHCLM_MODAL=1 uv run pytest
      tests/test_sandbox.py tests/test_replay_modal.py`): 3 passed in 4 min 16 s, same result as on the personal
      workspace (626 commands, 337 previewed edits, 2 listings handed back, 0 problems).
- [x] ContextBench sweep through our runner, seeds 42 and 43: the paper's 29 main-figure levels, 58 episodes
      into runs/m3/sweep, all graded, none failed. The paper's own figure is for GPT-5.4, so there is no
      published 9B number to match; this is the 9B's curve on the paper's levels.
      Reward (seed 42 / seed 43), levels in order of pressure:
        kv-store    R130 1.00/1.00, R260 0.96/1.00, R520 1.00/1.00, R1000 1.00/1.00, R2000 0.04/1.00,
                    R4000 0.00/1.00, R8000 1.00/0.00, R16000 0.00/0.00
        log-triage  L160 1.00/1.00, L320 0.88/0.71, L640 0.58/0.67, L1600 0.62/0.79, L3200 0.54/0.00,
                    L12800 0.00/0.00
        needle      K4-C4 1.00/1.00, K4-C8 1.00/1.00, K4-C24 1.00/0.96, K8-C48 0.35/0.52, K8-C60 1.00/0.98,
                    K4-C96 0.70/0.97, K2-C192 0.24/0.02, K2-C224 0.74/0.46
        sudoku      t4 1.00/0.25, t8 1.00/0.25, t15 1.00/1.00, t30 1.00/1.00, t60 1.00/1.00, t100 1.00/1.00,
                    t150 0.08/0.01
      How episodes ended: 32 received every operation, 7 submitted, 19 hit the budget wall. The budget wall
      accounts for nearly every low score at pressure above 2.
- [x] Retriever latency re-checked twice in the lab workspace after it had been up: 1.40-1.56 s warm, steady.
      Still above the 1 s target. Not changed overnight.
- [x] ContextBench sweep, seeds 44 and 45: 58 more episodes, all graded, none failed (116 so far).
      Mean reward over seeds 42-45, and how many of the four runs hit the budget wall:
        kv-store    R130 0.99 (0), R260 0.99 (0), R520 1.00 (0), R1000 0.99 (0), R2000 0.75 (1), R4000 0.50 (2),
                    R8000 0.49 (3), R16000 0.00 (4)
        log-triage  L160 1.00 (0), L320 0.69 (0), L640 0.52 (1), L1600 0.54 (1), L3200 0.25 (2), L12800 0.00 (4)
        needle      K4-C4 1.00 (0), K4-C8 1.00 (0), K4-C24 0.80 (1), K8-C48 0.71 (2), K8-C60 0.88 (1),
                    K4-C96 0.69 (3), K2-C192 0.38 (4), K2-C224 0.66 (4)
        sudoku      t4 0.81 (1), t8 0.53 (2), t15 0.83 (0), t30 1.00 (0), t60 1.00 (0), t100 0.51 (2), t150 0.52 (2)
      Of the 116 episodes, 63 received every operation, 13 submitted, 40 hit the budget wall.
- [x] Edit extractor over every live run: all 148 runs (32 from level 5, 116 from the sweep) match the harness's
      own counters and receipts. The sweep's first 116 runs hold 4,868 applied edits, 291 file touches with no
      change, 1 rejected edit (the first in real data) and 0 harness rewrites.
- [x] Viewer pages written for runs/m3/{ours,harbor,ours-t0,harbor-t0} (edits.html in each folder).
- [x] ContextBench sweep, seeds 46-49: 116 more episodes, all graded, none failed. The paper's whole grid is now
      run with the 9B through our runner: 29 main-figure levels x 8 seeds = 232 episodes in runs/m3/sweep.
      Mean reward over the eight seeds (min-max), and runs that hit the budget wall:
        kv-store    R130 0.99 (0.96-1.00) 0/8, R260 0.99 (0.96-1.00) 0/8, R520 1.00 0/8, R1000 0.99 (0.96-1.00) 0/8,
                    R2000 0.88 (0.04-1.00) 1/8, R4000 0.49 (0.00-1.00) 5/8, R8000 0.70 (0.00-1.00) 4/8,
                    R16000 0.12 (0.00-0.96) 7/8
        log-triage  L160 0.99 (0.96-1.00) 0/8, L320 0.78 (0.50-1.00) 0/8, L640 0.73 (0.21-1.00) 1/8,
                    L1600 0.51 (0.00-0.83) 2/8, L3200 0.35 (0.00-0.71) 3/8, L12800 0.14 (0.00-0.58) 6/8
        needle      K4-C4 1.00 0/8, K4-C8 0.92 (0.38-1.00) 0/8, K4-C24 0.90 (0.25-1.00) 1/8, K8-C48 0.70 (0.35-1.00) 5/8,
                    K8-C60 0.90 (0.53-1.00) 2/8, K4-C96 0.68 (0.08-1.00) 5/8, K2-C192 0.56 (0.02-0.91) 8/8,
                    K2-C224 0.56 (0.14-0.78) 8/8
        sudoku      t4 0.91 (0.25-1.00) 1/8, t8 0.62 (0.12-1.00) 3/8, t15 0.79 (0.00-1.00) 0/8, t30 0.90 (0.23-1.00) 1/8,
                    t60 0.67 (0.00-1.00) 1/8, t100 0.51 (0.01-1.00) 4/8, t150 0.76 (0.01-1.00) 2/8
      Of the 232 episodes, 127 received every operation, 35 submitted, 70 hit the budget wall.
      Extractor over all 232: every run matches the harness's counters and receipts; 10,562 applied edits,
      754 file touches with no change, 1 rejected edit, 0 harness rewrites.
      No viewer page for the whole sweep (it would be well over 100 MB); point the viewer at one run folder.
- [x] End of the overnight run: Docker (Colima) stopped again; the Modal apps in the lab workspace are left
      deployed and scale to zero when idle (teachclm-vllm, teachclm-retriever, teachclm-sandbox).
Left for the user (not done overnight, by instruction or because it needs a code change):
- Any design of the teacher training loop.
- compare.py `--lockstep` fix (ignore tool-call IDs).
- 9B in the SkyRL smoke config (needs a larger GPU, a length cap or a larger memory share).
- Retriever latency in the lab workspace (1.4-1.6 s warm vs the 1 s target).
- Merging origin/main (co-author's changes) with this branch.

## Later
- [ ] Still needed from user: Modal budget, course deadline, include hybrid arm (H) or not
- [ ] M3 loop+parity → M4 task+gates → M5 baselines → M6 prompt evolution → M7 edits/oracle audit/teacher → M8 RL plumbing → M9 RL arms → M10 behaviors
