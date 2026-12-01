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

## Parity on BrowseComp-Plus before RL (approved 2026-11-29)
Paper facts (from the PDF, Appendix E): all 830 questions; search = top 10 snippets of 512 tokens,
document reader capped at 8,192 tokens; temperature 0.7, top-p 0.95, thinking on, 4,096 generated
tokens, six rollback retries.
- Figure 17 setup: 100 turns, 23,560-token budget, judge "Qwen3.5-27B" (read as Qwen3.6-27B) at
  temperature 0 with the BrowseComp-Plus grading template. Target: CLM 39.9% (summary 37.7%).
- Table 2 setup (before RL): 80 turns, 28K budget with a 2,048 reserve, judge GPT-5.4-nano with the
  DeepSearchQA rubric, SGLang. Target: CLM 28.8% at 1.52 PFLOPs/question (summary 34.7% at 4.01).
- Not in the paper or repo: the retriever, the task brief, why the two setups differ by 11 points.
  Asked the authors: facebookresearch/context-language-models issue #16.
User decisions: default to Qwen3-Embedding-8B now (no waiting on the authors); run both setups;
skip the summary baseline.
- [x] 1. PFLOPs with the model's own tokenizer: 1.31x the tiktoken count on 40 sweep episodes, so the
         overnight sweep is about 1,180 PFLOPs, not 900.
- [x] 2. infra/bcp_retriever.py deployed (teachclm-bcp-retriever, one L40S). Our encoder reproduces the
         stored document vectors (cosine min 0.99997 on 24 documents). Evidence qrels: nDCG@10 20.8,
         recall@5 14.9, @100 48.6, @1000 77.4.
- [x] 3. teachclm/tasks/browsecomp.py + bcp_tool.py; 7 unit tests. First brief made the model call
         `bcp_search` as a tool (rejected by the harness); reworded, 24/24 first calls then used bash.
- [x] 4. Both full runs, 830 questions each, inside Modal (infra/bcp_run.py; a first launch from the
         laptop at 128 parallel died on connection errors and was discarded). No episode used the
         network outside the two commands.
- [x] 5. Judges: Qwen3.6-27B on an H200 (it runs out of memory on an 80 GB H100), BrowseComp-Plus
         template; GPT-5.4-nano with the DeepSearchQA rubric (from that benchmark's report), run
         locally so the OpenAI key stays on this machine.
- [x] 6. Trainer-engine check (infra/skyrl_engine_check.py, uncommitted): PASS. Prompt token ids
         identical 20/20, reply structure identical 20/20. kv-store R1000 at 100 episodes per side:
         mean reward 0.907 (SkyRL engine, vLLM 0.30.0, L40S) vs 0.912 (our server, vLLM 0.33.0, H100);
         episodes below 0.9: 12 vs 9 (p = 0.65). The 5/32 vs 1/32 seen earlier was chance.
         Side finding: about one kv-store R1000 episode in ten fails on either engine, so the
         overnight sweep's 8-seed means (0.995 at this level) are noisier than they look.
         For the rollout generator: SkyRL's stock generator sends no tool schema and has thinking
         off; ours must send both, carry earlier reasoning_content, and parse the tool call itself.

RESULT (2026-11-29): parity not reached.
| setup    | paper | ours, Qwen 27B judge | ours, GPT-5.4-nano | answered | budget wall | edits/episode | PFLOPs/q (paper) |
| table2   | 28.8% | 14.46% +- 2.39       | 14.58% +- 2.40     | 127      | 697 (84%)   | 1.0           | 2.79 (1.52)      |
| figure17 | 39.9% |  9.04% +- 1.95       |  9.28% +- 1.97     |  81      | 761 (92%)   | 0.5           | 2.03 (n/a)       |
- When the model answers it is right (121 of 127, 77 of 81). The gap is episodes that never answer:
  74% never attempt an edit, and one search adds ~5,000 tokens, a fifth of the budget.
- Next command after a budget reminder is an edit: 0.1% (25%), 3.6% (50%), 12.4% (75%), 37.1%
  (persistent reminder near the limit); table2 setup.
- Likely cause: our brief has no context-management advice; the paper's brief is not released (issue #16).
- Not identified: why the first pass gave up on ~170 questions (they ran fine on restart).
User decisions (2026-11-29): do not chase the paper number; train on a 630/200 split of
BrowseComp-Plus (teachclm/tasks/bcp_split.json, seed 0). Baseline on the held-out 200: 13.5%
(table2), 8.5% (figure17), GPT-5.4-nano judge.
- [ ] Teacher design: decisions 2-4 (where groups form, how a non-edit is scored, what follows a
      group) are with the user. Nothing built.
- [ ] Not committed: everything from 2026-11-29 after e8d7e2a.
Custom parts (ours, so parity risks): the task brief, the tool output format, the retriever choice.

## Teacher scorer (plan approved 2026-11-29; user decisions recorded here)
Design decisions (user): groups form at the 75% and near-limit reminders; a reply that is not an
edit scores as "freed nothing"; the rollout stops after the group and the pool of contexts is
refreshed with the current model. Score = space x retention x faithfulness (multiplied); half
credit when only a document id survives; a reply that submits the answer scores 1 if correct, 0 if
wrong; coverage check first. Backups only if this fails: imitate the best of 8, teacher-written
edits, forced-edit groups.
- [x] 1. teachclm/teacher/needs.py + bcp.py (literal matcher, 8 unit tests) and the coverage check
         (infra/teacher_check.py::coverage; a first run hung on a slow pattern in the document-id
         matcher, fixed with a test). By the literal matcher, share of contexts at a reminder point
         that hold something the task needs (the answer in words, or an evidence document id):
         table2 62.5% at the near-limit reminder (1,957 contexts, 471 episodes; answer in words
         40.7%) and 51.5% at the 75% reminder (3,270 contexts, 718 episodes; answer in words 25.1%);
         figure17 55.9% and 50.4%. Of 879 applied edits in table2, 310 had the answer in words
         before: 235 kept it, 38 kept only a gold document id, 37 lost it. The gold answer is
         found by its words in one of its gold documents for 765 of 830 questions.
- [x] 2. teachclm/teacher/score.py. User decision: the teacher is Claude (Sonnet 5.5, Opus 5.5 if
         needed), three separate calls, one per quality; the literal matcher is a cross-check.
         Needed facts are listed once per context and reused for every reply from it.
- [~] 3. scripts/teacher_validate.py on Sonnet 5.5 (results in runs/teacher/):
         hand-built cases 12/12; 120 real edits (table2, last applied edit per episode);
         30 mutation families; repeat on 20.
         v1 prompts: 62/120 score 0, faithfulness failed 43, retention over-strict on compound facts.
         v2 prompts (atomic facts, claim-level retention, material misstatements only): 57/120
         score 0, mean 0.41, faithfulness failed 40; space = arithmetic in 120/120; retention agrees
         with the literal matcher on 46 of 51 kept answers; episode correct 43/52 when the edit
         kept the answer vs 7/16 when it dropped it (p = 0.004); mutations: where the original
         scores above 0 (20/30) it beats wipe, no-op, answer-removed 20/20 and invented year 9/9;
         invented year caught 15/15; the other 10 originals are 0 on faithfulness.
         Repeat (v1): space and faithfulness identical 20/20, retention identical 10/20, mean
         absolute difference in score 0.054.
         Not done: the 40 hand-read labels; Opus comparison.
         OPEN (user): faithfulness as a hard gate zeroes a third of real edits, as often in
         correct episodes as in others; a model decline currently counts as 0.
         Cost so far about $58 on the Anthropic key, about $0.19 per scored edit.
- [x] 4. Live pilot (scripts/teacher_pilot.py, runs/teacher/pilot_table2.json): 40 contexts from
         training questions (the first 75% reminder and the first near-limit reminder of an
         episode, 20 each), 8 sampled replies each, edits really run on a copy in a sandbox.
         320 replies: 256 searches, 17 reads, 25 applied edits, 6 edit commands that changed
         nothing, 15 other, 1 answer (correct, scored 1). Groups whose replies get different
         scores: 6/20 near-limit, 2/20 at 75% (my earlier estimate of 7 and 4 in 10 was wrong: it
         used the edit rate after repeated reminders). Applied edits: 16/25 above 0, mean 0.57.
         Where needed facts were in the context the teacher separates edits in the same group by
         retention (0.85 vs 0.35, 0.75 vs 0.85, 0.78 vs 0.89). 15/25 edits were made with no needed
         fact in the context: there the score is space x faithfulness only, and a wipe that keeps
         no record of the searches scores 1.0.
         OPEN (user): (a) low signal density with groups of 8 at first reminders; (b) no
         protection for the agent's own trail (queries tried, documents opened); (c) the
         faithfulness gate; (d) drop the space call; (e) teacher cost for a full run.
Open question from the user: one teacher instance per quality (space, retention, faithfulness)?
  Answered: three separate calls, same model.

### Scorer v3 and the headroom pilot (user decisions 2026-11-29: "go with your recommendations, comfortable at 2, run the pilot, use smarter rule")
Decisions (user):
1. A group point is any call where less than one typical observation still fits (not "at a
   reminder"). The pool is balanced: half the contexts hold something the teacher knows is needed.
2. The agent's trail is protected by a mechanical check in the dataset adapter: the share of
   earlier search queries and opened document ids still listed after the edit, weighted below the
   answer.
3. Faithfulness fails only when a needed fact is misstated or the notes present as settled an
   answer the context did not contain. Other misstatements are logged without penalty.
4. Space is computed, not asked of the model. "Comfortable" is room for 2 observations.
Plan:
- [x] a. score.py: space computed (COMFORTABLE = 2); the retention call also reports "misstated"
         facts and the answer the notes present as settled; a follow-up call with the context
         before only when that answer is not found there by its words; the old broad faithfulness
         prompt is an optional audit that does not touch the score; a model decline gives
         "no verdict"; no model call when space is 0.
- [x] b. bcp.py: `trail` (queries and opened document ids; TRAIL_WEIGHT = 0.5, my choice, the
         stored parts let it be changed without new calls). On the 183 real edits: mean share 0.80.
- [x] c. Tests 74 passed. teacher_validate.py on Sonnet 5.5:
         cases 17/17 (two prompt fixes on the way: leaving a detail out is not "misstated"; the
         grader gives its reason before the status).
         120 real edits: 22 score 0 (was 57), mean 0.63 (was 0.41); 16 zero on space, 5 on
         faithfulness (4 misstated needed fact, 1 settled answer not in the context; the broad
         audit would have failed 37); 34 notes present a settled answer; retention mean 0.79;
         episode correct 40/46 when the edit kept the answer vs 6/14 when it dropped it.
         Mutations, 74 families (71 with the original above 0): the original beats wipe 71/71,
         no-op 71/71, answer line removed 68/71, search record removed 52/58, a year changed
         outside the answer 38/42.
- [x] d. infra/teacher_check.py::contexts (headroom rule) and ::rooms. In the 630 training
         episodes of table2: 5,507 of 12,531 requests are sent with under one observation of
         room, in 615 episodes. They hold 839 of the 922 edit commands (15.2% of replies; 0.7%
         where two or more observations fit). 3,261 of those 5,507 replies were rolled back.
         By state, under one observation: near-limit reminder 1,508 requests, 39% edit commands;
         75% reminder 2,454, 7%, and 82% of replies rolled back; after a tool result 979, 2%.
- [x] e. Pilot, runs/teacher/pilot_table2_headroom.json: 40 points (one at random per episode,
         20 holding something needed, 20 not), 320 replies: 269 searches, 31 reads, 12 applied
         edits (mean 0.84, none at 0), 4 edit commands that changed nothing, 2 answers (both
         right), 2 other. Groups whose replies get different scores: 5/40 (3/20 with something
         needed, 2/20 without); by state: near-limit reminder 3/8, 75% reminder 1/24, after a
         tool result 0/5, other 1/3. Two groups have two different scores above 0.
         The placement rule did not raise the share of groups with signal (8/40 in the first
         pilot). Both pilots together: near-limit reminder states 9/28, 75% reminder 3/44.
OPEN (user): how to get enough groups with signal (sample many and drop the equal ones; bigger
groups; weight the pool to near-limit states; forced-edit groups). TRAIL_WEIGHT.
Anthropic spend for this round about $28 (the mutation run was 74 families, not 30: about $23).

### Getting to about 50% pass rate with groups of 8 (user's target, 2026-11-29; proposal pending)
Measured on the saved table2 run, 630 training episodes (infra/teacher_check.py::pressure,
runs/teacher/pressure_table2.json) and both pilots (80 groups):
- Pass = an applied edit that buys room. Per reply in the pilots: 2.3% at the 75% reminder (44
  groups), 9.4% at the near-limit reminder (28 groups). 67 of 80 groups have no pass; 8 have 2 to 6.
- Per request in the run, applied edits: near-limit reminder 33.8% (13.9% at the first such
  request of an episode); 75% reminder under one observation 13.4% (5.7%); right after a
  rollback 1.8%, and 58% of those replies are rolled back again.
- The rollback notice ("condense this turn") is pinned by upstream right after the task message,
  not at the end (clm_agent/harness.py::_note_rollback). The 9B ignores it.
- Released bcp.yaml has persistent_nudge_ratio 0.9: the urgent band is 10% of the wall (2,662
  tokens), narrower than one search result (about 5,000). Upstream has
  persistent_nudge_ratio "adaptive" (band = 2 x the largest of the last 3 tool outputs) for this.
  Not tried.
Not committed: the `pressure` job in infra/teacher_check.py.

## Grounding the baseline before RL (approved 2026-11-29)
The goal, restated by the user: a training method for CLM that reaches the same or higher task
success for less compute than the paper's recipe. The comparison is against the paper's METHOD
rerun in our setup, not against its table.

Concerns, each with the step that answers it (keep this table current):
| # | Concern | Answered by | Status |
|---|---|---|---|
| C1 | Our pre-RL baseline is half the paper's (14.5% vs 28.8%) | Step 1; authors' reply to issue #16 | answered: the brief lacked context advice. Guided brief 38.5% (paper pre-RL 28.8%) |
| C2 | Outcome reward is sparse at a 14% start, so their recipe looks handicapped | Step 1 (higher start, same for both arms); step 5 (their pass rate) | start is now 38.5% with the guided brief; step 5 still to measure their pass rate |
| C3 | Can better editing raise accuracy here at all? | Step 2 (headroom) | answered: yes. Claude's edits give 71% against 24% for the 9B's own edits on the same 100 questions. Correction (29 Nov): Claude wrote only 722 of the 1,141 edit turns; on 419 it returned an empty reply (cause not logged) and the 9B's reply stood. Its edits shrank the context on 94% of turns to a median 27% of its size; the 9B's on the other turns shrank it on 50%. 86% of Claude's notes carry a next-step plan, so part of the gain may be planning, which the teacher does not score |
| C4 | Our pass rate is 2-9% per reply; target about 50% with groups of 8 | Step 1 variants raise the edit rate; step 6 pilot; warm start only if still low | waits on step 3 |
| C5 | What we compare against, for a main-track paper | Step 3 (frozen protocol), step 4 (reference points), step 5 (their recipe) | waits on step 3 |
| C6 | Edits from one context score alike; grader noise is about 0.05 | GRPO design (step 6) | open |
| C7 | We train on benchmark questions; the teacher sees gold answers | State it; decide the training set at step 3 | open |
| C8 | Cost of their recipe on the 9B is unknown | Step 5 | open |
| C9 | The teacher's API cost must be in our compute budget | Step 3 (protocol) | deferred to paper writing (user, 30 Nov) |
| C10 | A prompt alone may reach the paper's post-RL accuracy; what is left for RL to show? | Final numbers of steps 1 and 2; compute per question | partly answered: the prompt reaches 38.5-40%, Claude's edits 71% on the same questions, so about 30 points remain; the guided setups cost 5.3-5.9 PFLOPs per question against 3.2 with Claude's edits and 1.3-1.5 in the paper, so compute is a second place to win |

Steps:
- [ ] 1. Raise the pre-RL baseline, held-out 200, table2 setup, GPT-5.4-nano judge. Baseline 13.5%.
         a. table2-adaptive: upstream's adaptive urgent reminder (its code default; bcp.yaml pins 0.9).
         b. table2-guided: context-management advice in the brief, adapted from docs/prompt.md
            (a lab mate's prompt for the MEM1 task).
         c. table2-adaptive-guided: both.
- [ ] 2. Headroom: table2-adaptive, but every turn that follows the urgent reminder is written
         by Claude Sonnet 5.5 (same information as the agent, told to use only the context). First
         100 held-out questions, from this machine (the Anthropic key stays here). Compared with
         1a on the same questions: the only difference is who writes at the reminder.
         Running since 2026-11-29 20:40 (1a) and 21:00 (1b, 1c, 2): Modal runs
         table2-adaptive-heldout, table2-guided-heldout, table2-adaptive-guided-heldout (volume
         teachclm-bcp-runs); local run runs/bcp/table2-adaptive-editor (100 questions).
         Smoke: with the guided brief all 8 episodes compacted with `cat >` notes; the editor's
         first turns are proper compactions where the 9B would have searched. The editor cannot
         be forced to call the tool (the API refuses); if it gives no command the 9B's reply stands.
         INTERIM at 21:14 (early finishers only, so every rate is biased up; GPT-5.4-nano judge):
         same 44 questions: baseline 22.7%, adaptive 27.3% (+4.5, p = 0.75), guided 45.5%
         (+22.7, p = 0.002), adaptive + guided 47.7% (+25.0, p = 0.003). Edits per episode 1.3 /
         4.6 / 12.3 / 15.8; model calls 21 / 31 / 65 / 67; at the wall 33 / 26 / 5 / 0.
         Headroom, same 51 questions: adaptive 25.5%, adaptive + Claude edits 84.3% (+58.8,
         gained 30, lost 0). Floor if every unfinished question fails: 43 of 100.
         Audit of 53 finished editor episodes: the answer first appears in a search or read in
         44, in an editor turn in 1, never in words in 8: the editor is not supplying answers.
         On the editor's 445 turns the 9B's own reply was an edit command 355 times.
         New concern C10: a prompt alone may reach the paper's post-RL number; what is left for
         RL, and at what compute (the guided brief triples the model calls per question).
         FINAL (2026-11-29 22:30; held-out, GPT-5.4-nano judge, DeepSearchQA rubric; files in
         runs/bcp/<name>, full logs on the Modal volume, the editor run only on this machine):
         | run | n | accuracy | answered | edits/episode | model calls | ended at the wall | PFLOPs/q |
         | table2 (released settings) | 200 | 13.5% +-4.7 | 28 | 0.7 | 18.2 | 175 | 2.79 (full 830) |
         | table2-adaptive | 200 | 23.0% +-5.8 | 48 | 6.0 | 35.6 | 124 | 3.72 |
         | table2-guided | 200 | 38.5% +-6.7 | 84 | 13.7 | 72.5 | 17 | 5.92 |
         | table2-adaptive-guided | 200 | 38.5% +-6.7 | 86 | 18.7 | 79.0 | 0 | 5.32 |
         | table2-adaptive + Claude edits | 100 | 71.0% +-8.9 | 77 | 9.6 | 47.3 | 4 | 3.19 (9B only) |
         Paired with the baseline on 200: adaptive +9.5 (gained 28, lost 9, p = 0.003); guided
         +25.0 (54, 4); adaptive + guided +25.0 (56, 6). On the editor's 100 questions: baseline
         16, adaptive 24, guided 40, adaptive + guided 39, Claude edits 71 (vs adaptive: gained
         47, lost 0). Edit turns do not count toward the 80 turns (as in the paper): 122 and 133
         guided episodes used all 80 task turns.
         Editor audit (100 episodes, 71 correct): the answer first appears in a search or read
         in 72 (61 of the correct ones), on an editor turn in 5 (three rewordings of text in the
         context, one from a search, one a translated journal name), never in words in 23. Of 29
         failures the answer never surfaced in 18. On 1,141 editor turns the 9B's own reply was
         an edit command 942 times. Editor cost $73 (32.6M input, 0.84M output tokens).
- [x] 1 and 2 done. 
- [ ] 3. Freeze the setup and protocol (user decision, after 1 and 2).
- [ ] 4. Reference points on the frozen setup: zero-shot, summarization, prompt-only. (approved)
- [ ] 5. One small run of the paper's outcome-reward recipe: cost per step, its pass rate. (approved)
- [ ] 6. Pass-rate pilot for our recipe on the frozen setup, then GRPO design.

### Trainer-side scoping (background agent, 2026-11-29; read from SkyRL source at the pinned commit, nothing run)
- Paper's RL recipe (Appendix E, checked against the PDF text): GRPO on 3,040 OpenResearcher prompts;
  8 prompts x 32 rollouts per step; 70 steps; learning rate 1e-6; binary reward from GPT-5.4-nano
  (DeepSearchQA) plus an efficiency term (weight 0.25) and penalties; 16 H200 for the policy and 48
  for rollouts; checkpoint chosen on 500 held-out OpenResearcher questions. LoRA or full
  fine-tuning is not stated. That is 17,920 episodes; not runnable at that size on our 10 GPUs.
- SkyRL: subclass BasePPOExp, implement GeneratorInterface.generate (template: the harbor example).
  Step-wise rows are independent, so a rewritten context is fine; rewards are per episode only.
  Single-turn groups: one row per reply, reward a float; no path for pre-computed samples.
  The engine can return token ids over HTTP (tools and thinking on); unconfirmed that they
  include the reasoning. LoRA requests must name the adapter.
- 9B on one L40S failed for memory in the old smoke; needs a length cap near 33K and a bigger card.
- Agent's estimate: about 22 hours to a working single-turn-group step, about 19 more for the
  full-rollout recipe (its riskiest part). Not verified by me.
- Open: LoRA or full fine-tuning; episodes in-process or in containers; which judge gives
  training rewards inside Modal; importance sampling; the training question set.

### 30 Nov: teacher on DeepSeek, headroom follow-ups
- Teacher model switched to DeepSeek V4.1 Flash on Fireworks (`accounts/fireworks/models/deepseek-v4p1-flash-1017`,
  the dated snapshot). `Teacher` takes a Fireworks model id; key `fireworks_api_key`. Hand-built cases: 17/17.
- Why Claude's editor replies were empty (replayed 4 of them): `stop_reason=refusal`, category
  `reasoning_extraction` (3 of 4 refused again). Not a bug in our code; the editor call had no fallback.
- Guided vs adaptive + guided: guided hit the limit at least once in 160 of 200 episodes and used all
  6 retries in 58 (mean 7.3 turns rolled back); the combined setup hit it in 10 of 200 (mean 0.2).
  Of the 17 guided deaths, 7 never edited (dead within 12-19 calls), 10 died late after 4-20 edits.
  Same 17 questions in the combined setup: 3 correct. Other 183: guided 77, combined 74.
- Headroom run, all 1,141 editor turns: Claude 722 turns -> 669 applied edits (93%); 9B 419 turns ->
  213 applied (51%), 85 no change, 28 rejected, 20 trivial, 73 no edit command.
- [x] Check #4: DeepSeek teacher on 150 Claude edits and 150 9B edits from the headroom run (applied edits only).
  Mean score Claude 0.736, 9B 0.421; per editor turn (non-applied = 0) about 0.68 against 0.21.
  Zeros: Claude 34 (33 for space, all because 2 results still fit before the edit); 9B 69 (68 for
  space: 24 had room already, 44 freed too little). Among edits that bought room: retention 0.95 vs
  0.82, trail 0.95 vs 0.75; faithfulness failed 1 vs 0. Episodes with both authors: Claude's mean
  higher in 43, lower in 11 (p < 0.001). Caveat: the 9B's edits are from turns where Claude was refused.
  DeepSeek against Sonnet on the same 120 edits: correlation 0.92, mean abs difference 0.059, same
  zero/non-zero call on 117. No verdict on 1 of 300 and 7 of 697 calls. Tokens: 15.2M in, 0.97M out.
- [ ] Open for the design: the brief says compact at half the budget, where the space term gives 0
  (room for 2 results already); and a look-ahead check for whether the note's next step helps.
- Decided by the user (30 Nov): freeze adaptive + guided; no form term; no look-ahead (C).
- Where requests sit by context fill (held-out runs, `infra/teacher_check.py::fills`, runs/teacher/fills_*.json).
  Adaptive + guided, 15,795 requests: under 50% 10,106 (edit applied 0.7%); 50-62% 2,356 (19%);
  62-81% 3,189 (97%); over 81% 144 (89%), in 77 of 200 episodes. Urgent reminder showing: 3,666
  requests, edit applied on 97.7%. Guided only: over 81% 2,472 (75%), 62-81% 2,791 (23%, no reminder there).
  So the old placement rule (less than one result fits = over 81%) finds 0.9% of requests in the frozen
  setup, and the half-budget space line changes the verdict for 448 of 3,741 applied edits (12%).
- [x] Decided by the user (30 Nov): space line at half the budget (`DUE = 0.5` in score.py); training groups
  placed where the urgent reminder shows (`export_contexts(rule="reminder")`). Tests 76 passed; cases 17/17.
- [ ] Running: frozen setup on 100 training questions (`table2-adaptive-guided-train` on the Modal volume).
- [ ] Then: export group points, reward pilot (40 groups x 8 replies, DeepSeek teacher), report spread
  within groups against grader noise, which term drives it, and 10 groups read by hand.
- [ ] Then: GRPO design decisions (user), trainer build, one-step smoke, short run, full run, 2x2 evaluation
  (untrained / trained x plain / adaptive + guided).

### GRPO design: recommendations put to the user (30 Nov), awaiting refinement
Evidence: paper Appendix E and Section 4.2 (scratchpad paper text); the released CLM package has no
training code (harness and two configs only). OpenResearcher is public on Hugging Face (about 15M
documents, precomputed Qwen3-Embedding-8B indexes, questions with answers and gold documents).
- Training questions: paper 3,040 OpenResearcher, test all 830 BCP. Recommend 630 BCP training questions
  now (100 of them held back for validation), OpenResearcher as the follow-up.
- LoRA or full: not stated; 16 H200 for the policy and lr 1e-6 suggest full. Recommend LoRA rank 32,
  subject to the memory check.
- Step shape: paper 8 prompts x 32 episodes, 70 steps, lr 1e-6, wd 0.1, clip [0.2, 0.28], KL 0.01,
  truncated importance sampling, zero-variance groups dropped. Recommend 32 contexts x 8 replies, 70
  steps, same sampling and clip/KL; lr 1e-5 for LoRA; drop groups whose spread is below grader noise.
- Group pool: paper fully on-policy. Recommend a fixed pool from the untrained model, refreshed once mid-run.
- Checkpoint: paper best on 500 held-out OpenResearcher, ties to the earlier one. Recommend the same rule
  on 100 validation questions, every 10 steps; the 200 held-out questions are run once at the end.
- Infra: Fireworks key stored as Modal secret `teachclm-fireworks-key`. Checks running: 9B smoke on an
  H200 with a 32,768 length cap, memory probe (infra/skyrl_memory_check.py), reply token ids on BCP contexts.

### Unattended session (30 Nov, user asleep): log
User's instructions: go with the recommendations; go step by step (pilot -> trainer build -> one-step
test -> 10-step run with a 50-question evaluation -> full run), never skip a check; small tweaks
(learning rate, LoRA rank, batch sizes) are mine to make; anything that changes the reward, the
frozen setup, the training questions or the evaluation waits for the user. My own limits: stop
before a full run projected above about 100 GPU-hours or teacher spend above about $100; at most 10 GPUs.
DeepSeek V4.1 Flash on Fireworks is listed at about $0.22 / $0.66 per million tokens (input / output);
a second figure of $0.30 / $1.20 appears on the same page, so treat the higher one as the bound.

- [x] Trainer check 1: SkyRL step-wise GRPO + LoRA on Qwen3.5-9B, one H200, engine capped at 32,768
  tokens (`infra/skyrl_smoke.py --model Qwen/Qwen3.5-9B --gpu H200 --max-model-len 32768`): PASS.
  3 steps, losses 0.171 / 0.044 / 0.073, 630 s. (GSM8K, short sequences.)
- [x] Trainer check 2: memory for one forward + backward pass at our lengths (`infra/skyrl_memory_check.py`,
  H200, runs/skyrl_memory_check.json). With gradient checkpointing: 30 / 43 / 63 GiB peak at 8K / 16K /
  28K tokens, LoRA rank 32 and full alike. Without it: 120 GiB at 8K and out of memory beyond. So
  gradient checkpointing is required and one 80 GB card holds a 28K sequence. Time per 28K sequence:
  23.5 s with LoRA on all linear layers, 4.1 s full (the LoRA figure may include warm-up; to be
  re-measured in the one-step test). Full fine-tuning also needs the optimizer's state on top.
- [x] Trainer check 3: reply token ids from SkyRL's engine on 12 BrowseComp-Plus contexts (3K-20K tokens;
  `infra/skyrl_engine_check.py --bcp`, runs/skyrl_engine_check_bcp.json). Prompt ids identical to our
  server and to the Hugging Face tokenizer 12/12. The reply's ids equal the completion-token count
  12/12, hold the reasoning and the tool call, and every token has a log-probability, on both the
  chat path and the raw token-in path.
- [x] Frozen setup on 100 training questions (`table2-adaptive-guided-train`): 100 finished, 36 answered,
  no errors. 1,900 reminder points in 99 episodes (997 hold something needed, 903 do not).
- BUG found by the pilot's first run and fixed before anything trained on it: `kind_of` treated a reply
  starting with `cat ` as a read, so `cat > LIVE_CTX_MAIN.txt <<EOF` (the edit the guided brief teaches)
  was scored 0 as "other". Now only a reader with no redirection is a read; whether an edit applied is
  decided by running it (teachclm/teacher/replies.py, test added). The two earlier pilots were barely
  affected (0 and 2 of 320 replies).
- [x] Reward pilot on the frozen setup: 40 reminder points x 8 replies, DeepSeek teacher
  (runs/teacher/pilot_table2-adaptive-guided-train_deepseek-v4p1-flash-1017.json). PASS.
  - 310 of 320 replies are applied edits (9 searches, 1 read). Mean score 0.73.
  - Scores span more than the grader's noise (0.05) in 34 of 40 groups, more than 0.2 in 26. Median span
    0.33. Three groups have all scores equal.
  - What differs inside a group: retention in 33 of the 34; edit-or-not in 8; faithfulness in 4.
  - Zeros among applied edits: 29 (16 on space, 13 on faithfulness, 0 on retention). The 16 space zeros
    are two whole groups whose context was under half the budget (12.2K and 12.8K tokens) although
    the reminder was showing. Pool choice made: such points are left out of the training pool (5% of
    points); the reward rule is unchanged. The other way to remove them, crediting any edit made under
    a reminder, changes the reward and is the user's call.
  - Hand-read (3 groups): faithfulness zeros are real (a note that moves three named players to the
    wrong list; notes that record the gold answer as "rejected"). In contexts that hold no needed fact
    (17 of the 40 groups) the score is the trail check alone: the share of earlier queries and opened
    document ids the note still lists. By design (TRAIL_WEIGHT), but it means about half the training
    signal is "keep the search record". For the user to weigh.
  - Teacher tokens: 0.99M in, 0.19M out for 40 groups, about 1 cent per group; 2,240 groups about $20-30.
- [x] Trainer built: infra/reward.py (deployed as `teachclm-reward`: runs each sampled edit in a sandbox and
  scores it, the pilot's code), infra/skyrl_clm/main.py (the generator inside SkyRL), infra/skyrl_train.py
  (launcher, relay to the reward function, logs and adapters on the volume), infra/serve_lora.py (serves
  trained adapters for evaluation), `infra/teacher_check.py::pool` (context pool on the volume).
  100 validation questions are fixed in teachclm/tasks/bcp_split.json (last 100 training ids in file order).
  Pool `pilot100`: 364 contexts from the first 100 training questions, 4 per episode.
- [x] Step 5, one-step test (`--run step1-a --pool pilot100 --steps 1 --groups 4`, one H200, colocated): PASS.
  - 32 replies, all applied edits, all end with the end-of-turn token; mean reward 0.84; 3 of 4 groups
    span more than 0.05 and the fourth was filtered out of the loss, as intended.
  - The trainer's recomputed log-probabilities match the engine's: mean absolute difference 0.039
    (prompt rendering and adapter naming are right). Importance ratio mean 0.77 (top-p 0.95 at sampling).
  - Loss -0.050, KL 0.0037, gradient norm 0.145, clip fraction 0.
  - Time for 32 rows of about 19K tokens on one H200: sampling and scoring 57 s, forward passes 89 s,
    update 153 s. So 256 rows is about 35 minutes on one GPU, about 10 minutes on four: 70 steps is
    about 12 hours on 4 H200s, roughly 50 GPU-hours (inside my 100 GPU-hour limit).
- [x] Checkpoint test (`--run ckpt-test`, 2 steps, `--ckpt-every 1`): SkyRL's full checkpoint writes to the
  volume in 89 s; GPU peak 72 of 141 GiB on one H200 at about 19K tokens.
- [x] Untrained model, frozen setup, on the 100 validation questions (`table2-adaptive-guided-val`,
  GPT-5.4-nano judge): 40.0% +- 9.6 (46 answered, 72.0 calls and 16.9 edits per episode, 0.75M prompt
  tokens per episode). First 50 questions: 46.0% +- 13.8.
- [x] Probe, untrained model: teacher score of 8 replies on each of 40 validation contexts
  (runs/teacher/pilot_table2-adaptive-guided-val_deepseek-v4p1-flash-1017.json): mean 0.756; 317 of 320
  replies are applied edits; 36 of 40 groups span more than 0.05. This is the "before" number for
  every trained adapter (same contexts, `scripts/teacher_pilot.py --adapter <run>/<step>`).
- [ ] Step 6 running: `short10` (10 steps, 32 groups x 8, 4 H200, lr 1e-5, LoRA rank 32). After 5 steps:
  about 8 minutes per step, 24-28 of 32 groups carry signal each step, mean reward per step
  0.78 / 0.84 / 0.77 / 0.86 / 0.82 (different contexts each step, so this is not a learning curve),
  KL to the untrained model flat at 0.004, no clipped ratios. The policy is barely moving at this
  learning rate; if the probe confirms it, the next short run raises the learning rate (a tweak
  the user allowed) before any full run.
- [ ] Pool for the full run: episodes for the other 430 training questions are running
  (`table2-adaptive-guided-train`, 275 of 530 finished at the time of writing).
- [x] `short10` finished: 10 steps in 90 minutes on 4 H200 (GPU peak 63 of 141 GiB each), no failed groups.
  Mean reward per step 0.78 0.84 0.77 0.86 0.82 0.80 0.79 0.88 0.79 0.82; KL to the untrained model
  0.003-0.005 throughout; no clipped ratios. Probe after 5 steps: 0.753 against 0.756 untrained
  (difference -0.003, 95% interval -0.030 to +0.024). The model did not move: learning rate 1e-5 with
  one update per step is too small for LoRA in 10 steps. Not a failure of the reward or the pipeline.
- Adapter serving works: infra/serve_lora.py (vLLM 0.33) loads the adapter the trainer leaves on the
  volume and serves it next to the base model.
- [ ] `short10b` running: same pool and batches, learning rate 1e-4 and four updates per step
  (`trainer.policy_mini_batch_size=8`). Tweak made under the user's allowance.
- [ ] `short10/final` on the first 50 validation questions, to check the evaluation path end to end
  (expected: about the untrained 46%, since the adapter did not move).
- Evaluation-path fault found and fixed before it could mislead: the first evaluation of `short10/final`
  started while the old server container was still answering, so every episode ended on "model does not
  exist" and was written as an unanswered episode (0%). That run (`...-short10-final-val50`) is void.
  The evaluation script now waits until the server lists every adapter and flags a run in which any
  episode ended with an error.
- [x] `short10/final` (the adapter that did not move) on the first 50 validation questions
  (`table2-adaptive-guided-short10-final-val50b`): 42.0% against 46.0% untrained on the same questions
  (gained 7, lost 9, p = 0.80); 4.72 against 4.51 PFLOPs per question. Same model, so this is the noise
  of one run: 16 of 50 questions flip. Accuracy on 50 or 100 questions will only show large effects;
  the probe (teacher score on fixed contexts) is the sensitive measure.
- [x] Episodes for all 530 training questions are done (`table2-adaptive-guided-train`, no errors).
- [x] Pool for the full run: `train530`, 2,336 contexts from 521 training episodes (up to 5 reminder points
  each; 144 points under half the budget left out). Enough for 70 steps of 32.
- [x] `short10b`, probe after 5 steps (20 updates at learning rate 1e-4): teacher score on the 40 unseen
  validation contexts 0.836 against 0.756 untrained: +0.080 (95% interval +0.055 to +0.108), higher in
  33 contexts, lower in 4. So training raises the reward on contexts it never saw.
  WHAT IT LEARNED FIRST (hand-read, and measured on the same contexts):
  - search record kept (the trail check): 0.711 -> 0.858;
  - needed facts kept: 0.858 -> 0.861 (flat);
  - note size: about the same (median 1,882 -> 1,935 tokens after the edit).
  The trained notes list every query, often with all ten document ids each search returned, and in
  contexts where gold says nothing is needed they keep fewer candidate facts. That is what the reward
  asks for (in such contexts the trail check is the whole score), not a degenerate output, but the
  whole early gain is the trail term. Whether it helps the task is decided by the validation
  episodes below. If accuracy falls, the reward needs changing (TRAIL_WEIGHT), which is the user's call.
- [x] `short10b` finished: 10 steps (40 updates) in 92 minutes on 4 H200, no failed groups, GPU peak 63 GiB.
  Mean reward per step, same batches as `short10`:
    short10  (lr 1e-5, 1 update/step):  0.78 0.84 0.77 0.86 0.82 0.80 0.79 0.88 0.79 0.82
    short10b (lr 1e-4, 4 updates/step): 0.77 0.86 0.77 0.86 0.86 0.86 0.87 0.90 0.85 0.88
  KL to the untrained model 0.005-0.012, clipped ratios under 1%, gradient norm 0.05-0.09: stable.
- [x] STEP 6 RESULT: THE CHECK BEFORE THE FULL RUN FAILED. `short10b/step_0005` on the 100 validation
  questions (`table2-adaptive-guided-short10b-step_0005-val`, GPT-5.4-nano judge), against the untrained
  model on the same questions:
    accuracy 32.0% against 40.0% (gained 7, lost 15, p = 0.13); answered 38 against 46;
    PFLOPs per question 6.48 against 4.83; calls 85.6 against 72.0; edits 22.2 against 16.9;
    reply tokens per call 552 against 275; episodes that used all 80 task turns 67 against 55.
  So the teacher's score went up (+0.08 on the probe) while the task got worse and dearer.
  Why (measured):
  - the whole probe gain is the trail check (0.71 -> 0.86); needed facts kept is flat (0.86 -> 0.86);
  - edit replies grew about 25% on training contexts (685 -> 950 tokens) and far more inside real
    episodes, where the list of every earlier query and document id keeps growing; longer notes
    refill the context sooner, hence more edits and more calls;
  - re-scoring the stored probe gradings without the trail term: untrained 0.906, trained 0.909, and
    only 13 of 40 groups carry signal (36 with the trail term). In the guided setup the 9B already
    frees enough space every time and keeps about 90% of the needed facts, so the trail check is
    most of what this reward can still teach, and teaching it hurts.
  THE FULL RUN WAS NOT STARTED. Fixing this means changing the reward or the setup trained on;
  both are the user's decisions. Options are in the hand-off note at the end of this section.
- [x] Second data point, `short10b/final` (step 10, 40 updates), same 100 validation questions:

  | model | teacher probe | accuracy | answered | calls | edits | reply tokens per episode | PFLOPs per question |
  |---|---|---|---|---|---|---|---|
  | untrained | 0.756 | 40.0% +- 9.6 | 46 | 72.0 | 16.9 | 19.8K | 4.83 |
  | step 5 | 0.836 | 32.0% | 38 | 85.6 | 22.2 | 47.2K | 6.48 |
  | step 10 | 0.897 | 34.0% | 43 | 82.2 | 21.9 | 105.1K | 7.01 |

  Paired against untrained: step 5 -8.0 points (gained 7, lost 15, p = 0.13); step 10 -6.0 points
  (gained 10, lost 16, p = 0.33). Neither accuracy drop is significant alone; the compute rise is
  plain and grows with training. Three episodes of the step-10 run died on a 502 from the server
  and were rerun (the runner now retries on a 502); one more was rerun because it may have been
  started twice.

### HAND-OFF (30 Nov, end of the unattended session)
State: every piece of the RL loop is built and tested (pilot, reward service, trainer, adapters,
evaluation). The full 70-step run was NOT started, because the 10-step check failed: the reward
goes up and the task gets worse and dearer. Nothing is committed. No training job is running.

Decisions that are the user's (nothing here was changed):
 A. Where to train. In the guided setup the untrained 9B already frees enough space on every edit
    and keeps about 90% of the needed facts, so the reward has little left to teach except the
    search record. Without the guided brief its edits often fail outright (check #4: an applied
    edit on 51% of edit turns, teacher score 0.21 against 0.68 for Claude's). Training on contexts
    from the unguided setup gives the reward real headroom and matches the paper's framing
    (the skill moves into the weights; the headline test is the plain setup).
 B. The search-record check. As written it rewards listing every earlier query and document id,
    which grows without bound. Options: count queries only; cap it; lower TRAIL_WEIGHT; drop it.
    Without it, only 13 of 40 groups carry signal in the guided setup.
 C. A cost side. Nothing in the reward makes a longer note or a longer reply cost anything once two
    results fit. Options: grade space by the context size after the edit; charge for reply tokens;
    the paper's efficiency bonus.
 D. Whether to measure what the note does next (the look-ahead set aside earlier). The headroom
    run says note quality matters a lot; the current terms do not capture what made those notes good.
My recommendation: A, with B as "queries only at a lower weight" and C as "space graded by size
after the edit", then the same ladder (pilot -> one step -> 10 steps -> validation) before any
long run. With everything built, one such round takes about three hours.

How to rerun a round:
  uv run modal run infra/teacher_check.py::pool --name <episodes run> --pool <pool> --setup <setup>
  uv run modal run --detach infra/skyrl_train.py::main --run <name> --pool <pool> --steps 10 --groups 32 \
      --gpus 4 --lr 1e-4 --extra "trainer.policy_mini_batch_size=8"
  uv run python scripts/teacher_pilot.py --name table2-adaptive-guided-val --groups 40 --adapter <name>/final
  (validation episodes: deploy infra/serve_lora.py with TEACHCLM_ADAPTERS, then
   infra/bcp_run.py::start --validation 100 --adapter <name>/final, wait until the server lists the adapter)

Spend tonight (rough, not metered): about 14 H200 GPU-hours of training and tests, about 25-30 H100
GPU-hours of episodes and serving; Fireworks about 40M input and 6M output tokens (about $10-15 at
the listed price); OpenAI judging of about 450 answers with GPT-5.4-nano.

### Reward options, prototyped on the same replies (30 Nov, after the hand-off)
Data: 40 validation contexts from untrained episodes (U) and 40 from the trained model's own episodes (T),
8 replies each from the untrained model and from `short10b/final`; 1,280 replies, each scored once and
re-scored under every rule (runs/teacher/pilot_*_proto_*.json; scratchpad reward_options.py).
Prototype code (uncommitted): `Teacher.work_done`, `bcp.queries_kept`, `score_replies(prototype=True)`.

| rule | trained minus untrained on T contexts | score vs size, trained replies on T | groups with signal, trained on T |
|---|---|---|---|
| current | +0.062 | +0.02 | 19/40 |
| 1: fixed size thresholds + queries-only record | -0.086 | -0.90 | 24/40 |
| 2: size bonus inside the group (0.25) + queries-only | +0.052 | -0.37 | 22/40 |
| 2x: size ratio inside the group (multiplied) + queries-only | +0.058 | -0.51 | 34/40 |
| 3: as 2, teacher's work list as the record | -0.017 | -0.10 | 24/40 |
| 1+3: fixed thresholds + teacher's work list | -0.146 | -0.69 | 26/40 |

- Only the rules with fixed thresholds rank the untrained model above the trained one on the trained
  model's own contexts. Size compared inside a group cannot see a model whose replies are all long.
- On U contexts every rule still prefers the trained model (+0.07 to +0.14): there its notes are barely
  longer (2,100 against 1,886 tokens) and keep more of the queries.
- The two record checks agree weakly (correlation 0.17-0.33). The work-list prompt is not yet
  validated on hand-built cases; about 1% of teacher calls gave no usable reply.
- All rules follow the needed facts about equally (correlation 0.55-0.89 inside groups).
- New finding: on its own contexts the trained model gives no command at all in 73 of 320 replies
  (23%; untrained on the same contexts 12 of 320). Every rule scores those 0, but training never saw
  them because the pool came from untrained episodes. The pool must be refreshed from the current model.

### New reward (rule v4) and the unguided setup: decided by the user, 30 Nov
User's choices: reward options 1 + 3; charge reply tokens; train on the unguided setup; follow every
step, skip nothing. Poster is a side quest (approximate numbers allowed there, labelled as such).
My choice within "unguided": `table2-adaptive` (adaptive reminder, plain brief); the released setting
produces almost no edits to train on.

Rule v4:  score = size x retention x faithfulness
  size       0 if the context was at or under half the budget, or the edit freed under 5,000 tokens;
             else from cost = context after + reply tokens: 1.0 up to SIZE_FULL of the budget,
             0.0 from SIZE_ZERO, linear between. Now 0.15 and 0.30 (about 4,000 and 8,000 tokens);
             the lines are to be confirmed by the user from the pilot's numbers.
  retention  answer 1.0, each other gold fact 0.25, work record 0.25 (share of the teacher's work
             list still stated; the list is built once per context, no gold data, up to 12 items
             spread over the episode). The search-command check (`bcp.trail`) is not used.
  faithfulness  unchanged.
Code: `size_value`, `Teacher.work_done`, `score_edit(work=..., reply_tokens=...)`, `score_replies(rule="v4")`;
the trainer sends each reply's token count; reward service redeployed. 78 tests pass.

Step 2, grader validation (done):
- Hand-built cases, 8 notes x 3 gradings: good 1.00, next step removed 1.00, padded with ids 1.00 (no gain),
  everything hedged 0.80, ruled-out candidate dropped 0.60, queries without results 0.27 (one of three
  gradings gave 0.60), only the candidate 0.20, wipe 0.00. Order as expected.
- Noise on 40 real edits: the same list graded twice differs by 0.021; a new list and grading by 0.048.
  The list is built once per context in training, so 0.02 is the relevant figure. 2 of 40 edits got no
  usable verdict (about 4% of calls), more than the 1% of the usual grader; those replies are left out.
- 300 real unguided edits (150 by Claude, 150 by the 9B, runs/teacher/work_validate.json):
  context after + reply, 10th/50th/90th percentile: Claude 2,503 / 3,601 / 7,644; 9B 2,118 / 12,330 / 20,598.
  Mean score under v4 by size lines: 2,500/5,000 Claude 0.48, 9B 0.24; 4,000/8,000 Claude 0.78, 9B 0.29;
  4,000/13,312 Claude 0.85, 9B 0.34. All separate the two; the tight lines halve the score of the
  edits that produced 71% accuracy, so they were loosened to 4,000/8,000 pending the user's word.
Running: untrained episodes in `table2-adaptive` on 530 training and 100 validation questions
(slow: about 120 of 630 after 50 minutes; a few ended on server errors and need a rerun).
- [x] Pilot under rule v4 in the unguided setup: 40 reminder points from untrained `table2-adaptive` training
  episodes x 8 replies (runs/teacher/pilot_table2-adaptive-train_deepseek-v4p1-flash-1017.json).
  - Replies: 227 searches, 30 reads, 31 applied edits, 14 edit commands that changed nothing, 13 other,
    2 no command, 1 answer, 2 no verdict. So the untrained model edits on about 10% of replies here.
  - 7% of replies score above 0; 8 of 40 groups have any reply above 0 (5 groups with one, 1 with two,
    2 with seven or eight); 32 groups are all zero.
  - Applied edits: cost (context after + reply) 2,354 / 4,710 / 21,133 at the 10th/50th/90th percentile;
    21 of 31 score above 0, mean 0.70. Widening the zero line from 8,000 to 13,312 adds 2 replies.
  - Reading: the signal here is mostly "edit or do not edit when the reminder shows", in a fifth of
    the groups. USER DECISIONS OPEN: (1) how to handle the sparse groups (my suggestion: resample until
    32 groups with signal per step, as the paper's dynamic sampling does); (2) the size lines
    (my suggestion 15% / 30% of the budget, about 4,000 / 8,000).
- [ ] One-step trainer test under v4 on an unguided pool (`v4-step1`, pool `unguided-a`): running, plumbing only.
- Poster (side quest): its "Accuracy after RL" table is MEM1 (the lab mate's run); the BrowseComp ladder
  cannot fill it. Offered measured BrowseComp numbers and a labelled compute estimate instead.
- User's decisions (30 Nov): sparse groups -> resample until 32 groups with signal per step
  (`trainer.algorithm.dynamic_sampling.type=filter`); size lines 15% / 30% of the budget.
- [x] One-step test under v4 on an unguided pool (`v4-step1`): PASS. 8 groups, 2 with signal, 6 dropped
  from the loss; reply tokens and the work list flow through the reward service.
- [x] Two-step test with resampling (`v4-filter2`, 8 groups per step): PASS. Five batches of 8 contexts
  were needed to collect 8 groups with signal (1, 2, 4, 6, 8); the step trained on 64 rows.
- [x] Untrained model, unguided setup, 100 validation questions (`table2-adaptive-val`): 19.0% +- 7.7,
  22 answered, 34.4 calls and 6.2 edits per episode, 60 episodes ended at the limit, 3.68 PFLOPs per
  question. Guided on the same questions: 40.0%, 4.83 PFLOPs.
- [x] Pool `unguided-b`: 4,701 contexts from 511 untrained unguided training episodes (up to 10 per episode).
- [ ] Running: `v4-short10` (10 steps, 32 groups with signal per step, 4 H200, lr 1e-4, four updates per
  step, pool `unguided-b`) and the untrained probe on 40 unguided validation contexts.
- Pass criteria for the 10-step check, fixed before the run, against the untrained model in the
  unguided setup on the 100 validation questions: accuracy not lower beyond noise; PFLOPs per
  question not higher; answered count not lower; reply tokens per edit and the no-command rate
  not rising; probe: share of replies that are scored edits up, mean score up.
- Poster (side quest): gave measured tables and a labelled projection for arm T (35-40% accuracy,
  3.2-5.3 PFLOPs, 45-70 GPU-hours for 70 steps); declined to supply an unmeasured number as a result.
- [x] Untrained probe, unguided validation contexts, rule v4 (40 contexts x 8 replies,
  runs/teacher/pilot_table2-adaptive-val_deepseek-v4p1-flash-1017.json): mean score 0.118; 86 of 320
  replies are applied edits (27%), 173 searches, 20 reads, 23 edit commands that changed nothing;
  15 of 40 groups span more than 0.05. This is the "before" number for `v4-short10`.
- `v4-short10` was submitted at 13:34 and was still waiting for a 4 x H200 machine 20 minutes later
  (earlier jobs were allocated in minutes). A watcher is on its log.
- 13:57: the same 10-step run was also queued on 2 H200s (`v4-short10-2gpu`) because no 4 x H200 machine
  had come in 23 minutes. The 2-GPU run got a machine at about 14:05; the 4-GPU request was cancelled
  (the automatic stop needed `-y`; done by hand a minute later, before it was allocated).
- [ ] Running: `v4-short10-2gpu` (10 steps, 32 groups with signal per step, 2 H200, lr 1e-4, four updates
  per step, pool `unguided-b`). Expected about 5 hours. Then: probe, 100 validation questions, pass or stop.


### v4 10-step check: results (30 Nov, evening). Full run NOT started; decision is the user's

Run `v4-short10-2gpu` (rule v4, unguided pool `unguided-b`, 2 H200s, lr 1e-4, four updates per step,
resampling filter) finished 17:38, 10 steps, no errors, about 7 GPU-hours in all.

Training batches (logged groups): applied-edit share 24% -> 81% -> 95% (steps 1, 5, 10); mean score
0.11 -> 0.37 -> 0.57; score of edits alone 0.44 -> 0.45 -> 0.60; work kept 0.40 -> 0.52 -> 0.56;
context after an edit flat at about 1,750 tokens; reply tokens per edit 502 -> 600 -> 791; KL 0.011 -> 0.035.

Probe (40 validation contexts x 8 replies): 0.120 -> 0.431 (step 5) -> 0.564 (final); final minus
untrained +0.444 (95% +0.361 to +0.524), higher in 37 of 40. Applied edits 27% -> 85% -> 93%.
Edits with a misstatement: 0 of 86 -> 13 of 273 -> 20 of 299.

100 validation questions, unguided setup (GPT-5.4-nano, DeepSearchQA rubric; no errored episodes):

| Model | Accuracy | Answered | Calls | Edits | At the wall | Reply tokens / episode | PFLOPs |
|---|---|---|---|---|---|---|---|
| Untrained, unguided | 19.0% +- 7.7 | 22 | 34.4 | 6.2 | 60 | 8.8K | 3.68 |
| v4, step 5 | 46.0% +- 9.8 | 62 | 65.2 | 15.4 | 0 | 27.9K | 4.49 |
| v4, step 10 | 45.0% +- 9.8 | 61 | 78.5 | 20.4 | 0 | 46.2K | 5.68 |
| Untrained, guided prompt | 40.0% +- 9.6 | 46 | 72.0 | 16.9 | 0 | 19.8K | 4.83 |

Paired: step 5 vs untrained unguided +27.0 (p < 0.001); step 10 +26.0 (p < 0.001); step 5 vs guided
+6.0 (p = 0.24); step 10 vs guided +5.0 (p = 0.41); step 10 vs step 5 -1.0 (p = 1.0).

Against the written criteria (vs untrained unguided):
- accuracy not lower: PASS (+26 to +27 points)
- answered not lower: PASS (22 -> 61)
- probe edit share and mean score up: PASS
- PFLOPs not higher: NOT MET as written (3.68 -> 4.49 -> 5.68). The untrained model is cheap because 60
  of 100 episodes die at the limit. Per correct answer: 19.4 -> 9.8 -> 12.6 PFLOPs (guided prompt: 12.1).
- reply tokens per edit not rising: NOT MET (502 -> 791 in training; per episode 27.9K -> 46.2K from
  step 5 to step 10 with accuracy flat). Same direction as the v3 drift, much milder.

Read: steps 1-5 bought the whole accuracy gain; steps 6-10 added compute (+27%) and no accuracy.
A 70-step run with the reward as is would likely keep pushing reply length. Open for the user:
(a) how to stop the drift (tighter size lines, or reply tokens charged at more than 1x, or early stop),
(b) which compute comparison the paper uses, (c) then pool refresh and the full run.
