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
- [ ] Backtest level 5 (after the push): live runs with the served model, ours vs Harbor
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

## Later
- [ ] Still needed from user: Modal budget, course deadline, include hybrid arm (H) or not
- [ ] M3 loop+parity → M4 task+gates → M5 baselines → M6 prompt evolution → M7 edits/oracle audit/teacher → M8 RL plumbing → M9 RL arms → M10 behaviors
