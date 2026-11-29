# teachclm

Course research project (CMU 11-768) building on [Context Language Models](https://arxiv.org/abs/2609.37725) (CLMs): models that manage their own context by editing it as a file.

## Goal

CLM's RL rewards every context edit with the final outcome of the episode, so each training sample costs a full rollout. We train edits on a **teacher's per-edit reward** instead: a teacher that knows the gold answer and the steps to reach it scores an edit as soon as it is made, and the rollout stops there. The target is the same accuracy as CLM's recipe for less compute.

Details: [`docs/proposal_v2.md`](docs/proposal_v2.md) (what and why), [`docs/implementation_plan.md`](docs/implementation_plan.md) (how, milestones M0–M10), [`docs/teacher.md`](docs/teacher.md) (how the teacher scores a reply, how to add a dataset, what the GRPO loop needs).

## Layout

```
docs/       proposal, implementation plan, literature survey, mentor notes
infra/      Modal apps
  serve_vllm.py    Qwen3.5-9B behind an OpenAI-compatible vLLM server
  retriever.py     Wikipedia-2018 e5 + FAISS retriever (the MEM1 / Search-R1 setup)
  bcp_retriever.py BrowseComp-Plus search service: Qwen3-Embedding-8B over the benchmark's prebuilt index
  serve_judge.py   Qwen3.6-27B, the judge for the paper's zero-shot BrowseComp-Plus numbers
  bcp_run.py       BrowseComp-Plus episodes run inside Modal, with judging and a report
  teacher_check.py jobs over saved runs for the teacher: coverage, real edits, group points
  skyrl_engine_check.py  SkyRL's inference engine against our served model (prompts, replies, task success)
  skyrl_smoke.py   SkyRL step-wise GRPO + LoRA smoke test
scripts/
  repro_contextbench.sh        the paper's CLM agent on ContextBench via Harbor and Docker
  record_harbor_battery.py     records how Harbor's Docker container answers a set of probe commands
  teacher_validate.py          does the teacher grade right: hand-built cases, real edits, mutations
  teacher_pilot.py             the group setup without training: 8 sampled replies per real context, all scored
teachclm/   the package (the MEM1 task and the RL loop are still to come)
  agent/sandbox.py     the container an episode's commands run in (a Modal Sandbox, no Docker)
  agent/episode.py     the paper's agent loop outside Harbor: run_episode, preview_edit
  agent/replay.py      a recorded run as scripted model replies and command outputs
  tasks/contextbench.py   ContextBench tasks through our runner
  tasks/browsecomp.py     BrowseComp-Plus through our runner: the paper's two 9B setups, judge, report
  tasks/bcp_tool.py       the `bcp_search` / `bcp_get_document` commands installed in the sandbox
  tasks/bcp_split.json    the 200 held-out BrowseComp-Plus questions; the other 630 are for training
  teacher/score.py     the teacher's score for a reply: space x retention x faithfulness
  teacher/needs.py     literal check that an answer or a document id is still in a text
  teacher/bcp.py       what a BrowseComp-Plus question needs; the model for a new dataset's adapter
  metrics/edits.py     one record per context edit, extracted from a saved run
  metrics/view.py      those edits as one HTML page: reasoning, command, harness reply, before/after diff
  metrics/compare.py   two sets of runs of the same tasks, side by side
tests/      pytest; tests that need runs/m2 or Modal are skipped when those are absent
tasks/      todo.md (current state), lessons.md
```

Not committed: `.env` (API keys), `third_party/ContextBench` (checkout at `fb533c1`), `third_party/BrowseComp-Plus` (checkout at `0469490`, plus the decrypted questions), `runs/` (outputs).

## Setup

```bash
git clone https://github.com/RulinShao/ContextBench.git third_party/ContextBench
git -C third_party/ContextBench checkout fb533c1
uv sync                                    # Python 3.12; CLM is pinned at commit 4831982
echo "TEACHCLM_API_KEY=<key>" > .env       # must match the Modal secret teachclm-api-key
uv run modal deploy infra/serve_vllm.py    # both apps scale to zero when idle
uv run modal deploy infra/retriever.py
```

Each file in `infra/` documents its own commands at the top. The ContextBench script needs a running Docker daemon (Colima works).

## Running the agent loop

We run the paper's loop itself (upstream `ClmAgent`, pinned) and replace only what surrounds it:
the container (a Modal Sandbox in place of Docker), the trial runner, and optionally the model call.

```python
import asyncio
from teachclm.agent.sandbox import ModalSandbox
from teachclm.tasks.contextbench import load_task, run_task

async def main():
    task = load_task("third_party/ContextBench/tasks/kv-store-R1000-seed42")
    async with await ModalSandbox.create(task.image, task.workdir, task.env) as sandbox:
        reward = await run_task(task, "runs/m3/kv-store-R1000-seed42", sandbox,
                                model="openai/qwen35-9b", api_base="https://<vllm endpoint>/v1")
    print(reward)

asyncio.run(main())   # needs OPENAI_API_KEY set to the key in .env, and `modal setup` done once
```

Or from the command line, against the server deployed by `infra/serve_vllm.py` (the key is read from `.env`):

```bash
uv run python -m teachclm.tasks.contextbench runs/m3/ours \
    third_party/ContextBench/tasks/kv-store-R1000-seed42 --repeats 3
```

The output folder has the layout of a Harbor trial, so the edit tools read it as is:
`uv run python -m teachclm.metrics.view runs/m3 --open`.

For a task that is not ContextBench, build the agent yourself: `teachclm.agent.episode.Agent` takes
upstream `ClmAgent`'s settings, and `run_episode(agent, instruction, sandbox)` runs it. Set
`agent.lm` to an async function `(model, messages) -> response` to answer the model calls yourself.
`preview_edit(agent, messages, reply, sandbox)` returns what an edit would do to the context
without applying it.

How we know this behaves like the Harbor runs (`uv run pytest`, plus `TEACHCLM_MODAL=1 uv run pytest`
for the tests that start sandboxes):

- Replaying the nine recorded M2 runs through our runner rebuilds every context the loop sent.
- The same replay with every command really executed in a Modal sandbox does too.
- The sandbox answers a battery of probe commands as Harbor's Docker container did
  (`tests/fixtures/harbor_battery.json`; the known differences are listed in `agent/sandbox.py`).
- Not yet done: live runs with the served model compared against Harbor runs.

## Built so far (M0–M2)

- **Setup:** pinned dependencies; the Wikipedia index and corpus (21M passages) on a Modal volume.
- **Serving:** Qwen3.5-9B on Modal with working tool calls; the retriever returns correct passages at roughly 0.8–1 s per query.
- **RL trainer check:** SkyRL step-wise GRPO with LoRA trains Qwen3.5-0.8B end to end. Prompts that rewrite earlier context are not tested yet.
- **Paper's agent, unmodified:** runs through Harbor against our served 9B. On a ContextBench slice (two seeds each): key-value store 1.00 / 1.00, needle retention 1.00 / 1.00, sudoku 1.00 / 1.00, log triage 0.67 / 0.00.

Open point: the paper reports no Qwen3.5-9B number on ContextBench (its 9B numbers are on BrowseComp-Plus), so the slice above is a pipeline check, not yet a matched reproduction.

## Roadmap

| Milestone | What |
|---|---|
| M2 (decision) | Reproduction target: a BrowseComp-Plus subset, or keep ContextBench as a pipeline check |
| M3 | Our own agent loop, checked against the paper's agent on the same tasks |
| M4 | MEM1 multi-question QA task and grader; check that the context cap forces edits |
| M5 | Baselines: full context, truncate, summarize, MEM1-style, CLM zero-shot, hand-written skills |
| M6 | Prompt evolution (ICL) |
| M7 | Label edits, audit the oracle, check the teacher against it |
| M8 | RL plumbing on a 2B model; measure 9B step time and cost |
| M9 | RL runs: CLM recipe (baseline) vs teacher-only reward |
| M10 | Which edit behaviors emerge during RL |
