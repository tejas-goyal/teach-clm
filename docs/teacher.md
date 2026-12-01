# The teacher, and how GRPO is meant to use it

Written 2026-11-29 for someone picking this up on a new dataset (MEM1). It covers what the
teacher scores, how to call it, how to add a dataset, how we checked it, and what the GRPO loop
needs. Current state and every number's source are in [`tasks/todo.md`](../tasks/todo.md).

**Status.** The scorer is built and checked on BrowseComp-Plus. The GRPO training loop is **not
built**: there is no group sampler inside a trainer, no rollout generator, and no training run.
One design decision is still open (see "Open decision").

## The idea in one paragraph

CLM's RL rewards a context edit with the final outcome of the whole episode. We reward the edit
itself, right away: at a point where the context is nearly full we sample 8 replies from the
same context, a teacher that knows the gold answer scores each reply, and the rollout stops
there. GRPO then compares the 8 scores inside the group. No reply is ever followed to the end of
the episode, so one training sample costs one model call, not one rollout.

## Status, 30 Nov 2026: read this first

Training now uses **rule v4**. The sections below still describe rule v3 (`rule="v3"` in the code),
which raised the teacher's score but hurt the task. All numbers are in `docs/browsecomp_numbers.md`;
the full log and the open decision are at the end of `tasks/todo.md`.

Rule v4, an applied edit scores `size x retention x faithfulness`
(`teachclm/teacher/score.py::size_value`, `teachclm/teacher/replies.py`):

- **Size.** 0 if the context was at or below half the budget, or the edit freed less than one
  observation. Otherwise `cost = context tokens after the edit + the reply's own tokens`: 1.0 up to
  15% of the budget, 0.0 from 30%, linear between.
- **Retention.** As in v3, but the trail check is replaced by a work record (weight 0.25): the
  teacher lists up to 12 things already tried in the context before the edit, without gold data
  (`Teacher.work_done`), and the share still stated afterwards counts.
- **Faithfulness.** Unchanged.

Training runs in the unguided setup (`table2-adaptive`: adaptive reminder, plain prompt), with the
teacher on DeepSeek V4.1 Flash (Fireworks). A 10-step check took validation accuracy from 19% to 46%
at step 5; compute per question rose and replies kept lengthening to step 10, so the 70-step run has
not been started.

Commands (Modal workspace `teel-lab-ace-ai`; deploy `infra/reward.py` first):

    # train: 32 contexts x 8 replies per step, LoRA rank 32
    uv run modal run --detach infra/skyrl_train.py::main --run <name> --pool unguided-b --steps 10 \
        --groups 32 --gpus 2 --lr 1e-4 --adapter-every 5 \
        --extra "trainer.policy_mini_batch_size=8 trainer.algorithm.dynamic_sampling.type=filter trainer.epochs=4"
    uv run modal run infra/skyrl_train.py::status --run <name>

    # serve the adapters, then probe them on 40 fixed validation contexts
    TEACHCLM_ADAPTERS="<name>/final,<name>/step_0005" uv run modal deploy infra/serve_lora.py
    uv run python scripts/teacher_pilot.py --name table2-adaptive-val --groups 40 --adapter <name>/final

    # 100 validation questions with an adapter, then judge as for every other run
    uv run modal run infra/bcp_run.py::start --setups table2-adaptive --suffix=-<tag> --validation 100 --adapter <name>/final

## What a reply scores

| Reply | Score |
|---|---|
| An applied context edit | `space x retention x faithfulness` |
| Anything else that is not an answer (a search, a read, an edit command that changed nothing) | 0 ("freed nothing") |
| It submits the answer | 1 if right, 0 if wrong (one model call) |
| The grader model declined | no score (`total` is `None`); leave the reply out |

The three parts of an edit's score, each between 0 and 1:

- **Space** (computed, no model call). Room is counted in typical observations that still fit:
  `room = (budget wall - context tokens) / observation tokens`. "Comfortable" is room for 2.
  An edit is "due" once the context is past half the budget: the task brief's target, and the
  earliest the harness's urgent reminder can fire.
  - 1.0: an edit was due, it bought at least one observation of room, and room is 2 or more after it.
  - 0.5: the same, but room is still below 2.
  - 0.0: it bought less than one observation of room, or the context was not yet past half the budget.
- **Retention** (one model call on the context after the edit). A weighted share of what the
  task needs that is still recoverable:
  - the answer, if the context held it: weight 1.0;
  - every other needed fact: weight 0.25;
  - each dataset check (for BrowseComp-Plus the agent's trail, see below): its own weight.
  - A fact counts 1 if still stated, 0.5 if only the id of its document survives (it can be
    read again), 0 if lost or misstated.
- **Faithfulness** (same call, sometimes one more). It is 0 in two cases only: the context after
  states a needed fact with a wrong value, or it presents as settled an answer that the context
  before did not contain. Otherwise 1. Other mistakes in the notes are not penalised.

The parts are multiplied, so a wipe (retention 0) and a no-op (space 0) both score 0.

The needed facts are listed once per context by a model call that sees the gold data and the
context before the edit, and the same list is used for all 8 replies. That keeps the comparison
inside a group fair.

### Worked example

Budget wall 10,000 tokens, one observation is 2,000 tokens, the context is at 9,000 (room 0.5).
It holds the answer and three supporting facts, one search and one opened document.

| Edit | Space | Retention | Faithfulness | Score |
|---|---|---|---|---|
| Notes keep all four facts, the query and the document id; context now 2,500 tokens | 1.0 | 1.0 | 1 | 1.00 |
| Same notes, no record of the search or the opened document | 1.0 | (1.0 + 0.75 + 0) / 2.25 = 0.78 | 1 | 0.78 |
| Notes keep only the document ids | 1.0 | 0.5 | 1 | 0.50 |
| Notes keep the facts but cut only to 6,500 tokens (room 1.75) | 0.5 | 1.0 | 1 | 0.50 |
| Notes give the answer with a wrong year | 1.0 | 0.5 | 0 | 0.00 |
| "[context cleared]" | 1.0 | 0.0 | 1 | 0.00 |
| Removes one sentence (50 tokens) | 0.0 | not asked | not asked | 0.00 |

These are rows of the hand-built check (`scripts/teacher_validate.py cases`), which you can run.

## Code map

| File | What it is |
|---|---|
| `teachclm/teacher/score.py` | The scorer. `Teacher`, `space_value`, `retention_value`, the grader prompts. Dataset-independent. |
| `teachclm/teacher/needs.py` | Literal matcher: is this answer, or this document id, still in a text? Used as a cross-check and to balance the pool. |
| `teachclm/teacher/bcp.py` | The BrowseComp-Plus adapter: gold data as text (`oracle`), observation size, the trail check. **Copy this for a new dataset.** |
| `scripts/teacher_validate.py` | Checks that the teacher grades right (`cases`, `real`, `mutations`, `repeat`). |
| `scripts/teacher_pilot.py` | The group setup without training: real contexts, 8 sampled replies each, edits really run on a copy, every reply scored. |
| `infra/teacher_check.py` | Modal jobs over saved runs: coverage, export of real edits and of group points, where the model edits. |
| `teachclm/tasks/browsecomp.py`, `infra/bcp_run.py` | The task itself and the runner that produced the saved runs. |
| `teachclm/agent/episode.py` | `preview_edit`: run one reply's edit on a copy of the context and return the result. |

## Calling the teacher

```python
from teachclm.teacher import bcp
from teachclm.teacher.score import NOT_AN_EDIT, Teacher

teacher = Teacher(api_key, model="claude-sonnet-5-5", cache_path="runs/teacher/cache.jsonl")

# Once per context (all 8 replies share it). `before` is the editable context as text.
facts = await teacher.needed_facts(bcp.oracle(question, gold_answer, evidence_ids, gold_ids), before)

# Once per reply that is an applied edit.
score = await teacher.score_edit(
    facts, before, after, added_text_spans, task=question,
    tokens_before=..., tokens_after=..., budget=wall, observation=bcp.OBSERVATION_TOKENS,
    checks=[bcp.trail(before, after, earlier_commands)])
score.total, score.space, score.retention, score.faithfulness, score.details

# A reply that submits the answer; any other reply is NOT_AN_EDIT (0, no call).
score = await teacher.score_answer(question, gold_answer, submitted_text)
```

Things to know:

- Token counts must be on the ruler the budget is enforced on (the server's prompt tokens). The
  harness counts on a different ruler; `scripts/teacher_pilot.py` shows the rescaling.
- `budget` is the wall the harness enforces: the context budget minus its reserve (28,672 -
  2,048 = 26,624 in our BrowseComp-Plus setup).
- An edit with space 0 returns 0 without a model call. Skip `needed_facts` for a context where no
  reply buys room.
- Every grader answer is cached on disk by request, so reruns are free. Changing a prompt
  invalidates its cache entries.
- `audit=True` adds a call that lists every misstatement in the notes. It is for reading, not
  for the score.
- The scripts read the Anthropic key from `.env` under the name `personal_anthropic_key`.
  Change that name for your own key.

## Adding a dataset (MEM1)

The scorer does not know about BrowseComp-Plus. A dataset supplies five things; `bcp.py` is the
model for all of them.

1. **The gold data as text** (`oracle`): the task, the gold answer, and whatever else the dataset
   knows that the model does not (supporting documents, intermediate answers). The facts grader
   reads this next to the context. For a task with several questions in one episode, decide what
   "the answer" is at a given point; that is a design choice, not something the code settles.
2. **The task text** passed as `task=`: what the agent was asked.
3. **The typical observation size in tokens** (`OBSERVATION_TOKENS`): measure it on real runs.
   Space is counted in these units, so a wrong value shifts every score near the thresholds.
4. **Checks the dataset can compute without a model** (optional): each is
   `{"name", "weight", "share"}` and joins the retention average. BrowseComp-Plus has one,
   `trail`: of the searches and opened documents the context still listed before the edit, the
   share it still lists after, weight 0.5. It exists because a wipe scored 1.0 whenever the
   context held no needed fact yet.
5. **A literal matcher for the answer** (optional, `needs_for`): used only to measure coverage
   and to balance the pool. Half credit for "only the document id survives" needs ids the agent
   can fetch again; if MEM1's tools have none, there is no pointer credit.

Then validate, in this order. Each step is cheap and each caught a real problem for us.

| Step | Command (BrowseComp-Plus) | What it tells you |
|---|---|---|
| Baseline run | `uv run modal run infra/bcp_run.py::start` | Saved episodes of the current model: where it reaches the limit, how often it edits |
| Coverage | `uv run modal run infra/teacher_check.py::coverage` | How often the context holds something the teacher knows is needed. If rarely, the teacher can only judge space |
| Hand-built cases | `uv run python scripts/teacher_validate.py cases` | Grades on edits whose right grade you know by construction. Write your own for the new dataset |
| Real edits | `uv run modal run infra/teacher_check.py::edits`, then `scripts/teacher_validate.py real` | Score spread on real edits, agreement with the literal matcher, relation to episode success |
| Mutations | `scripts/teacher_validate.py mutations` | A real edit must beat damaged copies of itself: answer removed, wiped, no-op, record removed |
| Group pilot | `uv run modal run infra/teacher_check.py::contexts`, then `scripts/teacher_pilot.py` | In the real setup: what the 8 replies are, and how many groups have different scores |

Results on BrowseComp-Plus with Claude Sonnet 5.5 as the grader:

- Hand-built cases: 17 of 17.
- 120 real edits: mean score 0.63; 22 score 0 (16 on space, 5 on faithfulness, 1 on retention).
- The episode was answered correctly in 40 of 46 cases where the edit kept the answer and in 6
  of 14 where it dropped it.
- Mutations, in the 71 families where the real edit scores above 0: it beats a wipe 71 of 71, a
  no-op 71 of 71, the answer removed 68 of 71, the search record removed 52 of 58.
- The same edit graded twice (earlier prompts): mean absolute difference 0.05.

The real-edit and mutation numbers were measured before one example sentence in the facts
prompt was reworded for this commit; the hand-built cases were rerun after it.

## GRPO setup

### Decided (by the project owner)

- **Groups are single-turn.** 8 replies sampled from the same context; the rollout stops after
  the group. No reply is continued.
- **Where a group forms:** any model call where less than one typical observation still fits.
- **The pool of contexts** comes from ordinary episodes of the current model on the training
  questions, and is refreshed with the current model as training goes. Half the contexts in the
  pool hold something the teacher knows is needed.
- **Reward:** the table at the top. No final-outcome reward in training.
- **Split:** 630 training and 200 held-out BrowseComp-Plus questions
  (`teachclm/tasks/bcp_split.json`). Contexts are only ever taken from training questions.
- **Backups, only if this fails:** imitate the best of 8, teacher-written edits, forced-edit
  groups.

### What one training step needs

1. Take contexts from the pool (messages as sent, with the server's token count).
2. Sample 8 replies each, the way the harness sends the request: tool schema included, thinking
   on, temperature 0.7, top-p 0.95, up to 4,096 tokens (`sample` in `scripts/teacher_pilot.py`).
3. Turn each reply into what it does. An edit command is really executed on a copy of the
   context in a sandbox (`preview_edit`); the harness's own gate decides whether it applies.
4. Score every reply with the teacher. Leave out replies with no verdict.
5. Give the trainer, per reply: the prompt, the reply's tokens, and the score. Advantages are
   computed inside the group.
6. Every so often, run the current model on training questions to refresh the pool, and on the
   200 held-out questions to see accuracy.

Steps 1 to 4 exist as `scripts/teacher_pilot.py` (for 40 contexts, not as a trainer component).
Steps 5 and 6 do not exist.

### The trainer

We plan to use SkyRL (step-wise GRPO with LoRA; `infra/skyrl_smoke.py` trains Qwen3.5-0.8B end
to end). `infra/skyrl_engine_check.py` compared SkyRL's inference engine with our served model:

- prompt token ids identical on 20 of 20 contexts, reply structure identical on 20 of 20;
- same success rate on a ContextBench task at 100 episodes a side (0.907 against 0.912).

What a rollout generator for SkyRL must do that its stock generator does not: send the tool
schema, turn thinking on, carry earlier `reasoning_content` in the messages, and parse the tool
call from the reply itself. Hyperparameters, GPU layout and the group sampler inside the trainer
are not designed yet.

### Open decision: most groups carry no signal

A group teaches something only if its replies get different scores. Measured on Qwen3.5-9B
before any training, 40 groups each time:

| Pilot | Groups with different scores |
|---|---|
| First reminders (20 near-limit, 20 at 75%) | 8 of 40 |
| Under one observation of room, one random point per episode | 5 of 40 |

The reason is that the 9B rarely edits unless the harness tells it to: of 320 replies in the
second pilot, 269 were searches and 12 were applied edits. Across the full run, replies sent with
under one observation of room are edit commands 15% of the time, and 59% of them are rolled back
by the harness for overflowing. After the near-limit reminder the edit rate is 39%; after the 75%
reminder 7%. Only 2 of 40 groups had two different scores above 0, so early signal is mostly
"edit or not", not "good edit or bad edit".

Options on the table, not yet chosen: sample many groups and drop the equal ones; weight the pool
toward near-limit states; forced-edit groups. Expect the same question on any dataset where the
base model seldom edits; run the pilot before building the loop.

### What to watch in training

- Teacher score rising while held-out accuracy does not: the model is pleasing the teacher. Stop.
- Edit rate where there is plenty of room: edits are rewarded under pressure and never penalised
  elsewhere.
- Answer rate and malformed replies on held-out runs: every update is on one kind of decision.

### Cost

The teacher is only called for groups that contain an edit that buys room. The second pilot
(40 groups, 12 edits, audit on) made 29 grader calls. One listing of needed facts reads the whole
context (about 25,000 tokens here); one retention call reads the context after the edit. A full
training run has not been priced.

## Setup

```bash
uv sync
# .env: TEACHCLM_API_KEY (the model server), BCP_TOOL_KEY (the search service),
#       personal_anthropic_key (the grader), openai_api_key (only for the GPT judge)
uv run modal deploy infra/serve_vllm.py        # Qwen3.5-9B, scales to zero
uv run modal deploy infra/bcp_retriever.py     # BrowseComp-Plus search service
uv run modal deploy infra/bcp_run.py           # the episode runner
```

Each file in `infra/` lists its commands at the top. The benchmark's decrypted questions are
fetched to `third_party/` by `infra/bcp_retriever.py::fetch_questions` and must stay out of git.

## Known limits

- The teacher only knows what the gold data covers. On BrowseComp-Plus about half the contexts
  at a group point hold something it recognises as needed; elsewhere the score is space, the
  trail and faithfulness.
- The trail check sees strings. It cannot tell whether the notes kept what a search found, and a
  fair summary ("six variants of X, nothing") reads as lost.
- Retention grades vary a little between runs of the grader.
- "Comfortable" (2 observations), the weights (1.0 / 0.25 / 0.5) and half credit for a document
  id are choices, not measurements. The stored score parts let you change them without new calls.
- Our BrowseComp-Plus baseline is below the paper's (14.5% against 28.8% in the same setup). The
  cause is not settled; the task brief and the retriever are ours.
