"""BrowseComp-Plus through our runner, for matching the paper's Qwen3.5-9B numbers.

One question is one episode: the paper's agent (upstream ClmAgent with its released BrowseComp-Plus
settings) in a Modal sandbox that has two commands, `bcp_search` and `bcp_get_document`, backed by
infra/bcp_retriever.py. The answer file is read out afterwards and judged outside the sandbox.

    uv run python -m teachclm.tasks.browsecomp run    runs/bcp/table2 --setup table2
    uv run python -m teachclm.tasks.browsecomp judge  runs/bcp/table2 --api-base <judge>/v1 --model <name>
    uv run python -m teachclm.tasks.browsecomp report runs/bcp/table2

`run` skips questions that already finished, so it can be stopped and started again. For the full
830 questions use infra/bcp_run.py, which runs the same loop inside Modal: a laptop's connection
does not carry a hundred parallel episodes.

Two setups, from the paper's Appendix E:
  figure17  100 turns, 23,560-token budget              paper: CLM 39.9% (judge: Qwen 27B, BrowseComp-Plus template)
  table2     80 turns, 28,672-token budget (before RL)  paper: CLM 28.8% at 1.52 PFLOPs per question
                                                        (judge: GPT-5.4-nano, DeepSearchQA rubric)

Ours, because neither the paper nor the repo gives them: the task brief below, the commands' output
format, and the retriever (Qwen3-Embedding-8B). The questions (decrypted) and their answers stay on
this machine: third_party/BrowseComp-Plus/data/questions.jsonl, never in the sandbox.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import time
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

from teachclm.agent.episode import LM, Agent, run_episode
from teachclm.agent.sandbox import ModalSandbox

QUESTIONS = Path("third_party/BrowseComp-Plus/data/questions.jsonl")
IMAGE = "python:3.12-slim"
WORKDIR = "/app"
ANSWER_FILE = f"{WORKDIR}/answer.txt"
TOOL = Path(__file__).with_name("bcp_tool.py")

#: What differs between the paper's two BrowseComp-Plus setups for CLM.
SETUPS: dict[str, dict[str, Any]] = {
    "figure17": {"max_steps": 100, "context_budget_tokens": 23560},
    "table2": {"max_steps": 80, "context_budget_tokens": 28672},
    # Two changes to table2 that may explain our gap to the paper's number, alone and together.
    # "adaptive" is upstream's code default for the urgent reminder: it fires while less than two
    # recent tool outputs still fit. The released bcp.yaml pins the last 10% of the budget instead,
    # which is narrower than one search result, so the context jumps past it.
    "table2-adaptive": {"max_steps": 80, "context_budget_tokens": 28672, "persistent_nudge_ratio": "adaptive"},
    "table2-guided": {"max_steps": 80, "context_budget_tokens": 28672},
    "table2-adaptive-guided": {"max_steps": 80, "context_budget_tokens": 28672, "persistent_nudge_ratio": "adaptive"},
}
#: Setups whose brief carries GUIDANCE.
GUIDED = {"table2-guided", "table2-adaptive-guided"}

BRIEF = """\
You are a deep research agent. Answer the question below by searching a fixed collection of documents.

Your only tool is `bash`. Two programs for searching are installed on the machine. They are not tools you \
can call directly: every use of them is a `bash` tool call whose command starts with the program's name, and \
you can pipe or redirect their output like any other shell command.

  bcp_search "<query>"         search the collection; prints the top 10 documents, each with its docid, \
a score and a snippet (the first 512 tokens of the document)
  bcp_get_document <docid>     print one document in full by its docid (cut off at 8192 tokens)

For example, a first step could be a call to the `bash` tool with this command:
  bcp_search "author who died in a road accident"

These two commands are your only source of information. Reason and search step by step; use them as many \
times as you need.

Question: {question}

When you have your final answer, write it to {answer_file} in exactly the format below, and then submit. \
An unanswered question counts as wrong, so if you are running out of turns, write your best answer first.

Explanation: {{your explanation for your final answer, citing the docids of your evidence documents in \
square brackets at the end of sentences, for example [20]}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
"""

# Context-management advice for the brief, adapted from a prompt a lab mate found to work on the
# MEM1 task (docs/prompt.md): compact at half the budget, by overwriting the file with one note.
GUIDANCE = """\
Manage your context: compact early, not at the limit. Each result ends with `[context: ~X/{limit} tokens]`, \
and one search adds about 5,000 tokens. When X passes about half the budget (~{half} tokens), compact on your \
next turn, before you search again. Waiting until the context is nearly full leaves no room to write a good \
note, and the session can end.

- To compact, overwrite the whole context file with a short note in one command, for example

      cat > /tmp/.live_ctx/LIVE_CTX_MAIN.txt <<'EOF'
      [[CTX_TURN 1 role=user]]
      NOTE. Candidate answer: <answer, or "none yet">. Facts so far: <fact [docid]; fact [docid]>. \
Ruled out: <candidate, why>. Queries tried: <"query"; "query">. Next: search "<query>".
      EOF

  The note replaces every turn below the task (the task and the question stay). Keep every fact still \
needed, with the docid it came from; never invent facts or answers.
- Check in the result that the edit applied and the context shrank, then continue with the task. Do not \
compact again until the context passes half the budget again.
"""

# The benchmark's judge prompt for its Qwen judge (texttron/BrowseComp-Plus,
# scripts_evaluation/evaluate_run.py, MIT license), unchanged.
GRADER_TEMPLATE = """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response].

[correct_answer]: Repeat the [correct_answer] given above.

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], in the context of this [question]. You should judge whether the extracted_final_answer is semantically equivalent to [correct_answer], allowing the extracted_final_answer to be string variations of [correct_answer]. You should also allow the extracted_final_answer to be more precise or verbose than [correct_answer], as long as its additional details are correct. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers are semantically equivalent.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\\%| and 100|\\%| from [response]. Put 100 if there is no confidence score available.
""".strip()


# The DeepSearchQA grader prompt (Google DeepMind, "DeepSearchQA: Bridging the Comprehensiveness Gap
# for Deep Research Agents", Appendix A), which the paper's RL table uses with GPT-5.4-nano. Text
# taken from the report's PDF, so line breaks and quote characters are normalized. Every
# BrowseComp-Plus question is graded as a 'Single Answer' prompt.
DSQA_TEMPLATE = """Your task is to evaluate whether a given "AI Response" for a specific "User Prompt" arrived at the correct answer.

**Answer Correctness Task**

* **Purpose:** Assess whether the AI response provides the correct answer(s) based on the provided "Correct Answer" and "Prompt Type".
* **Process:**
    * Identify the "Prompt Type": "<prompt_type>".
    * Refer to the "Correct Answer": "<answer>".
    * Based on the "Prompt Type", determine if the "AI Response" contains the expected answer(s).
        * **'Single Answer'**: Check if the response provides the answer that addresses the user's question. It does not have to match the exact wording of the provided answer.
        * **'Set Answer'**: Check if the response includes *each* item from the provided ground truth answers. The order might not matter unless specified otherwise. The response might include more answers than the list. Determine the correctness *only* based on the list first and then check if the response includes answers not in the list.
    * **Explanation:** Provide a brief explanation justifying your assessment of answer correctness, referencing specific parts of the AI response and the correct answer.
    * **Correctness Details:** Provide a dictionary, one key for each expected answer part, and value is a boolean indicating whether each expected answer part was found.
        * For 'Set Answer', this will be a list of attributes, one for each item/part in the "Correct Answer". Each key will be a string indicating the expected answer part, and the value will be a boolean indicating whether that part was found in the response.
    * **Excessive Answers:** Provide a list of strings, each indicating an excessive answer part. If the response provides answers that are **not** in the "Correct Answer" list, add these answers as excessive answers. Return an empty list when there's no excessive answers in the response.


**Output Format:**

Your evaluation *must* be structured as a nested JSON dictionary with the following top-level keys: `"Answer Correctness"`. Please return NULL if any of "Prompt", "AI Response" or "Correct Answer" is empty.
The value for `"Answer Correctness"` should be a dictionary containing `"Explanation"` (a string), `"Correctness Details"` (a dictionary where each key is the expected correct answer, and the value is a boolean indicating whether the response contains the correct answer), and `"Excessive Answers"` (a list of strings indicating the excessive answers).

Make sure you return a valid JSON string. Pay special attention to quotes, commas and special characters in the JSON string. Make sure to escape all special characters and quotes in the JSON string.

**Example (Partial):**

"```json
{{
  "Answer Correctness": {{
    "Explanation": "The response correctly identified Belgium and France but also includes an excessive answer, Italy.",
    "Correctness Details": {{
      "Belgium": true,
      "France": true,
    }},
    "Excessive Answers": [ "Italy" ]
  }}
}}
```"

**Now, proceed with the evaluation using the provided User Prompt, AI Response, and Correct Answer.**

User Prompt (Wrapped in <prompt> and </prompt>):
<prompt>
{prompt}
</prompt>
--------------------
** Correct Answer (Wrapped in <answer> and </answer>):
Prompt Type: {prompt_type}
<answer>
{answer}
</answer>
--------------------
AI assistant response (Wrapped in <response> and </response>):
<response>
{response}
</response>

--------------------
Rating:"""


@dataclass(frozen=True)
class Question:
    query_id: str
    query: str
    answer: str          # the gold answer; only the judge sees it


def held_out() -> set[str]:
    """Ids of the 200 questions kept for evaluation; the other 630 are for training."""
    return set(json.loads(Path(__file__).with_name("bcp_split.json").read_text())["eval"])


def validation() -> set[str]:
    """Ids of the 100 training questions set aside to choose the checkpoint; never trained on."""
    return set(json.loads(Path(__file__).with_name("bcp_split.json").read_text())["validation"])


def load_questions(path: Path | str = QUESTIONS) -> list[Question]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [Question(str(r["query_id"]), r["query"], r["answer"]) for r in rows]


def brief(question: Question, setup: str = "table2") -> str:
    text = BRIEF.format(question=question.query, answer_file=ANSWER_FILE)
    if setup in GUIDED:
        chosen = settings(setup)
        limit = chosen["context_budget_tokens"] - chosen["context_budget_reserve_tokens"]
        text += "\n" + GUIDANCE.format(limit=limit, half=int(round(limit / 2, -3)))
    return text


def settings(setup: str) -> dict[str, Any]:
    """Upstream's released BrowseComp-Plus settings (clm_harness/configs/bcp.yaml), with the turn
    limit and budget of `setup` and the 9B's constants for the compute figure."""
    released = yaml.safe_load((files("clm_harness") / "configs" / "bcp.yaml").read_text())
    return {
        **released["agent_kwargs"],
        "allow_edit_growth": released["env"]["CLM_EDIT_GATE"],     # "shrink"
        "flops_model_key": "9b",
        **SETUPS[setup],
    }


# Errors that say the model server or the network failed, as opposed to the episode ending badly
# (a command that timed out, a context the server refused).
_INFRASTRUCTURE = re.compile(r"Connection|InternalServerError|ServiceUnavailable|BadGateway|RateLimit|APIError|Timeout(?!.*Command timed out)")


async def install_tools(sandbox: Any) -> None:
    await sandbox.exec(f"mkdir -p {WORKDIR}", timeout_sec=60)
    await sandbox.upload_file(TOOL, "/usr/local/bin/bcp_search")
    done = await sandbox.exec("chmod 755 /usr/local/bin/bcp_search && "
                              "cp -p /usr/local/bin/bcp_search /usr/local/bin/bcp_get_document", timeout_sec=60)
    if done.return_code:
        raise RuntimeError(f"could not install the search commands: {done.stdout}")


async def run_question(question: Question, out_dir: Path | str, sandbox: Any, *, model: str, setup: str,
                       api_base: str | None = None, lm: LM | None = None, prepare: Any = None,
                       **overrides: Any) -> dict[str, Any]:
    """One episode on `question` in `sandbox`. Writes `<out_dir>/agent/` (the harness's logs),
    `answer.txt` when the agent left an answer, and `episode.json`; returns that record.
    `prepare(agent)` is called once the agent is built (see teachclm/agent/editor.py)."""
    out_dir = Path(out_dir)
    (out_dir / "agent").mkdir(parents=True, exist_ok=True)
    agent = Agent(logs_dir=out_dir / "agent", model_name=model, api_base=api_base, **{**settings(setup), **overrides})
    agent.lm = lm
    if prepare:
        prepare(agent)
    await install_tools(sandbox)
    started, error = time.time(), None
    try:
        await run_episode(agent, brief(question, setup), sandbox)
    except Exception as exc:  # noqa: BLE001 - recorded; what the agent wrote before it still counts
        error = f"{type(exc).__name__}: {exc}"[:500]
        if _INFRASTRUCTURE.search(error):
            raise              # the model server or network failed: not an outcome, run it again
    answer = await sandbox.exec(f"cat {ANSWER_FILE}", timeout_sec=60)
    answered = answer.return_code == 0 and bool((answer.stdout or "").strip())
    if answered:
        (out_dir / "answer.txt").write_text(answer.stdout, encoding="utf-8")
    record = {"query_id": question.query_id, "setup": setup, "answered": answered, "error": error,
              "seconds": round(time.time() - started, 1)}
    (out_dir / "episode.json").write_text(json.dumps(record))
    return record


# ---------------------------------------------------------------------- judge

def judge_prompt(question: Question, response: str, rubric: str = "bcp") -> str:
    if rubric == "dsqa":
        return DSQA_TEMPLATE.format(prompt=question.query, prompt_type="Single Answer",
                                    answer=question.answer, response=response)
    return GRADER_TEMPLATE.format(question=question.query, response=response, correct_answer=question.answer)


def parse_verdict(text: str) -> bool | None:
    """The BrowseComp-Plus judge's `correct: yes|no` line; None when it gave neither."""
    found = re.findall(r"^\W*correct\W*?:\W*(yes|no)\b", text or "", flags=re.IGNORECASE | re.MULTILINE)
    return found[-1].lower() == "yes" if found else None


def parse_dsqa(text: str) -> dict[str, bool | None]:
    """The DeepSearchQA grader's JSON. `correct`: every expected answer part was found. `strict`:
    that, and no excessive answers (the benchmark's "fully correct"). None when unreadable."""
    match = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    try:
        body = json.loads(re.sub(r",(\s*[}\]])", r"\1", match.group(0)))["Answer Correctness"]
        details = body["Correctness Details"]
        found = bool(details) and all(value is True for value in details.values())
        return {"correct": found, "strict": found and not body.get("Excessive Answers")}
    except (AttributeError, KeyError, TypeError, ValueError):
        return {"correct": None, "strict": None}


async def judge_run(out: Path, questions: list[Question], *, api_base: str | None, model: str, key: str,
                    name: str, parallel: int = 16, rubric: str = "bcp", thinking: bool = False) -> None:
    """Judge every answered episode under `out` at temperature 0. `rubric` is "bcp" (the benchmark's
    template, for a Qwen judge on our own server) or "dsqa" (the DeepSearchQA grader, for an OpenAI
    model; `api_base` None). Writes `<episode>/verdict.<name>.json`; judged episodes are skipped."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=api_base, api_key=key, timeout=600, max_retries=5)
    limit = asyncio.Semaphore(parallel)
    # Our vLLM server takes the thinking switch; OpenAI's API rejects unknown fields.
    extra = {"max_tokens": 2048, "extra_body": {"chat_template_kwargs": {"enable_thinking": thinking}}} \
        if api_base else {"max_completion_tokens": 2048}

    async def one(question: Question) -> None:
        folder = out / question.query_id
        target = folder / f"verdict.{name}.json"
        if target.exists() or not (folder / "answer.txt").exists():
            return
        response = (folder / "answer.txt").read_text(encoding="utf-8")
        async with limit:
            reply = await client.chat.completions.create(
                model=model, temperature=0, messages=[{"role": "user", "content": judge_prompt(question, response, rubric)}],
                **extra)
        text = reply.choices[0].message.content or ""
        verdict = parse_dsqa(text) if rubric == "dsqa" else {"correct": parse_verdict(text)}
        target.write_text(json.dumps({**verdict, "judge": model, "rubric": rubric, "text": text}))

    await asyncio.gather(*(one(q) for q in questions))


# --------------------------------------------------------------------- report

_NETWORK = re.compile(r"\b(curl|wget|urllib|requests|httpx|socket|pip install)\b|https?://")


def report(out: Path, questions: list[Question], judge: str | None = None, flops: bool = True) -> dict[str, Any]:
    """Accuracy over all of `questions` that have finished (an unanswered one is wrong), with a 95%
    interval, and the paper's compute figure when `flops` is set."""
    finished = [q for q in questions if (out / q.query_id / "episode.json").exists()]
    episodes = {q.query_id: json.loads((out / q.query_id / "episode.json").read_text()) for q in finished}
    summary: dict[str, Any] = {
        "questions": len(questions), "finished": len(finished),
        "answered": sum(e["answered"] for e in episodes.values()),
        "ended_with_error": sum(bool(e["error"]) for e in episodes.values()),
    }
    names = sorted({p.name.split(".")[1] for q in finished for p in (out / q.query_id).glob("verdict.*.json")})
    for name in ([judge] if judge else names):
        records = [json.loads(p.read_text()) for q in finished
                   if (p := out / q.query_id / f"verdict.{name}.json").exists()]
        verdicts = [r["correct"] for r in records]
        if finished:
            accuracy = sum(v is True for v in verdicts) / len(finished)
            summary[f"judge:{name}"] = {
                "judged": len(verdicts), "unparsed": sum(v is None for v in verdicts),
                "accuracy": round(100 * accuracy, 2),
                "ci95": round(100 * 1.96 * math.sqrt(accuracy * (1 - accuracy) / len(finished)), 2)}
            if any("strict" in r for r in records):      # DeepSearchQA: also no excessive answers
                summary[f"judge:{name}"]["accuracy_strict"] = round(
                    100 * sum(r.get("strict") is True for r in records) / len(finished), 2)

    usage = [json.loads(p.read_text()) for q in finished if (p := out / q.query_id / "agent" / "usage.json").exists()]
    if usage:
        mean = lambda key: round(sum(u.get(key) or 0 for u in usage) / len(usage), 1)  # noqa: E731
        summary["mean_lm_calls"], summary["mean_edits"] = mean("n_lm_calls"), mean("n_ctx_syncs_real")
        summary["hit_budget_wall"] = sum(bool(u.get("budget_finalized")) for u in usage)

    off_tool = 0
    for q in finished:
        timing = out / q.query_id / "agent" / "timing.json"
        if timing.exists():
            off_tool += sum(bool(_NETWORK.search(step.get("cmd") or "")) for step in json.loads(timing.read_text()))
    summary["commands_that_look_like_network_use"] = off_tool

    if flops:
        from clm_harness.agent_trajectory_format.models import Trajectory
        from clm_harness.flops_metrics import compute_trajectory_flops

        values = []
        for q in finished:
            path = out / q.query_id / "agent" / "trajectory.ctx.json"
            if path.exists():
                trajectory = Trajectory.model_validate(json.loads(path.read_text()))
                result = compute_trajectory_flops(trajectory, model_key="9b", tokenizer="Qwen/Qwen3.5-9B")
                values.append(result["cache_aware_flops"] / 1e15)
                summary["flops_token_source"] = result["prefill_source"]
        if values:
            summary["pflops_per_question"] = round(sum(values) / len(values), 3)
    return summary


# ------------------------------------------------------------------------ CLI

def _env(name: str) -> str:
    from dotenv import dotenv_values
    value = os.environ.get(name) or dotenv_values(".env").get(name)
    if not value:
        raise SystemExit(f"{name} is not set (expected in .env)")
    return value


def _web_url(app: str, cls: str | None, function: str) -> str:
    import modal
    if cls:
        return getattr(modal.Cls.from_name(app, cls)(), function).get_web_url()
    return modal.Function.from_name(app, function).get_web_url()


async def _warm(url: str, key: str) -> None:
    """Wait until the search service answers (its first start loads a 15 GB model)."""
    import httpx
    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
        for _ in range(30):
            try:
                reply = await client.post(f"{url}/search", json={"query": "warm up", "k": 1},
                                          headers={"Authorization": f"Bearer {key}"})
                if reply.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(10)
    raise SystemExit("the search service did not come up")


async def run_many(questions: list[Question], out: Path, *, setup: str, model: str, api_base: str,
                   tool_env: dict[str, str], parallel: int = 32, rounds: int = 3, after_each: Any = None,
                   prepare: Any = None) -> dict[str, int]:
    """Run every question that has no `episode.json` under `out`, `parallel` at a time. A question
    whose episode crashes (sandbox or model server trouble) is started again from scratch, up to
    `rounds` times. `after_each` is called after every finished episode."""
    import shutil

    await _warm(tool_env["BCP_URL"], tool_env["BCP_TOOL_KEY"])
    limit = asyncio.Semaphore(parallel)
    counts = {"done": 0, "crashed": 0}

    async def one(question: Question) -> None:
        folder = out / question.query_id
        async with limit:
            shutil.rmtree(folder, ignore_errors=True)          # leftovers of a crashed attempt
            try:
                async with await ModalSandbox.create(IMAGE, WORKDIR, tool_env) as sandbox:
                    record = await run_question(question, folder, sandbox, model=model, setup=setup, api_base=api_base,
                                                prepare=prepare)
            except Exception as exc:  # noqa: BLE001 - leaves no episode.json, so it is run again
                counts["crashed"] += 1
                print(f"CRASHED {setup} {question.query_id}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                return
        counts["done"] += 1
        print(f"done {setup} {question.query_id}: answered={record['answered']} error={record['error']}", flush=True)
        if after_each:
            after_each()

    for _ in range(rounds):
        todo = [q for q in questions if not (out / q.query_id / "episode.json").exists()]
        if not todo:
            break
        print(f"setup {setup}: {len(todo)} of {len(questions)} questions to run, {parallel} at once", flush=True)
        await asyncio.gather(*(one(q) for q in todo))
    counts["left"] = sum(not (out / q.query_id / "episode.json").exists() for q in questions)
    return counts


async def _run(args: argparse.Namespace) -> int:
    questions = load_questions(args.questions)
    if args.heldout:
        questions = [q for q in questions if q.query_id in held_out()]
    if args.ids:
        questions = [q for q in questions if q.query_id in set(args.ids)]
    questions = questions[: args.limit] if args.limit else questions
    prepare, spent = None, None
    if args.editor:
        from teachclm.agent.editor import use_editor
        spent = {"turns": 0, "input": 0, "output": 0}
        key = _env("personal_anthropic_key")
        prepare = lambda agent: use_editor(agent, args.editor, key, spent)  # noqa: E731
    counts = await run_many(questions, args.out, setup=args.setup, model=args.model, api_base=args.api_base,
                            tool_env={"BCP_URL": args.search_url, "BCP_TOOL_KEY": _env("BCP_TOOL_KEY")},
                            parallel=args.parallel, prepare=prepare)
    print(f"finished: {counts}" + (f"; editor usage: {spent}" if spent else ""), flush=True)
    return 0 if not counts["left"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BrowseComp-Plus with the paper's agent in Modal sandboxes.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the questions that have not finished yet")
    run.add_argument("out", type=Path)
    run.add_argument("--setup", choices=sorted(SETUPS), required=True)
    run.add_argument("--limit", type=int, help="only the first N questions")
    run.add_argument("--ids", nargs="+", help="only these question ids")
    run.add_argument("--heldout", action="store_true", help="only the 200 held-out questions")
    run.add_argument("--editor", help="a Claude model that writes the turns after the urgent reminder (headroom check)")
    run.add_argument("--parallel", type=int, default=32)
    run.add_argument("--model", default="openai/qwen35-9b")
    run.add_argument("--api-base", help="default: the teachclm-vllm app")
    run.add_argument("--search-url", help="default: the teachclm-bcp-retriever app")

    judge = commands.add_parser("judge", help="judge the answered episodes")
    judge.add_argument("out", type=Path)
    judge.add_argument("--api-base", help="our judge server; leave out for an OpenAI model")
    judge.add_argument("--rubric", choices=["bcp", "dsqa"], default="bcp")
    judge.add_argument("--model", required=True)
    judge.add_argument("--name", default="qwen27b", help="label for this judge's verdict files")
    judge.add_argument("--key-env", default="TEACHCLM_API_KEY", help="variable (or .env entry) holding the judge's key")
    judge.add_argument("--parallel", type=int, default=16)

    show = commands.add_parser("report", help="accuracy and compute for a run")
    show.add_argument("out", type=Path)
    show.add_argument("--no-flops", action="store_true")

    for sub in (run, judge, show):
        sub.add_argument("--questions", type=Path, default=QUESTIONS)
    args = parser.parse_args(argv)

    if args.command == "run":
        if os.environ.get("OPENAI_API_KEY") in (None, "", "dummy"):   # upstream sets a placeholder
            os.environ["OPENAI_API_KEY"] = _env("TEACHCLM_API_KEY")
        args.api_base = args.api_base or _web_url("teachclm-vllm", None, "serve") + "/v1"
        args.search_url = args.search_url or _web_url("teachclm-bcp-retriever", "Retriever", "web")
        return asyncio.run(_run(args))
    questions = load_questions(args.questions)
    if args.command == "judge":
        asyncio.run(judge_run(args.out, questions, api_base=args.api_base, model=args.model,
                              key=_env(args.key_env), name=args.name, parallel=args.parallel, rubric=args.rubric))
    print(json.dumps(report(args.out, questions, flops=args.command == "report" and not args.no_flops), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
