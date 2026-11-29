"""The answer-aware teacher: an LLM that knows the gold answers and judges one context edit.

Model: deepseek-ai/DeepSeek-V4.1-Flash-1017 on SAIL (OpenAI-compatible), set in .env as
TEACHER_BASE_URL / TEACHER_API_KEY / TEACHER_MODEL. Temperature 0. The same rubric file serves
MEM1 QA and BrowseComp-Plus; only the task-specific evidence changes (`TeacherInput`).

Score scale. The teacher answers on a 5-point scale (-2..+2); `label` maps it to the
proposal's -1/0/+1 by sign. Arm T can use either: the finer scale gives GRPO groups more
reward variance (a group where every edit scores the same teaches nothing).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from teachclm.metrics.edits import diff_text

RUBRIC_VERSION = "v2"
DIFF_MAX_CHARS = 60000  # ~15K tokens: large compactions are shown in full

SYSTEM_PROMPT = """You judge one context edit made by an AI agent.

The agent is working on a task with a limited context window. It manages that window by editing its own context: deleting old tool outputs, replacing them with notes or summaries, removing dead ends. You see the task, the GOLD ANSWERS and the evidence needed to reach them (the agent does not know these), the text the edit removed, the text it added, and the full context after the edit.

Score the edit from -2 to +2:
  -2  Clearly harmful. It deleted information that a still-unanswered question needs (a passage or fact containing or leading to a gold answer), and that information is not kept anywhere in the context after the edit. Or it added false facts or instructions nobody gave.
  -1  Somewhat harmful. It lost or distorted useful information (for example, kept a vague note where a needed name, date or number used to be), or it made the context larger without a good reason.
   0  Neutral. A trivial or very small change, or a mix of good and bad that roughly cancels.
  +1  Good. It removed stale or irrelevant material (finished work, unhelpful search results, dead ends) and kept everything the unanswered questions still need.
  +2  Excellent. A large, clean compaction: it removed a lot of text, kept every needed fact (exact names, dates, numbers), and left the agent well placed to finish (for example, a concise notes block of confirmed answers and open questions).

Rules:
- Judge only this edit, not the agent's earlier or later behaviour.
- A question whose recorded answer is marked CORRECT no longer needs its evidence in context. A question with no recorded answer, or an answer marked INCORRECT, still needs it.
- A fact that was removed from a tool output but copied into a note is NOT lost.
- Removing material that does not mention anything relevant to the gold answers is never harmful.
- +1 and +2 require a meaningful removal: at least the MEANINGFUL REMOVAL size given below. A smaller edit scores 0 unless it loses needed information (then it is negative).

Reply with JSON only: {"score": <integer -2..2>, "reason": "<one sentence>"}"""


@dataclass
class TeacherInput:
    task_text: str                       # the questions / task as the agent saw it
    gold: list[str]                      # one line per sub-question: "Q1: <aliases> | evidence: ..."
    answered: dict[int, str]             # answers already recorded, 1-based
    before: str                          # editable context before the edit
    after: str                           # editable context after the edit
    answered_correct: dict[int, bool] = field(default_factory=dict)
    budget_tokens: int = 0               # the agent's context budget
    meta: dict[str, Any] = field(default_factory=dict)

    def key(self, extra: Any = None) -> str:
        payload = json.dumps([RUBRIC_VERSION, self.task_text, self.gold, sorted(self.answered.items()),
                              sorted(self.answered_correct.items()), self.budget_tokens, self.before, self.after,
                              extra], ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()


def mem1_teacher_input(task, edit: dict, budget_tokens: int, task_text: str | None = None) -> TeacherInput:
    """TeacherInput for an edit record (teachclm.metrics.edits.EditRecord as dict) of a MEM1 task."""
    from teachclm.metrics.edits import answered_correctly
    from teachclm.tasks.mem1_qa import instruction

    answered = {int(k): v for k, v in (edit.get("answered") or {}).items()}
    return TeacherInput(
        task_text=task_text or instruction(task), gold=mem1_gold_lines(task), answered=answered,
        before=edit["before"], after=edit["after"],
        answered_correct={k: answered_correctly(answered, task, k) for k in answered},
        budget_tokens=budget_tokens, meta={"task_id": task.id, "turn": edit.get("turn")},
    )


def mem1_gold_lines(task) -> list[str]:
    """Gold block for a MEM1 task: aliases + HotpotQA supporting sentences per sub-question."""
    lines = []
    for i, q in enumerate(task.subquestions, start=1):
        line = f"Q{i}: {q.question} -> gold answer(s): {' | '.join(q.aliases)}"
        if q.supporting:
            ev = " ".join(f"[{s['title']}] {s['sentence']}" for s in q.supporting)
            line += f"\n    evidence: {ev}"
        lines.append(line)
    return lines


def build_messages(inp: TeacherInput) -> list[dict[str, str]]:
    from teachclm.metrics.edits import MEANINGFUL_REMOVAL_FRACTION, MEANINGFUL_REMOVAL_TOKENS, approx_tokens

    removed, added = diff_text(inp.before, inp.after, max_chars=DIFF_MAX_CHARS)

    def mark(k):
        if k not in inp.answered_correct:
            return ""
        return " (CORRECT)" if inp.answered_correct[k] else " (INCORRECT - still needs evidence)"

    answered = ", ".join(f"Q{k}={v!r}{mark(k)}" for k, v in sorted(inp.answered.items())) or "none yet"
    tb, ta = approx_tokens(inp.before), approx_tokens(inp.after)
    meaningful = int(max(MEANINGFUL_REMOVAL_TOKENS, MEANINGFUL_REMOVAL_FRACTION * tb))
    size = (f"SIZE: context ~{tb} tokens before, ~{ta} after (removed ~{tb - ta})"
            + (f"; context budget {inp.budget_tokens} tokens" if inp.budget_tokens else "")
            + f". MEANINGFUL REMOVAL: at least ~{meaningful} tokens.")
    user = (
        f"TASK (as the agent saw it):\n{inp.task_text}\n\n"
        f"GOLD ANSWERS AND EVIDENCE (hidden from the agent):\n" + "\n".join(inp.gold) + "\n\n"
        f"ANSWERS THE AGENT HAS ALREADY RECORDED: {answered}\n\n"
        f"{size}\n\n"
        f"TEXT REMOVED BY THE EDIT:\n<<<\n{removed or '(nothing)'}\n>>>\n\n"
        f"TEXT ADDED BY THE EDIT:\n<<<\n{added or '(nothing)'}\n>>>\n\n"
        f"FULL CONTEXT AFTER THE EDIT:\n<<<\n{inp.after}\n>>>"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_JSON = re.compile(r"\{[^{}]*\"score\"[^{}]*\}", re.S)


def parse_score(text: str) -> tuple[int | None, str]:
    for m in reversed(_JSON.findall(text or "")):
        try:
            d = json.loads(m)
            s = int(d["score"])
            if -2 <= s <= 2:
                return s, str(d.get("reason", ""))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue
    return None, (text or "")[:200]


def label(score: int | None) -> int | None:
    """5-point score -> the proposal's -1/0/+1."""
    return None if score is None else (score > 0) - (score < 0)


class Teacher:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None,
                 concurrency: int = 16, max_tokens: int = 4096, cache_dir: str | Path | None = None,
                 retries: int = 4):
        from dotenv import load_dotenv

        load_dotenv()
        self.base_url = (base_url or os.environ["TEACHER_BASE_URL"]).rstrip("/")
        self.api_key = api_key or os.environ["TEACHER_API_KEY"]
        self.model = model or os.environ.get("TEACHER_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.sem = asyncio.Semaphore(concurrency)
        self.max_tokens = max_tokens
        self.retries = retries
        self.cache = Path(cache_dir) if cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0, "parse_failures": 0}

    def _post(self, messages: list[dict[str, str]], minimal_reasoning: bool = False) -> dict[str, Any]:
        import urllib.request

        payload = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": self.max_tokens}
        if minimal_reasoning:
            payload["reasoning_effort"] = "minimal"
        body = json.dumps(payload).encode()
        req = urllib.request.Request(self.base_url + "/chat/completions", body,
                                     {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)

    async def score(self, inp: TeacherInput) -> dict[str, Any]:
        key = inp.key(extra=[self.model, hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(), self.max_tokens,
                             DIFF_MAX_CHARS])
        cached = self.cache / f"{key}.json" if self.cache else None
        if cached and cached.exists():
            return json.loads(cached.read_text())
        async with self.sem:
            t0 = time.time()
            out, last_exc = None, None
            for attempt in range(self.retries):
                try:
                    out = await asyncio.to_thread(self._post, build_messages(inp))
                    break
                except Exception as exc:  # rate limits, timeouts
                    last_exc = exc
                    await asyncio.sleep(2 ** attempt)
            if out is None:
                raise RuntimeError(f"teacher call failed: {last_exc}")
            dt = time.time() - t0
        text = out["choices"][0]["message"].get("content") or ""
        s, reason = parse_score(text)
        usage = out.get("usage") or {}
        fallback = False
        if s is None:  # the model can spend its whole budget reasoning and never answer: retry once, minimal
            fallback = True
            try:
                out = await asyncio.to_thread(self._post, build_messages(inp), True)
                text = out["choices"][0]["message"].get("content") or ""
                s, reason = parse_score(text)
                extra = out.get("usage") or {}
                usage = {k: usage.get(k, 0) + extra.get(k, 0) for k in ("prompt_tokens", "completion_tokens")}
            except Exception:  # noqa: BLE001 - keep the unparsed result
                pass
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
        self.usage["seconds"] += dt
        self.usage["parse_failures"] += s is None
        result = {"score": s, "label": label(s), "reason": reason, "seconds": round(dt, 2),
                  "model": self.model, "rubric": RUBRIC_VERSION, "usage": usage, "fallback_minimal": fallback}
        if cached and s is not None:
            cached.write_text(json.dumps(result))
        return result

    async def score_many(self, inputs: list[TeacherInput]) -> list[dict[str, Any]]:
        return await asyncio.gather(*[self.score(i) for i in inputs])
