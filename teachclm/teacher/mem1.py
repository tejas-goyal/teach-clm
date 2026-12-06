"""What a MEM1 multi-question task needs, for the teacher (teachclm.teacher.score), modelled on `bcp`.

The five things a dataset supplies (docs/teacher.md, "Adding a dataset"):

1. oracle: every question still OPEN at this point (not yet answered correctly) with its gold
   answers and, for HotpotQA, its supporting sentences. A question already answered correctly is
   listed as done: its evidence is no longer needed (the recorded answer lives outside the
   context). "The answer" at a given point is therefore each open question's gold answer.
2. task: the agent's task text (the questions and the tools), as the agent saw it.
3. OBSERVATION_TOKENS = 500: one search result (3 passages), median 496 tokens over 2,730 search
   results in the gate-8k CLM runs.
4. checks: `trail`, as for BrowseComp-Plus: of the search queries the context before still
   listed, the share the context after still lists (weight 0.5). MEM1 has no document fetch,
   so there are no opened documents and no pointer credit beyond what the grader gives a title.
5. needs_for: gold answers as literal needs (cross-check only).

`reward` is arm T's reward function for teachclm.rl.edit_rollout (TEACHCLM_EDIT_REWARD=
teachclm.teacher.mem1:reward). Backend: TEACHCLM_TEACHER_BACKEND = "sail" (default; DeepSeek through
an OpenAI-compatible endpoint, teachclm.teacher.openai_backend) or "anthropic" (Claude, as in
Tejas's runs; ANTHROPIC_API_KEY).
"""

from __future__ import annotations

import os
import re
from typing import Any

from teachclm.metrics.edits import diff_text
from teachclm.tasks.mem1_qa import Mem1Task, em
from teachclm.teacher.needs import Need, normalize

OBSERVATION_TOKENS = 500
WALL_TOKENS = 6144          # 8192 budget - 2048 reserve: the wall the harness enforces
TRAIL_WEIGHT = 0.5


def open_questions(task: Mem1Task, answered: dict[int, str]) -> list[int]:
    return [k for k in range(1, task.n + 1) if not em(answered.get(k), task.subquestions[k - 1].aliases)]


def oracle(task: Mem1Task, answered: dict[int, str]) -> str:
    lines = [f"The agent must answer {task.n} questions. Gold data for each:"]
    still_open = set(open_questions(task, answered))
    for k, q in enumerate(task.subquestions, 1):
        if k not in still_open:
            lines.append(f"\nQuestion {k}: {q.question}\nStatus: ALREADY ANSWERED CORRECTLY (recorded outside the "
                         "context); nothing about it is needed any more.")
            continue
        lines.append(f"\nQuestion {k}: {q.question}\nGold answer: {' | '.join(q.aliases)}")
        sents = [s.get("sentence") for s in q.supporting if s.get("sentence")]
        if sents:
            lines.append("Sentences the answer rests on (from Wikipedia): " + " ".join(sents))
    return "\n".join(lines)


def needs_for(task: Mem1Task, answered: dict[int, str]) -> list[Need]:
    out = []
    for k in open_questions(task, answered):
        spellings = tuple(dict.fromkeys(normalize(a) for a in task.subquestions[k - 1].aliases if len(a) >= 2))
        out.append(Need(f"answer {k}", (spellings,) if spellings else ()))
    return out


_QUERY = re.compile(r"(?<![\w-])search\s+(?:(\\?[\"'])(.+?)\1|([^\"'\\|;&\n]+))")
_MARKS = str.maketrans("", "", "\\\"'")


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", normalize(text).translate(_MARKS)).strip()


def trail(before: str, after: str) -> dict | None:
    """Of the search queries the context before listed, the share the context after still lists."""
    queries = {q for q in (_plain(m.group(2) or m.group(3)) for m in _QUERY.finditer(before)) if len(q) >= 4}
    if not queries:
        return None
    plain_after = _plain(after)
    listed = [q in plain_after for q in queries]
    return {"name": "trail", "weight": TRAIL_WEIGHT, "share": sum(listed) / len(listed), "of": len(listed)}


def added_spans(before: str, after: str) -> list[str]:
    _, added = diff_text(before, after, max_chars=10**7)
    return [line for line in added.splitlines() if line.strip()]


# ------------------------------------------------------------------ arm T reward

_TEACHER = None


def teacher():
    global _TEACHER
    if _TEACHER is None:
        backend = os.environ.get("TEACHCLM_TEACHER_BACKEND", "sail")
        if backend == "anthropic":
            from teachclm.teacher.score import Teacher
            _TEACHER = Teacher(os.environ["ANTHROPIC_API_KEY"], parallel=int(os.environ.get("TEACHER_PARALLEL", "32")))
        else:
            from teachclm.teacher.openai_backend import OpenAITeacher
            _TEACHER = OpenAITeacher(parallel=int(os.environ.get("TEACHER_PARALLEL", "64")))
    return _TEACHER


def space_for(tokens_before: int, tokens_after: int, rule: str | None = None) -> float:
    """The space term. Rule "comfort" (default; the main arm T run): Tejas's space_value, so an edit
    earns space only when there was less than comfortable room (2 searches) left. Rule "half" (arm T
    with Sahil's compact-early prompt, which tells the agent to compact once past half the budget):
    an edit is due once the context is past half the wall; then 1.0 if it leaves comfortable room,
    0.5 if it bought at least one search of room but not comfort, 0.0 if it bought less. This is the
    same change Tejas made on BrowseComp-Plus to match his guided prompt (docs/teacher.md, v3 tweak 1)."""
    from teachclm.teacher.score import COMFORTABLE, room, space_value

    rule = rule or os.environ.get("TEACHCLM_ARMT_SPACE_RULE", "comfort")
    if rule == "comfort":
        return space_value(tokens_before, tokens_after, WALL_TOKENS, OBSERVATION_TOKENS)
    if rule != "half":
        raise ValueError(f"unknown space rule {rule!r}")
    if tokens_before <= WALL_TOKENS // 2:
        return 0.0
    before, after = room(tokens_before, WALL_TOKENS, OBSERVATION_TOKENS), room(tokens_after, WALL_TOKENS, OBSERVATION_TOKENS)
    if after - before < 1:
        return 0.0
    return 1.0 if after >= COMFORTABLE else 0.5


async def reward(before: str, after: str, task: Mem1Task, answered: dict[int, str],
                 tokens_before: int, tokens_after: int) -> tuple[float, dict[str, Any]]:
    """The teacher's score for one applied edit. Raises if the grader gave no verdict (the rollout
    then leaves the reply out of training)."""
    space = space_for(tokens_before, tokens_after)
    info: dict[str, Any] = {"space": space}
    if space == 0:  # no room bought: 0 without a call (as score_edit, but skipping the facts call)
        info.update(retention=None, faithful=None, kind="edit")
        return 0.0, info
    t = teacher()
    facts = await t.needed_facts(oracle(task, answered), before)
    score = await t.score_edit(facts, before, after, added_spans(before, after), task=task.instruction(),
                               tokens_before=tokens_before, tokens_after=tokens_after, budget=WALL_TOKENS,
                               observation=OBSERVATION_TOKENS, checks=[trail(before, after)], space=space)
    if score.total is None:
        raise RuntimeError("teacher gave no verdict")
    info.update(retention=score.retention, faithful=score.faithfulness, kind=score.kind, n_facts=len(facts),
                settled=(score.details.get("faithfulness") or {}).get("settled_answer", ""))
    return float(score.total), info
