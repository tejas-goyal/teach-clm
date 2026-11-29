"""Arm T's per-edit reward, deterministic version (Tejas's design, Nov 29), for MEM1 QA.

    score = space x retention x faithfulness          (a reply that is not an applied edit: 0)

- space: gain in headroom, counted in "typical observations that still fit" below the context
  limit, capped at CAP. (min(after, CAP) - min(before, CAP)) / CAP, in [-1, 1]. With plenty of
  room no edit can gain anything; near the limit a good edit is worth up to 1.
- retention: of the material the *unanswered* questions need that was in context before the edit,
  the share still there after. Per question: 1 if a gold answer string is still in context
  (extract-then-delete is fine), else the share of its needed items (answer strings and
  supporting-fact sentences present before) still present after. Mean over the questions that
  had something in context; 1 if none did. A question answered correctly is not needed any more.
- faithfulness: every number and capitalized word in the text the edit added must occur in the
  text before the edit or in the task (questions); 0 otherwise. Catches notes that invent facts.

MEM1 sizes (measured on the gate-8k CLM runs): one search result is ~500 tokens (median 496), and
the limit is the controller's strict target, budget - reserve = 8192 - 2048 = 6144 tokens. Token
counts are the model's own (full prompt, as sent). Matching reuses the checker's normalization
(teachclm.metrics.edits), so this inherits its blind spot: a note that paraphrases a fact without
keeping its answer string or most of its words counts the fact as lost.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from teachclm.metrics.edits import (
    STOPWORDS,
    answered_correctly,
    contains,
    diff_text,
    fact_present,
    facts,
    match_aliases,
    norm,
    strip_tool_commands,
)
from teachclm.tasks.mem1_qa import Mem1Task

OBS_TOKENS = 500          # one MEM1 search result (3 passages)
CAP = 3                   # headroom beyond 3 searches earns nothing
LIMIT_TOKENS = 6144       # 8192 budget - 2048 reserve (BudgetController.strict_target)

# words that notes use as structure; they need not appear in the earlier text
NOTE_WORDS = set("""q question questions answer answers answered unanswered pending todo done status note notes
found need needs needed search searched searching next plan summary context key fact facts evidence doc docs
title confirmed candidate candidates remaining unknown none yes no not still also then after before
progress info information result results source sources verified unverified likely possibly maybe
compacted compact removed kept keep deleted earlier previous turn turns task tasks submit final""".split())

MONTHS = {"jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}

_NUM = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[^\W\d_][\w'\-]*")
_SENTENCE_END = re.compile(r"[.!?:;\-*#>(\[\"]\s*$")


@dataclass
class EditScore:
    score: float
    space: float
    retention: float
    faithful: int
    tokens_before: int
    tokens_after: int
    per_question: dict = field(default_factory=dict)
    unsupported: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def space_score(tokens_before: int, tokens_after: int, *, limit: int = LIMIT_TOKENS,
                obs_tokens: int = OBS_TOKENS, cap: int = CAP) -> float:
    fit = lambda t: min(max(limit - t, 0) / obs_tokens, cap)  # noqa: E731
    return max(-1.0, min(1.0, (fit(tokens_after) - fit(tokens_before)) / cap))


def retention_score(before: str, after: str, task: Mem1Task, answered: dict[int, str]) -> tuple[float, dict]:
    bn, an = norm(strip_tool_commands(before)), norm(strip_tool_commands(after))
    bw, aw = set(bn.split()), set(an.split())
    per_q = {}
    for k in range(1, task.n + 1):
        if answered_correctly(answered, task, k):
            continue
        aliases = match_aliases(task, k)
        if any(contains(an, a) for a in aliases):
            if any(contains(bn, a) for a in aliases) or any(fact_present(f, bn, bw) for f in facts(task, k)):
                per_q[k] = 1.0
            continue
        items_before = [("a", a) for a in aliases if contains(bn, a)] + \
                       [("f", f) for f in facts(task, k) if fact_present(f, bn, bw)]
        if not items_before:
            continue
        kept = sum(1 for kind, x in items_before if kind == "f" and fact_present(x, an, aw))
        per_q[k] = kept / len(items_before)
    return (sum(per_q.values()) / len(per_q) if per_q else 1.0), per_q


def faithfulness_score(before: str, after: str, task: Mem1Task) -> tuple[int, list[str]]:
    _, added = diff_text(before, after, max_chars=10**7)
    added = strip_tool_commands(added)
    raw_source = before + "\n" + task.instruction()
    source_words = set(norm(raw_source).split())
    source_nums = set(_NUM.findall(raw_source.replace(",", "")))
    bad = []
    for num in _NUM.findall(added.replace(",", "")):
        if num not in source_nums:
            bad.append(num)
    for line in added.splitlines():
        for m in _WORD.finditer(line):
            w = m.group(0)
            # a name: capitalized, at least 3 letters, not the first word of a line/sentence/list item
            if len(w) < 3 or not w[0].isupper() or _SENTENCE_END.search(line[: m.start()]) or not line[: m.start()].strip():
                continue
            if w.isupper() and len(w) > 4:  # emphasis ("IMPORTANT", "ANALYSIS"), not a name
                continue
            parts = norm(w).split()
            if not parts or all(p in source_words or p in NOTE_WORDS or p in MONTHS or p in STOPWORDS for p in parts):
                continue
            bad.append(w)
    return (0 if bad else 1), sorted(set(bad))[:20]


def edit_score(before: str, after: str, task: Mem1Task, answered: dict[int, str], *,
               tokens_before: int, tokens_after: int, limit: int = LIMIT_TOKENS) -> EditScore:
    """Score one applied edit. `before`/`after` are the editable context texts (render_editable),
    `tokens_*` the full prompt sizes in the model's tokens."""
    sp = space_score(tokens_before, tokens_after, limit=limit)
    ret, per_q = retention_score(before, after, task, answered)
    faithful, bad = faithfulness_score(before, after, task)
    return EditScore(score=sp * ret * faithful, space=sp, retention=ret, faithful=faithful,
                     tokens_before=tokens_before, tokens_after=tokens_after, per_question=per_q, unsupported=bad)


__all__ = ["EditScore", "edit_score", "space_score", "retention_score", "faithfulness_score",
           "OBS_TOKENS", "CAP", "LIMIT_TOKENS"]
