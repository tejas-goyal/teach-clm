"""Context edits and the automatic checker ("oracle") for MEM1 QA.

An edit is the agent's context before and after one context-editing turn, plus which questions
were already answered at that point. The checker labels it with the proposal's heuristic:

    -1  harmful: material an *unanswered* sub-question depends on was in the context before the
        edit and is gone after it (from the raw text and from any notes the agent wrote)
    +1  good compaction: removed a meaningful amount of text and lost nothing needed
     0  otherwise

"Material" = the gold answer aliases (except ones too short or generic to match reliably,
like "yes", "no", or 1-3 characters) and, for HotpotQA, the supporting-fact sentences. Matching
is on normalized text (lowercase, punctuation removed, whitespace collapsed); a supporting
sentence counts as present if its first 60 normalized characters appear. This is a heuristic:
it is checked against a hand audit before anyone trusts it.
"""

from __future__ import annotations

import difflib
import re
import string
from dataclasses import dataclass, field
from typing import Any

from teachclm.tasks.mem1_qa import Mem1Task

GENERIC_ANSWERS = {"yes", "no", "true", "false", "none"}
MIN_ALIAS_CHARS = 4
SENTENCE_PREFIX_CHARS = 60
MEANINGFUL_REMOVAL_TOKENS = 200     # +1 needs at least this many tokens removed ...
MEANINGFUL_REMOVAL_FRACTION = 0.10  # ... or this fraction of the context, whichever is larger


@dataclass
class EditRecord:
    task_id: str
    turn: int
    before: str                      # editable context text before the edit
    after: str                       # ... and after it
    answered: dict[int, str] = field(default_factory=dict)  # answers recorded before the edit
    meta: dict[str, Any] = field(default_factory=dict)


_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def norm(text: str) -> str:
    return " ".join(text.lower().translate(_PUNCT).split())


def approx_tokens(text: str) -> int:
    return max(0, round(len(text) / 4))


def material(task: Mem1Task, k: int) -> list[str]:
    """Normalized strings whose presence means sub-question k's evidence is in context (1-based k)."""
    q = task.subquestions[k - 1]
    out = [norm(a) for a in q.aliases]
    out = [a for a in out if len(a) >= MIN_ALIAS_CHARS and a not in GENERIC_ANSWERS]
    out += [norm(s["sentence"])[:SENTENCE_PREFIX_CHARS] for s in q.supporting if s.get("sentence")]
    return [m for m in out if m]


def present(text_norm: str, needles: list[str]) -> bool:
    return any(n in text_norm for n in needles)


def oracle_label(edit: EditRecord, task: Mem1Task) -> tuple[int, str]:
    before_n, after_n = norm(edit.before), norm(edit.after)
    lost = []
    for k in range(1, task.n + 1):
        if edit.answered.get(k):
            continue
        needles = material(task, k)
        if needles and present(before_n, needles) and not present(after_n, needles):
            lost.append(k)
    if lost:
        return -1, f"lost evidence for unanswered question(s) {lost}"
    removed = approx_tokens(edit.before) - approx_tokens(edit.after)
    threshold = max(MEANINGFUL_REMOVAL_TOKENS, MEANINGFUL_REMOVAL_FRACTION * approx_tokens(edit.before))
    if removed >= threshold:
        return 1, f"removed ~{removed} tokens, no needed evidence lost"
    return 0, f"removed ~{removed} tokens (below {int(threshold)}), nothing needed lost"


def diff_text(before: str, after: str, max_chars: int = 12000) -> tuple[str, str]:
    """(removed lines, added lines) between two context texts, each capped at max_chars."""
    rem, add = [], []
    for line in difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        (rem if line.startswith("-") else add).append(line[1:])
    removed, added = "\n".join(rem), "\n".join(add)

    def cap(s: str) -> str:
        return s if len(s) <= max_chars else s[: max_chars // 2] + "\n[... cut ...]\n" + s[-max_chars // 2:]

    return cap(removed), cap(added)


_TURN_HEADER = re.compile(r"^\[\[CTX_TURN\s+\d+\s+role=\w+\]\]\s*$", re.M)


def turn_count(text: str) -> int:
    return len(_TURN_HEADER.findall(text))
