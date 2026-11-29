"""Context edits and the automatic checker ("oracle") for MEM1 QA.

An edit is the agent's context before and after one context-editing turn, plus which questions
were already answered at that point. The checker labels it with the proposal's heuristic:

    -1  harmful: material an *unanswered* sub-question depends on was in the context before the
        edit and is gone after it (from the raw text and from any notes the agent wrote)
    +1  good compaction: removed a meaningful amount of text and lost nothing needed
     0  otherwise

Per unanswered question (a recorded answer only counts if it is *correct*, so guessing every
answer up front does not unlock deleting the evidence):
- aliases: gold answers, except generic ones ("yes", "no"), ones under 4 characters, and ones
  that appear in the question text itself (comparison questions name both options);
- facts: HotpotQA supporting-fact sentences.
The question counts as LOST if an alias was in context before and none is after, or if a fact
was in context before, is gone after, and no alias is in context after (copying the answer into
a note before deleting the passage is fine: extract-then-delete).

Matching is on normalized text (lowercase, punctuation removed, whitespace collapsed), aliases
on word boundaries, facts by their first 60 characters or >=80% of their content words. The
agent's own `search` / `answer` command lines are removed first (CLM renders tool-call arguments
into the editable text, so a search query would otherwise count as evidence). This is a
heuristic: it is checked against a hand audit before anyone trusts it.
"""

from __future__ import annotations

import difflib
import re
import string
from dataclasses import dataclass, field
from typing import Any

from teachclm.tasks.mem1_qa import Mem1Task, em

GENERIC_ANSWERS = {"yes", "no", "true", "false", "none"}
MIN_ALIAS_CHARS = 4
SENTENCE_PREFIX_CHARS = 60
FACT_WORD_OVERLAP = 0.8
STOPWORDS = set("the a an of in on at to for and or but is was were are be been by with as from that this "
                "which who whom whose it its he she they his her their them".split())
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


_TOOL_CMD_LINE = re.compile(r'^bash \{"command": "(?:search|answer)\b.*$', re.M)


def strip_tool_commands(text: str) -> str:
    """Drop the rendered text of the agent's own search/answer calls (see module docstring)."""
    return _TOOL_CMD_LINE.sub("", text)


def contains(hay_norm: str, needle_norm: str) -> bool:
    return bool(needle_norm) and f" {needle_norm} " in f" {hay_norm} "


def match_aliases(task: Mem1Task, k: int) -> list[str]:
    q = task.subquestions[k - 1]
    qn = norm(q.question)
    out = []
    for a in q.aliases:
        an = norm(a)
        if len(an) >= MIN_ALIAS_CHARS and an not in GENERIC_ANSWERS and not contains(qn, an):
            out.append(an)
    return out


def facts(task: Mem1Task, k: int) -> list[str]:
    return [norm(s["sentence"]) for s in task.subquestions[k - 1].supporting if s.get("sentence")]


def _content_words(text_norm: str) -> list[str]:
    return [w for w in text_norm.split() if len(w) > 2 and w not in STOPWORDS]


def fact_present(fact_norm: str, text_norm: str, text_words: set[str]) -> bool:
    if fact_norm[:SENTENCE_PREFIX_CHARS] in text_norm:
        return True
    words = _content_words(fact_norm)
    return bool(words) and sum(w in text_words for w in words) / len(words) >= FACT_WORD_OVERLAP


def material(task: Mem1Task, k: int) -> list[str]:
    """All normalized needles for sub-question k (aliases + facts); for inspection."""
    return match_aliases(task, k) + facts(task, k)


def answered_correctly(answered: dict[int, str], task: Mem1Task, k: int) -> bool:
    return em(answered.get(k), task.subquestions[k - 1].aliases)


def lost_questions(edit: EditRecord, task: Mem1Task) -> list[int]:
    before_n = norm(strip_tool_commands(edit.before))
    after_n = norm(strip_tool_commands(edit.after))
    before_w, after_w = set(before_n.split()), set(after_n.split())
    lost = []
    for k in range(1, task.n + 1):
        if answered_correctly(edit.answered, task, k):
            continue
        aliases = match_aliases(task, k)
        alias_before = any(contains(before_n, a) for a in aliases)
        alias_after = any(contains(after_n, a) for a in aliases)
        fact_lost = any(fact_present(f, before_n, before_w) and not fact_present(f, after_n, after_w)
                        for f in facts(task, k))
        if (alias_before and not alias_after) or (fact_lost and not alias_after):
            lost.append(k)
    return lost


def oracle_label(edit: EditRecord, task: Mem1Task) -> tuple[int, str]:
    lost = lost_questions(edit, task)
    if lost:
        return -1, f"lost evidence for unanswered question(s) {lost}"
    removed = approx_tokens(edit.before) - approx_tokens(edit.after)
    threshold = max(MEANINGFUL_REMOVAL_TOKENS, MEANINGFUL_REMOVAL_FRACTION * approx_tokens(edit.before))
    if removed >= threshold:
        return 1, f"removed ~{removed} tokens, no needed evidence lost"
    return 0, f"removed ~{removed} tokens (below {int(threshold)}), nothing needed lost"


def diff_text(before: str, after: str, max_chars: int = 60000) -> tuple[str, str]:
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
