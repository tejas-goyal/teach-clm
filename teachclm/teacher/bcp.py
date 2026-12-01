"""What a BrowseComp-Plus question needs.

From the benchmark's own gold data: the answer, the documents that contain it (qrel_golds) and
the documents its clues rest on (qrel_evidence). The answer is one need, held in full when its
words are in the context and by pointer when only a gold document's id is. Each evidence document
is a need held by pointer only: we know which documents matter, not which sentences in them.
"""

from __future__ import annotations

import re
from pathlib import Path

from teachclm.teacher.needs import Need, mentioned_ids, normalize

QRELS = Path("third_party/BrowseComp-Plus/topics-qrels")
ANSWER_WEIGHT, EVIDENCE_WEIGHT = 1.0, 0.25
OBSERVATION_TOKENS = 5000        # one search result: ten snippets of 512 tokens plus headers
TRAIL_WEIGHT = 0.5               # the record of what was tried, against 1.0 for the answer

_LEAD = re.compile(r"^(?:the|a|an|professor|prof\.?|dr\.?|mr\.?|mrs\.?|ms\.?|sir)\s+")
_YEARS = re.compile(r"^(\d{4})\s*(?:-|to)\s*(\d{2}|\d{4})$")
_SPLIT = re.compile(r"\s*;\s*|,\s+(?!\d{3}\b)|\s+and\s+")


def load_qrels(folder: Path | str = QRELS) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """(evidence document ids, gold document ids) per question id."""
    def read(name: str) -> dict[str, tuple[str, ...]]:
        out: dict[str, list[str]] = {}
        for line in (Path(folder) / name).read_text().splitlines():
            query_id, _, docid, relevant = line.split()
            if int(relevant) > 0:
                out.setdefault(query_id, []).append(docid)
        return {k: tuple(v) for k, v in out.items()}
    return read("qrel_evidence.txt"), read("qrel_golds.txt")


def spellings(piece: str) -> tuple[str, ...]:
    """Ways one piece of an answer may be written. Too short to match safely: none."""
    base = normalize(piece).strip(" .\"'")
    found = [base, _LEAD.sub("", base), re.sub(r"\s*\([^)]*\)", "", base).strip()]
    years = _YEARS.match(base)
    if years:
        first, last = years.group(1), years.group(2)
        last = last if len(last) == 4 else first[:2] + last
        found += [f"{first}-{last}", f"{first} to {last}", f"{first} - {last}", f"{first} and {last}",
                  f"{first} until {last}", f"{first}-{last[2:]}"]
    unique = tuple(dict.fromkeys(s for s in found if len(s) >= 3 or s.isdigit() and len(s) >= 2))
    return unique


def answer_parts(answer: str) -> tuple[tuple[str, ...], ...]:
    """The gold answer as parts that must all be present, each with its spellings. An answer that
    is a list ("2021, University of Northern Plains") has one part per item."""
    whole = spellings(answer)
    pieces = [p for p in _SPLIT.split(answer.strip()) if p.strip()]
    if len(pieces) > 1:
        parts = tuple(spellings(p) for p in pieces)
        if all(parts):
            return parts
    return (whole,) if whole else ()


def needs_for(answer: str, evidence: tuple[str, ...], gold: tuple[str, ...]) -> list[Need]:
    needs = [Need("answer", answer_parts(answer), pointers=tuple(gold), weight=ANSWER_WEIGHT)]
    needs += [Need(f"evidence {docid}", pointers=(docid,), weight=EVIDENCE_WEIGHT) for docid in evidence]
    return needs


def oracle(question: str, answer: str, evidence: tuple[str, ...], gold: tuple[str, ...]) -> str:
    """What the benchmark knows about a question and the model does not, as text for the graders."""
    return (f"Question: {question}\n"
            f"Gold answer: {answer}\n"
            f"Ids of the documents that contain the answer: {', '.join(gold) or 'unknown'}\n"
            f"Ids of the documents the question's clues rest on: {', '.join(evidence) or 'unknown'}")


# A search as the context shows it: in a command (`bash {"command": "bcp_search \\"x\\""}`), in the
# harness's list of rolled-back commands, or copied into the agent's notes.
_QUERY = re.compile(r"bcp_search\s+(?:(\\?[\"'])(.+?)\1|([^\"'\\|;&\n]+))")
_OPENED = re.compile(r"bcp_get_document\s+\\?[\"']?(\d+)")
_MARKS = str.maketrans("", "", "\\\"'")


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", normalize(text).translate(_MARKS)).strip()


def queries_kept(before: str, after: str, commands: tuple[str, ...] | list[str] = ()) -> dict | None:
    """Prototype: like `trail`, but the searches only: of the queries the context before still
    listed, the share the context after still lists. None when it listed none."""
    source = before + "\n" + "\n".join(commands)
    queries = {q for q in (_plain(m.group(2) or m.group(3)) for m in _QUERY.finditer(source)) if len(q) >= 4}
    plain_before, plain_after = _plain(before), _plain(after)
    listed = [q in plain_after for q in queries if q in plain_before]
    return {"name": "queries", "share": sum(listed) / len(listed), "of": len(listed)} if listed else None


def trail(before: str, after: str, commands: tuple[str, ...] | list[str] = ()) -> dict | None:
    """The agent's own trail, as a check for the scorer: of the searches and opened documents the
    context before still listed, the share the context after still lists. A search is listed when
    its query is in the text; an opened document when its id is named (`needs.mentioned_ids`) or
    its command is still there. `commands` are commands run earlier in the episode whose turns
    may be gone (edited or rolled back): they count if the context before still listed them, as
    notes for instance. None when the context before listed nothing.

    This sees strings, not understanding: it cannot tell whether the edit kept what a search
    found, and a fair summary ("six variants of X, nothing") reads as lost."""
    source = before + "\n" + "\n".join(commands)
    queries = {q for q in (_plain(m.group(2) or m.group(3)) for m in _QUERY.finditer(source)) if len(q) >= 4}
    opened = set(_OPENED.findall(source))
    plain_before, plain_after = _plain(before), _plain(after)
    ids_before = mentioned_ids(before) | set(_OPENED.findall(before))
    ids_after = mentioned_ids(after) | set(_OPENED.findall(after))
    listed = [q in plain_after for q in queries if q in plain_before] + [d in ids_after for d in opened if d in ids_before]
    if not listed:
        return None
    return {"name": "trail", "weight": TRAIL_WEIGHT, "share": sum(listed) / len(listed), "of": len(listed)}
