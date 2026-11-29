"""What a task still requires, and whether a context still holds it.

A `Need` is one thing the rest of the task depends on: an answer, a fact, a value to recall. A
dataset module turns its gold data into needs; the scorer only asks `held(need, text)`:

    1.0   the item itself is in the text (every part of it, in one of its spellings)
    0.5   only a pointer to it is (an id it can be fetched again by, at the cost of re-reading)
    0.0   neither

Matching is literal after `normalize`, on word boundaries. It cannot see a paraphrase, so it can
call a kept fact lost; it does not call a lost fact kept unless the same words occur elsewhere.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

POINTER_CREDIT = 0.5

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_QUOTES = {ord("‘"): "'", ord("’"): "'", ord("“"): '"', ord("”"): '"'}


def normalize(text: str) -> str:
    """Lower case, one kind of dash and quote, single spaces."""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES)
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass(frozen=True)
class Need:
    name: str
    #: Every part must be found; a part is found when any one of its spellings is. Spellings are
    #: already normalized. No parts: the item can only be held through a pointer.
    parts: tuple[tuple[str, ...], ...] = ()
    #: Ids the item can be fetched again by (document ids).
    pointers: tuple[str, ...] = ()
    weight: float = 1.0


def contains(normalized_text: str, spelling: str) -> bool:
    """`spelling` occurs in `normalized_text` as whole words."""
    return re.search(r"(?<!\w)" + re.escape(spelling) + r"(?!\w)", normalized_text) is not None


# Both patterns repeat one character class only, so they run in linear time on any text. (A
# nested form such as (\d+\s*)+ takes exponential time on a long number with no closing bracket.)
_DOC_RUN = re.compile(r"\bdoc(?:id|ument)?s?\b[\s:#=]*(\d[\d\s,;&]*(?:\band\b[\d\s,;&]+)*)", re.IGNORECASE)
_BRACKET_RUN = re.compile(r"\[([\d\s,;]+)\](?!\s*docid)", re.IGNORECASE)


def mentioned_ids(text: str) -> set[str]:
    """Document ids a text refers to: after "doc", "docid" or "document", or cited in square
    brackets. A bare number is not counted (ids look like years and counts), nor is the rank the
    search command prints before each hit ("[3] docid: ...")."""
    found: set[str] = set()
    for run in (*_DOC_RUN.findall(text), *_BRACKET_RUN.findall(text)):
        found.update(re.findall(r"\d+", run))
    return found


class Text:
    """A context prepared once for many `held` questions."""

    def __init__(self, text: str):
        self.normalized = normalize(text)
        self.ids = mentioned_ids(text)


def held(need: Need, text: Text | str) -> float:
    """How much of `need` the text still holds: 1.0, POINTER_CREDIT or 0.0."""
    text = text if isinstance(text, Text) else Text(text)
    if need.parts and all(any(contains(text.normalized, s) for s in part) for part in need.parts):
        return 1.0
    if any(pointer in text.ids for pointer in need.pointers):
        return POINTER_CREDIT
    return 0.0
