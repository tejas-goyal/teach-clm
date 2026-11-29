"""MEM1 multi-question QA (M4): N questions from one dataset joined into one task.

Follows MEM1 (github.com/MIT-MI/MEM1, Mem1/gen_data/data_process/qa_search_*_merge_multi.py):
questions come from FlashRAG's copies of HotpotQA and NQ (HF `RUC-NLPIR/FlashRAG_datasets`),
each gets a trailing '?', and N consecutive questions of one source form one task. Unlike
MEM1 we keep every sub-question separately, with its gold aliases and, for HotpotQA, its
supporting-fact sentences (needed by the edit checker and the teacher).

Splits:
- evaluation (baseline grid, checkpoint evals): HotpotQA `dev`, NQ `test`
- RL training: HotpotQA `train` (first ~30 MB only), NQ `train`

The agent answers with two commands available in its shell (teachclm.tasks.qa_tools):
    search "query"                 top-3 Wikipedia passages, MEM1's format
    answer <question number> "<answer>"   records/overwrites one answer
then submits with CLM's standalone `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.

Grading (`grade`): per sub-question exact match after SQuAD-style normalization (MEM1's
qa_multiple.py `normalize_answer` / `em_check`), checked against every gold alias. Score =
fraction of sub-questions correct; MEM1's 0..N count is `n_correct`. Unanswered = wrong.
"""

from __future__ import annotations

import json
import os
import random
import re
import string
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

HF_BASE = "https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets/resolve/main"
CACHE = Path(os.environ.get("TEACHCLM_DATA_CACHE", Path.home() / ".cache" / "teachclm" / "flashrag"))
EVAL_SPLIT = {"hotpotqa": "dev", "nq": "test"}
TRAIN_SPLIT = {"hotpotqa": "train", "nq": "train"}
# hotpotqa/train.jsonl is 570 MB; its first 30 MB hold ~3k questions, plenty for RL.
MAX_BYTES = {("hotpotqa", "train"): 30_000_000}


@dataclass
class SubQuestion:
    id: str
    question: str
    aliases: list[str]
    supporting: list[dict[str, str]] = field(default_factory=list)  # [{"title", "sentence"}], HotpotQA only


@dataclass
class Mem1Task:
    id: str
    source: str
    split: str
    n: int
    subquestions: list[SubQuestion]

    @property
    def questions(self) -> list[str]:
        return [q.question for q in self.subquestions]

    @property
    def gold(self) -> list[list[str]]:
        return [q.aliases for q in self.subquestions]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # teachclm.tasks.base.Task interface
    def instruction(self) -> str:
        return instruction(self)

    def grade(self, answers: dict[int, str]) -> dict[str, Any]:
        return grade(self, answers)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Mem1Task":
        return cls(d["id"], d["source"], d["split"], d["n"], [SubQuestion(**q) for q in d["subquestions"]])


# ---------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------
def raw_path(source: str, split: str) -> Path:
    """Download (once) FlashRAG's jsonl for source/split; large files are cut at MAX_BYTES."""
    path = CACHE / source / f"{split}.jsonl"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(f"{HF_BASE}/{source}/{split}.jsonl")
    limit = MAX_BYTES.get((source, split))
    if limit:
        req.add_header("Range", f"bytes=0-{limit - 1}")
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    if limit:  # the server may ignore Range; cut ourselves, then drop the partial last line
        data = data[:limit]
        data = data[: data.rfind(b"\n") + 1]
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.rename(path)
    return path


def _supporting(meta: dict[str, Any]) -> list[dict[str, str]]:
    """HotpotQA supporting-fact sentences, looked up in the example's own context."""
    sf, ctx = meta.get("supporting_facts") or {}, meta.get("context") or {}
    titles, sents = ctx.get("title") or [], ctx.get("sentences") or []
    by_title = dict(zip(titles, sents))
    out = []
    for title, sid in zip(sf.get("title") or [], sf.get("sent_id") or []):
        sentences = by_title.get(title) or []
        if 0 <= sid < len(sentences):
            out.append({"title": title, "sentence": sentences[sid].strip()})
    return out


HOTPOT_DEV_PARQUET = ("https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/"
                      "validation-00000-of-00001.parquet")


def hotpot_dev_supporting() -> dict[int, list[dict[str, str]]]:
    """Supporting-fact sentences for HotpotQA dev from the original release (distractor setting),
    by position. FlashRAG's dev copy loses them for most questions (its `context` keeps only some
    paragraphs); FlashRAG's `dev_<i>` is the i-th question of the original file."""
    import pandas as pd  # dev dependency; only needed to build task files

    path = CACHE / "hotpotqa" / "orig_validation.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(HOTPOT_DEV_PARQUET, timeout=600) as r:
            path.write_bytes(r.read())
    out = {}
    for i, row in enumerate(pd.read_parquet(path).itertuples()):
        by_title = dict(zip(row.context["title"], row.context["sentences"]))
        facts = []
        for title, sid in zip(row.supporting_facts["title"], row.supporting_facts["sent_id"]):
            sents = by_title.get(title)
            if sents is not None and 0 <= sid < len(sents):
                facts.append({"title": str(title), "sentence": str(sents[sid]).strip()})
        out[i] = facts
    return out


def load_questions(source: str, split: str, path: Path | None = None,
                   levels: tuple[str, ...] | None = None) -> list[SubQuestion]:
    """`levels` keeps only HotpotQA questions of those difficulty levels (dev is all "hard")."""
    out = []
    with open(path or raw_path(source, split), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if levels and (d.get("metadata") or {}).get("level") not in levels:
                continue
            q = d["question"].strip()
            q = q if q.endswith("?") else q + "?"
            out.append(SubQuestion(
                id=f"{source}:{split}:{d['id']}",
                question=q,
                aliases=[a for a in d.get("golden_answers") or [] if isinstance(a, str) and a.strip()],
                supporting=_supporting(d.get("metadata") or {}),
            ))
    if source == "hotpotqa" and split == "dev" and path is None:
        orig = hotpot_dev_supporting()
        for q in out:
            i = int(q.id.rsplit("_", 1)[1])
            if orig.get(i):
                q.supporting = orig[i]
    return [q for q in out if q.aliases]


def build_tasks(source: str, split: str, n: int, num_tasks: int, seed: int = 0,
                questions: list[SubQuestion] | None = None) -> list[Mem1Task]:
    """`num_tasks` tasks of `n` questions each, from one source. Questions are shuffled once
    with `seed` (so different n draw from the same question order) and cut into consecutive
    chunks, as MEM1 does with its merge scripts."""
    qs = list(questions if questions is not None else load_questions(source, split))
    random.Random(seed).shuffle(qs)
    if len(qs) < n * num_tasks:
        raise ValueError(f"{source}/{split}: {len(qs)} questions, need {n * num_tasks}")
    return [
        Mem1Task(id=f"{source}-{split}-n{n}-s{seed}-{i:04d}", source=source, split=split, n=n,
                 subquestions=qs[i * n:(i + 1) * n])
        for i in range(num_tasks)
    ]


def save_tasks(tasks: list[Mem1Task], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")


def load_tasks(path: str | Path) -> list[Mem1Task]:
    with open(path, encoding="utf-8") as f:
        return [Mem1Task.from_dict(json.loads(l)) for l in f if l.strip()]


# ---------------------------------------------------------------------------------------
# Instruction shown to the agent (inside CLM's task template)
# ---------------------------------------------------------------------------------------
def instruction(task: Mem1Task) -> str:
    qs = "\n".join(f"{i}. {q}" for i, q in enumerate(task.questions, start=1))
    return (
        f"Answer all {task.n} questions below. Use the Wikipedia search tool for facts you are not sure of.\n\n"
        f"{qs}\n\n"
        "Two extra shell commands are installed. Run them through your `bash` tool like any other command:\n"
        '- `search "<query>"` prints the top 3 Wikipedia passages for a short keyword query. '
        "Search one question at a time.\n"
        '- `answer <question number> "<answer>"` records your answer to one question '
        "(answering the same number again overwrites it).\n"
        'For example, call `bash` with the command `search "Russian Civil War end date"`, '
        'and later `answer 1 "1922"`.\n\n'
        "Answers must be short: just the entity, name, date, number or yes/no, with no explanation. "
        "Record an answer for every question (your best guess if unsure); unanswered questions count as wrong. "
        "When all answers are recorded, submit."
    )


# ---------------------------------------------------------------------------------------
# Grading (MEM1 qa_multiple.py normalization)
# ---------------------------------------------------------------------------------------
_PUNCT = set(string.punctuation)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(prediction: str | None, aliases: list[str]) -> bool:
    if prediction is None:
        return False
    p = normalize_answer(str(prediction))
    return bool(p) and any(normalize_answer(a) == p for a in aliases)


def f1(prediction: str | None, aliases: list[str]) -> float:
    if prediction is None:
        return 0.0
    pt = normalize_answer(str(prediction)).split()
    best = 0.0
    for a in aliases:
        gt = normalize_answer(a).split()
        common = sum(min(pt.count(w), gt.count(w)) for w in set(pt) & set(gt))
        if common:
            prec, rec = common / len(pt), common / len(gt)
            best = max(best, 2 * prec * rec / (prec + rec))
    return best


def grade(task: Mem1Task, answers: dict[int, str]) -> dict[str, Any]:
    """`answers` maps 1-based question number -> answer text."""
    n = len(task.subquestions)
    ems = [em(answers.get(i), q.aliases) for i, q in enumerate(task.subquestions, start=1)]
    f1s = [f1(answers.get(i), q.aliases) for i, q in enumerate(task.subquestions, start=1)]
    return {
        "score": sum(ems) / max(n, 1),
        "n_correct": sum(ems),
        "em": ems,
        "f1": sum(f1s) / max(n, 1),
        "n_answered": sum(1 for i in range(1, n + 1) if answers.get(i)),
        "success": n > 0 and all(ems),
    }


def main() -> None:
    """Build the task files: python -m teachclm.tasks.mem1_qa <out_dir>"""
    import sys

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/mem1")
    for source in ("hotpotqa", "nq"):
        eval_qs = load_questions(source, EVAL_SPLIT[source])
        for n in (2, 4, 8, 16):
            save_tasks(build_tasks(source, EVAL_SPLIT[source], n, 100, seed=0, questions=eval_qs),
                       out / f"eval_{source}_n{n}.jsonl")
        # dev HotpotQA is all "hard"; train on hard questions too so train matches eval
        train_qs = load_questions(source, TRAIN_SPLIT[source], levels=("hard",) if source == "hotpotqa" else None)
        for n in (2, 4, 8):
            k = min(500, len(train_qs) // n)
            save_tasks(build_tasks(source, TRAIN_SPLIT[source], n, k, seed=0, questions=train_qs),
                       out / f"train_{source}_n{n}.jsonl")
        print(source, "eval questions:", len(eval_qs), "train questions:", len(train_qs))


if __name__ == "__main__":
    main()
