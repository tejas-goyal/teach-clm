"""Score CLM context edits with the automatic checker and the teacher; write a hand-audit sheet.

    uv run python analysis/teacher_sheet.py gate-8k --audit 100

Reads the CLM episodes of an eval run (analysis/runs.py downloads it), takes every recorded edit,
labels it with the heuristic checker (teachclm.metrics.edits.oracle_label) and the teacher
(teachclm.reward.teacher, DeepSeek V4.1 Flash on SAIL; cached), and writes:
- analysis/out/<run>_edits.jsonl     every edit with both labels
- analysis/out/<run>_audit.csv       a stratified sample for hand labelling (column YOUR_LABEL:
                                     -1 harmful, 0 neutral, +1 good compaction; see the rubric in
                                     teachclm/reward/teacher.py)
and prints agreement between checker and teacher (confusion matrix, precision/recall of "harmful").
After hand labelling: `--score-audit analysis/out/<run>_audit.csv` reports both against your labels.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runs import load  # noqa: E402

from teachclm.metrics.edits import EditRecord, approx_tokens, diff_text, oracle_label  # noqa: E402
from teachclm.reward.teacher import Teacher, mem1_teacher_input  # noqa: E402
from teachclm.tasks.mem1_qa import load_tasks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "out"


def task_index() -> dict:
    idx = {}
    for f in (ROOT / "data" / "mem1").glob("eval_*.jsonl"):
        for t in load_tasks(f):
            idx[t.id] = t
    return idx


def collect(run: str) -> list[dict]:
    tasks = task_index()
    edits = []
    for row in load(run):
        if row.get("policy") != "clm" or row.get("error"):
            continue
        task = tasks.get(row["task_id"])
        for e in row.get("edits") or []:
            edits.append({"task": task, "row": row, "edit": e})
    return edits


async def score_all(items: list[dict], budget: int) -> None:
    teacher = Teacher(concurrency=16, cache_dir=Path(__file__).resolve().parent / ".teacher_cache")
    inputs = [mem1_teacher_input(it["task"], it["edit"], budget) for it in items]
    results = await teacher.score_many(inputs)
    for it, res in zip(items, results):
        it["teacher"] = res
    print("teacher usage:", teacher.usage)


def label_name(x) -> str:
    return {-1: "harmful", 0: "neutral", 1: "good", None: "unparsed"}.get(x, str(x))


def agreement(items: list[dict]) -> None:
    pairs = [(it["oracle"], it["teacher"]["label"]) for it in items]
    print("\nchecker (rows) vs teacher (cols):")
    cols = [-1, 0, 1, None]
    print(f"{'':>10}" + "".join(f"{label_name(c):>10}" for c in cols))
    for r in (-1, 0, 1):
        print(f"{label_name(r):>10}" + "".join(f"{sum(1 for a, b in pairs if a == r and b == c):>10}" for c in cols))
    tp = sum(1 for a, b in pairs if a == -1 and b == -1)
    fp = sum(1 for a, b in pairs if a != -1 and b == -1)
    fn = sum(1 for a, b in pairs if a == -1 and b != -1)
    print(f"teacher vs checker on 'harmful': precision {tp / max(tp + fp, 1):.2f}, recall {tp / max(tp + fn, 1):.2f} "
          f"(checker harmful: {tp + fn}, teacher harmful: {tp + fp})")
    print("sign agreement:", round(sum(1 for a, b in pairs if a == b) / max(len(pairs), 1), 3), "of", len(pairs))
    print("teacher 5-point scores:", dict(sorted(Counter(it["teacher"]["score"] for it in items).items(),
                                                key=lambda kv: (kv[0] is None, kv[0] or 0))))


def write_outputs(run: str, items: list[dict], n_audit: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{run}_edits.jsonl", "w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            e = it["edit"]
            f.write(json.dumps({"id": i, "task_id": it["row"]["task_id"], "turn": e.get("turn"),
                                "episode_score": it["row"]["score"], "oracle": it["oracle"],
                                "oracle_reason": it["oracle_reason"], "teacher": it["teacher"],
                                "tokens_before": approx_tokens(e["before"]), "tokens_after": approx_tokens(e["after"]),
                                "answered": e.get("answered")}, ensure_ascii=False) + "\n")
    # stratified audit sample: every disagreement first, then fill per checker label
    rng = random.Random(0)
    disagree = [i for i, it in enumerate(items) if it["oracle"] != it["teacher"]["label"]]
    agree = [i for i, it in enumerate(items) if it["oracle"] == it["teacher"]["label"]]
    rng.shuffle(disagree)
    rng.shuffle(agree)
    by_label = {lab: [i for i in agree if items[i]["oracle"] == lab] for lab in (-1, 0, 1)}
    pick = disagree[: n_audit // 2]
    while len(pick) < n_audit and any(by_label.values()):
        for lab in (-1, 1, 0):
            if by_label[lab] and len(pick) < n_audit:
                pick.append(by_label[lab].pop())
    rng.shuffle(pick)
    with open(OUT / f"{run}_audit.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "YOUR_LABEL (-1/0/1)", "notes", "questions + gold answers", "answers recorded before edit",
                    "tokens before -> after", "REMOVED by the edit", "ADDED by the edit",
                    "checker", "checker reason", "teacher (-2..2)", "teacher reason"])
        for i in pick:
            it = items[i]
            e, t = it["edit"], it["task"]
            removed, added = diff_text(e["before"], e["after"], max_chars=3000)
            gold = "\n".join(f"Q{k}: {q.question} -> {' | '.join(q.aliases)}" for k, q in enumerate(t.subquestions, 1))
            w.writerow([i, "", "", gold, json.dumps(e.get("answered") or {}),
                        f"{approx_tokens(e['before'])} -> {approx_tokens(e['after'])}", removed, added,
                        label_name(it["oracle"]), it["oracle_reason"], it["teacher"]["score"], it["teacher"]["reason"]])
    print(f"\nwrote {OUT / f'{run}_edits.jsonl'} ({len(items)} edits) and {OUT / f'{run}_audit.csv'} ({len(pick)} rows; "
          f"{min(len(disagree), n_audit // 2)} disagreements)")


def score_audit(path: Path) -> None:
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    lab = [(int(r["YOUR_LABEL (-1/0/1)"]), r) for r in rows if r["YOUR_LABEL (-1/0/1)"].strip()]
    to_int = {"harmful": -1, "neutral": 0, "good": 1}
    for name, get in (("checker", lambda r: to_int.get(r["checker"])),
                      ("teacher", lambda r: (lambda s: None if s in ("", "None") else (int(s) > 0) - (int(s) < 0))(r["teacher (-2..2)"]))):
        pairs = [(h, get(r)) for h, r in lab]
        tp = sum(1 for h, p in pairs if h == -1 and p == -1)
        fp = sum(1 for h, p in pairs if h != -1 and p == -1)
        fn = sum(1 for h, p in pairs if h == -1 and p != -1)
        acc = sum(1 for h, p in pairs if h == p) / max(len(pairs), 1)
        print(f"{name}: agreement with hand labels {acc:.2f} on {len(pairs)}; harmful precision "
              f"{tp / max(tp + fp, 1):.2f}, recall {tp / max(tp + fn, 1):.2f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--audit", type=int, default=100)
    ap.add_argument("--budget", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--score-audit", default=None)
    a = ap.parse_args(argv)
    if a.score_audit:
        score_audit(Path(a.score_audit))
        return
    items = collect(a.run)
    if a.limit:
        items = items[: a.limit]
    print(f"{len(items)} CLM edits in {a.run}")
    for it in items:
        it["oracle"], it["oracle_reason"] = oracle_label(EditRecord(**{k: it["edit"][k] for k in (
            "task_id", "turn", "before", "after")}, answered={int(k): v for k, v in (it["edit"].get("answered") or {}).items()}),
            it["task"])
    asyncio.run(score_all(items, a.budget))
    agreement(items)
    write_outputs(a.run, items, a.audit)


if __name__ == "__main__":
    main(sys.argv[1:])
