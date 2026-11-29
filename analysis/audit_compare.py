"""Which edit grader agrees best with the hand labels? Tejas's formula vs the DeepSeek teacher vs the checker.

    uv run python analysis/audit_compare.py gate-8k analysis/out/gate-8k_audit.csv

Reads the hand-labelled audit sheet (column "YOUR_LABEL (-1/0/1)": -1 harmful, 0 neutral, +1 good
compaction), finds each row's edit in the run, scores it with the formula
(teachclm.reward.edit_formula; token counts from the model's tokenizer), and compares four graders
against the hand labels:

    checker  -1/0/+1         (teachclm.metrics.edits.oracle_label)
    teacher  -2..+2          (DeepSeek V4.1 Flash, from the teacher sheet)
    formula  space x retention x faithfulness
    retention  the formula's retention part alone (does it catch lost facts?)

The graders use different scales, so the comparison is by ranking: AUROC for picking out the
harmful edits (lower grade = more harmful), AUROC for picking out the good ones, and Spearman
correlation with the hand label. 0.5 AUROC = chance, 1.0 = perfect.
`--pseudo teacher` uses the teacher's labels in place of hand labels (to test the script).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runs import load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LABEL_COL = "YOUR_LABEL (-1/0/1)"


def auroc(pos: list[float], neg: list[float]) -> float:
    """P(a positive scores higher than a negative), ties count half."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return cov / (va * vb) ** 0.5 if va and vb else float("nan")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("audit_csv")
    ap.add_argument("--pseudo", choices=["teacher", "checker"], default=None)
    a = ap.parse_args(argv)

    from teachclm.agent.policies import INSTANCE_TEMPLATE, make_policy
    from teachclm.reward.edit_formula import edit_score
    from teachclm.rl.qwen_chat import load_tokenizer
    from teachclm.tasks.mem1_qa import load_tasks

    tok = load_tokenizer()
    tasks = {t.id: t for f in glob.glob(str(ROOT / "data/mem1/*.jsonl")) if "snapshots_" not in f for t in load_tasks(f)}
    sys_tokens = len(tok.encode(make_policy("clm", 8192, 2048).system_prompt()))
    meta = {}
    for line in open(ROOT / "analysis/out" / f"{a.run}_edits.jsonl", encoding="utf-8"):
        d = json.loads(line)
        meta[d["id"]] = d
    edits = {}
    for r in load(a.run):
        if r.get("policy") == "clm" and not r.get("error"):
            for e in r.get("edits") or []:
                edits[(r["task_id"], e["turn"])] = e

    rows = list(csv.DictReader(open(a.audit_csv, encoding="utf-8-sig")))
    to_int = {"harmful": -1, "neutral": 0, "good": 1}
    data = []
    for row in rows:
        m = meta[int(row["id"])]
        if a.pseudo == "teacher":
            hand = m["teacher"]["label"]
        elif a.pseudo == "checker":
            hand = m["oracle"]
        else:
            if not row[LABEL_COL].strip():
                continue
            hand = int(row[LABEL_COL])
        if hand is None:
            continue
        e, t = edits[(m["task_id"], m["turn"])], tasks[m["task_id"]]
        pre = sys_tokens + len(tok.encode(INSTANCE_TEMPLATE.replace("{{task}}", t.instruction().strip())))
        fs = edit_score(e["before"], e["after"], t, {int(k): v for k, v in (e.get("answered") or {}).items()},
                        tokens_before=pre + len(tok.encode(e["before"])), tokens_after=pre + len(tok.encode(e["after"])))
        data.append({"hand": hand, "checker": to_int.get(row["checker"], m["oracle"]),
                     "teacher": m["teacher"]["score"], "formula": fs.score, "retention": fs.retention,
                     "faithful": fs.faithful, "space": fs.space})
    if not data:
        raise SystemExit("no labelled rows yet: fill the YOUR_LABEL column (or pass --pseudo teacher to test)")

    hand = [d["hand"] for d in data]
    print(f"{len(data)} labelled edits: {sum(h == -1 for h in hand)} harmful, {sum(h == 0 for h in hand)} neutral, "
          f"{sum(h == 1 for h in hand)} good" + (f"  [PSEUDO labels = {a.pseudo}]" if a.pseudo else ""))
    print(f"\n{'grader':<11}{'AUROC harmful':>15}{'AUROC good':>12}{'Spearman':>10}   (n with a grade)")
    for g in ("checker", "teacher", "formula", "retention"):
        sub = [d for d in data if d[g] is not None]
        harm = [-d[g] for d in sub if d["hand"] == -1]
        rest = [-d[g] for d in sub if d["hand"] != -1]
        good = [d[g] for d in sub if d["hand"] == 1]
        notg = [d[g] for d in sub if d["hand"] != 1]
        rho = spearman([float(d[g]) for d in sub], [float(d["hand"]) for d in sub])
        print(f"{g:<11}{auroc(harm, rest):>15.2f}{auroc(good, notg):>12.2f}{rho:>10.2f}   ({len(sub)})")
    unf = [d for d in data if d["faithful"] == 0]
    print(f"\nformula faithfulness = 0 on {len(unf)} edits; hand labels of those: "
          f"{ {h: sum(d['hand'] == h for d in unf) for h in (-1, 0, 1)} }")
    for lab, name in ((-1, "harmful"), (0, "neutral"), (1, "good")):
        sub = [d for d in data if d["hand"] == lab]
        if sub:
            mean = lambda k: sum(d[k] for d in sub) / len(sub)  # noqa: E731
            print(f"hand {name:<8} n={len(sub):<3} formula {mean('formula'):.2f}  retention {mean('retention'):.2f}  "
                  f"space {mean('space'):.2f}  teacher {sum(d['teacher'] or 0 for d in sub) / len(sub):+.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
