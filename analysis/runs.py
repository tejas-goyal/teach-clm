"""Analyse eval runs written by infra/run_eval.py (the `teachclm-runs` volume).

    uv run python analysis/runs.py table gate-8k            # per-cell table with 95% bootstrap CIs
    uv run python analysis/runs.py gate gate-8k             # the context-limit rule (PLAN_YASH.md)
    uv run python analysis/runs.py plot m5-grid --out analysis/figures/m5.png

Runs are downloaded once into analysis/.runs/<run_name> (git-ignored). Rows are de-duplicated
per (policy, task file, task id): a success over an error, else the last one written.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

CACHE = Path(__file__).parent / ".runs"


def fetch(run: str, refresh: bool = False) -> Path:
    dst = CACHE / run
    if refresh or not dst.exists():
        dst.mkdir(parents=True, exist_ok=True)
        import os

        subprocess.run(["uvx", "modal", "volume", "get", "--force", "teachclm-runs", run, str(CACHE)],
                       check=True, capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return dst


def load(run: str, refresh: bool = False) -> list[dict]:
    best: dict[tuple, dict] = {}
    for f in sorted(fetch(run, refresh).rglob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (d.get("policy"), d.get("file"), d.get("task_id"))
            if key not in best or not d.get("error") or best[key].get("error"):
                best[key] = d
    return list(best.values())


def ci(values: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    if not values:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n_boot))
    return sum(values) / len(values), means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def cells(rows: list[dict], by=("policy", "n")) -> dict[tuple, list[dict]]:
    out = defaultdict(list)
    for r in rows:
        if not r.get("error"):
            out[tuple(r.get(k) for k in by)].append(r)
    return out


def table(rows: list[dict], by=("policy", "n")) -> str:
    lines = [f"{'cell':<26}{'eps':>5}{'err':>5}  {'score [95% CI]':<22}{'success':>8}{'edit%':>7}{'edits':>6}"
             f"{'TFLOPs':>9}{'maxctx':>8}  stops"]
    errs = defaultdict(int)
    for r in rows:
        if r.get("error"):
            errs[tuple(r.get(k) for k in by)] += 1
    for key, rs in sorted(cells(rows, by).items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        m, lo, hi = ci([r["score"] for r in rs])
        stops = defaultdict(int)
        for r in rs:
            stops[r.get("stop_reason")] += 1
        mean = lambda k: sum((r.get(k) or 0) for r in rs) / len(rs)
        lines.append(
            f"{' / '.join(map(str, key)):<26}{len(rs):>5}{errs[key]:>5}  {m:.3f} [{lo:.3f}, {hi:.3f}]   "
            f"{mean('success'):>8.2f}{100 * sum(1 for r in rs if (r.get('n_edits') or 0) > 0) / len(rs):>6.0f}%"
            f"{mean('n_edits'):>6.2f}{mean('cache_aware_flops') / 1e12:>9.1f}{mean('max_context_tokens'):>8.0f}  "
            + ", ".join(f"{k}:{v}" for k, v in sorted(stops.items())))
    return "\n".join(lines)


def gate(rows: list[dict]) -> dict:
    """PLAN_YASH.md rule: >=50% of CLM episodes at N=4 edit, and Full drops >=10 points N=2 -> N=8."""
    c = cells(rows)
    clm4 = c.get(("clm", 4), [])
    edit_rate = sum(1 for r in clm4 if (r.get("n_edits") or 0) > 0) / max(len(clm4), 1)
    full = {n: sum(r["score"] for r in c.get(("full", n), [])) / max(len(c.get(("full", n), [])), 1) for n in (2, 8)}
    drop = 100 * (full[2] - full[8])
    return {"clm_n4_episodes": len(clm4), "clm_n4_edit_rate": round(edit_rate, 3),
            "full_n2": round(full[2], 3), "full_n8": round(full[8], 3), "full_drop_points": round(drop, 1),
            "pass": edit_rate >= 0.5 and drop >= 10}


def plot(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = cells(rows)
    ns = sorted({k[1] for k in c})
    policies = sorted({k[0] for k in c})
    fig, axes = plt.subplots(1, len(ns), figsize=(4.2 * len(ns), 3.6), squeeze=False)
    for ax, n in zip(axes[0], ns):
        for p in policies:
            rs = c.get((p, n))
            if not rs:
                continue
            m, lo, hi = ci([r["score"] for r in rs])
            fl = sum((r.get("cache_aware_flops") or 0) for r in rs) / len(rs) / 1e12
            ax.errorbar([fl], [m], yerr=[[m - lo], [hi - m]], fmt="o", capsize=3, label=p)
        ax.set_title(f"N = {n} questions")
        ax.set_xlabel("inference TFLOPs per episode")
        ax.set_ylabel("fraction of questions correct")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print("wrote", out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "gate", "plot"])
    ap.add_argument("run")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--by", default="policy,n")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = load(a.run, a.refresh)
    if a.cmd == "table":
        print(table(rows, tuple(a.by.split(","))))
    elif a.cmd == "gate":
        print(table(rows))
        print(json.dumps(gate(rows), indent=2))
    else:
        plot(rows, Path(a.out or f"analysis/figures/{a.run}.png"))


if __name__ == "__main__":
    main(sys.argv[1:])
