"""Compare trained checkpoints with the zero-shot policies of the M5 grid, on the same tasks.

    uv run python analysis/compare.py gate-8k arm-a-run1-step20 arm-a-run1-step25 --out analysis/figures/arm_a_vs_grid.png

Rows: each policy of the grid run (zero-shot) and each checkpoint run (its CLM rows, labelled by run
name). Per N: mean score with 95% bootstrap CI, success rate, edit rate, TFLOPs, and for checkpoint
runs the paired difference vs zero-shot CLM on the tasks both have (bootstrap over tasks).
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runs import ci, load  # noqa: E402


def by_cell(rows: list[dict], label: str | None = None) -> dict[tuple, dict[tuple, dict]]:
    out: dict[tuple, dict[tuple, dict]] = defaultdict(dict)
    for r in rows:
        if r.get("error"):
            continue
        name = label or r["policy"]
        out[(name, r["n"])][(r["file"], r["task_id"])] = r
    return out


def paired(a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float, int]:
    keys = sorted(set(a) & set(b))
    if not keys:
        return float("nan"), float("nan"), float("nan"), 0
    d = [b[k]["score"] - a[k]["score"] for k in keys]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n_boot))
    return sum(d) / len(d), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1], len(keys)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("ckpts", nargs="*")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cells = by_cell(load(a.grid, a.refresh))
    for run in a.ckpts:
        cells.update(by_cell([r for r in load(run, a.refresh) if r.get("policy") == "clm"], label=run))
    names = sorted({k[0] for k in cells}, key=lambda s: (s in a.ckpts, s))
    ns = sorted({k[1] for k in cells})
    print(f"{'policy':<22}{'N':>3}{'eps':>5}  {'score [95% CI]':<22}{'succ':>6}{'edit%':>7}{'TFLOPs':>8}  vs zero-shot CLM (paired)")
    for n in ns:
        base = cells.get(("clm", n), {})
        for name in names:
            c = cells.get((name, n))
            if not c:
                continue
            rs = list(c.values())
            m, lo, hi = ci([r["score"] for r in rs])
            succ = sum(r.get("success") or 0 for r in rs) / len(rs)
            edit = 100 * sum(1 for r in rs if (r.get("n_edits") or 0) > 0) / len(rs)
            tf = sum((r.get("cache_aware_flops") or 0) for r in rs) / len(rs) / 1e12
            extra = ""
            if name in a.ckpts:
                d, dlo, dhi, k = paired(base, c)
                extra = f"{d:+.3f} [{dlo:+.3f}, {dhi:+.3f}] on {k}"
            print(f"{name:<22}{n:>3}{len(rs):>5}  {m:.3f} [{lo:.3f}, {hi:.3f}]  {succ:>6.2f}{edit:>6.0f}%{tf:>8.0f}  {extra}")
        print()
    if a.out:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(ns), figsize=(4.4 * len(ns), 3.8), squeeze=False)
        for ax, n in zip(axes[0], ns):
            for name in names:
                c = cells.get((name, n))
                if not c:
                    continue
                rs = list(c.values())
                m, lo, hi = ci([r["score"] for r in rs])
                tf = sum((r.get("cache_aware_flops") or 0) for r in rs) / len(rs) / 1e12
                label = name if name not in a.ckpts else "CLM + arm A, " + name.rsplit("-", 1)[-1]
                ax.errorbar([tf], [m], yerr=[[m - lo], [hi - m]], fmt="s" if name in a.ckpts else "o",
                            capsize=3, label=label)
            ax.set_title(f"N = {n} questions")
            ax.set_xlabel("inference TFLOPs per episode")
            ax.set_ylabel("fraction of questions correct")
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.out, dpi=160)
        print("wrote", a.out)


if __name__ == "__main__":
    main(sys.argv[1:])
