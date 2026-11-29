"""Two sets of runs of the same tasks, side by side.

    uv run python -m teachclm.metrics.compare runs/m3/harbor runs/m3/ours
    uv run python -m teachclm.metrics.compare runs/m3/harbor-t0 runs/m3/ours-t0 --lockstep

Runs are grouped by task: a folder named `<task>-r<k>` is repeat k of `<task>`. Sampling is random,
so two sets from the same setup still differ; the table shows each side's mean and range so a gap
can be judged against the spread. `--lockstep` is for pairs run at temperature 0: it reports how
many model calls the two runs made with identical contexts before they first differed.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from clm_harness.agent_trajectory_format.harness_export import read_snapshots

from teachclm.metrics.edits import find_runs
from teachclm.metrics.view import load_trial

METRICS = ("reward", "LM calls", "applied edits", "non-trivial edits", "median compression",
           "median budget at edit", "peak budget", "tokens sent (thousands)")


def measure(agent_dir: Path) -> dict[str, float | None]:
    """The numbers compared, for one run."""
    trial = load_trial(agent_dir)
    applied = [e for e in trial.edits if e.outcome == "applied"]
    real = [e for e in applied if not e.trivial]
    return {
        "reward": trial.result.get("reward"),
        "LM calls": len(trial.sizes),
        "applied edits": len(applied),
        "non-trivial edits": len(real),
        "median compression": statistics.median(e.compression for e in real) if real else None,
        "median budget at edit": statistics.median(e.budget_used for e in real if e.budget_used) if real else None,
        "peak budget": max(trial.sizes) / trial.budget if trial.sizes and trial.budget else None,
        "tokens sent (thousands)": sum(trial.sizes) / 1000,
    }


def task_of(run_name: str) -> str:
    return re.sub(r"-r\d+$", "", run_name)


def by_task(folder: Path | str) -> dict[str, list[dict[str, float | None]]]:
    groups: dict[str, list[dict[str, float | None]]] = defaultdict(list)
    for agent_dir in find_runs(folder):
        groups[task_of(agent_dir.parent.name)].append(measure(agent_dir))
    return dict(groups)


def _cell(runs: list[dict[str, float | None]], metric: str) -> str:
    values = [r[metric] for r in runs if r[metric] is not None]
    if not values:
        return "–"
    mean = statistics.mean(values)
    return f"{mean:.2f}" if min(values) == max(values) else f"{mean:.2f} ({min(values):.2f}–{max(values):.2f})"


def table(a: Path | str, b: Path | str) -> str:
    left, right = by_task(a), by_task(b)
    lines = []
    for task in sorted(left.keys() | right.keys()):
        runs_a, runs_b = left.get(task, []), right.get(task, [])
        lines.append(f"\n{task}   ({len(runs_a)} runs in {Path(a).name}, {len(runs_b)} in {Path(b).name})")
        lines.append(f"  {'':26} {Path(a).name:>26} {Path(b).name:>26}")
        lines += [f"  {metric:26} {_cell(runs_a, metric):>26} {_cell(runs_b, metric):>26}" for metric in METRICS]
    return "\n".join(lines)


def lockstep(agent_a: Path | str, agent_b: Path | str) -> tuple[int, int, int]:
    """(model calls made with identical contexts before the first difference, calls in a, calls in b)."""
    a, b = read_snapshots(agent_a)[:-1], read_snapshots(agent_b)[:-1]
    same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return same, len(a), len(b)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two sets of runs of the same tasks.")
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--lockstep", action="store_true", help="for temperature-0 pairs: calls made in step")
    args = parser.parse_args(argv)
    print(table(args.a, args.b))
    if args.lockstep:
        runs_b = {d.parent.name: d for d in find_runs(args.b)}
        print()
        for agent_a in find_runs(args.a):
            name = agent_a.parent.name
            if name in runs_b:
                same, n_a, n_b = lockstep(agent_a, runs_b[name])
                rewards = [json.loads((d.parent / "verifier" / "reward.json").read_text()).get("reward")
                           for d in (agent_a, runs_b[name])]
                print(f"{name}: identical contexts for the first {same} model calls "
                      f"({n_a} calls in {args.a.name}, {n_b} in {args.b.name}; rewards {rewards[0]} and {rewards[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
