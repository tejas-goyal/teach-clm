"""Arm T starting contexts ("snapshots"): the exact state of a CLM episode just before an LM call
made when the context was nearly full.

Collect them with the eval runner on TRAINING tasks (never the eval tasks):

    uv run modal run infra/run_eval.py --config configs/snapshots_mem1.yaml
    uv run python -m teachclm.rl.snapshots build <run_name> data/mem1/snapshots_<name>.jsonl

`collect_episode` is an episode function for infra/run_eval.py: a normal CLM episode (same loop and
settings as the evals) that also returns, in its row, every pre-call state whose prompt was at
least `snapshot_min_tokens` long. "Nearly full" defaults to 3 search results below the limit
(6144 - 3 x 500 = 4644 tokens), the point where the arm T formula's space term starts paying.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from teachclm.agent.loop import episode_settings, eval_episode, run_episode  # noqa: F401
from teachclm.reward.edit_formula import CAP, LIMIT_TOKENS, OBS_TOKENS

DEFAULT_MIN_TOKENS = LIMIT_TOKENS - CAP * OBS_TOKENS  # 4644


async def collect_episode(task, policy: str, *, lm, retriever_url: str, cfg: dict) -> dict:
    """infra/run_eval.py episode function: eval row + `snapshots` (near-full pre-call states)."""
    from teachclm.agent.policies import describe, make_policy

    settings = episode_settings(cfg, task.n)
    min_tokens = int(cfg.get("snapshot_min_tokens", DEFAULT_MIN_TOKENS))
    snaps: list[dict] = []

    def hook(state: dict) -> None:
        if state["prompt_tokens"] >= min_tokens:
            snaps.append(state)

    ep = await run_episode(task, policy, lm=lm, retriever_url=retriever_url, snapshot_hook=hook, **settings)
    row = ep.result()
    # what the model did at each snapshot's call (for analysis; arm T resamples it)
    acts = {c.turn: {"action": c.action, "edit": bool(c.ctx_changed)} for c in ep.calls}
    for s in snaps:
        s["observed"] = acts.get(s["turn"])
    row["snapshots"] = snaps
    row["config"] = {**settings, "temperature": cfg.get("temperature"), "top_p": cfg.get("top_p"),
                     "git_sha": cfg.get("git_sha"), "served_model": cfg.get("served_model"),
                     "snapshot_min_tokens": min_tokens,
                     "policy_settings": describe(make_policy(policy, settings["budget_tokens"],
                                                             settings["reserve_tokens"],
                                                             settings["prompt_addendum"]))}
    return row


def build(run: str, out: str, *, max_per_episode: int = 3, seed: int = 0, refresh: bool = False) -> dict:
    """Snapshots of a collection run -> JSONL rows for arm T (task + state). Keeps at most
    `max_per_episode` per episode (spread over the episode), so long episodes do not dominate."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
    from runs import load  # noqa: PLC0415

    from teachclm.tasks.mem1_qa import load_tasks  # noqa: PLC0415

    root = Path(__file__).resolve().parents[2]
    tasks = {t.id: t for f in (root / "data" / "mem1").glob("train_*.jsonl") for t in load_tasks(f)}
    eval_ids = {t.id for f in (root / "data" / "mem1").glob("eval_*.jsonl") for t in load_tasks(f)}
    rng = random.Random(seed)
    rows, stats = [], defaultdict(int)
    for r in load(run, refresh):
        if r.get("error") or not r.get("snapshots"):
            stats["episodes_without_snapshots"] += 1
            continue
        if r["task_id"] in eval_ids or r["task_id"] not in tasks:
            raise SystemExit(f"{r['task_id']} is not a training task: snapshots must come from train_*.jsonl")
        snaps = sorted(r["snapshots"], key=lambda s: s["turn"])
        if len(snaps) > max_per_episode:
            idx = sorted(rng.sample(range(len(snaps)), max_per_episode))
            snaps = [snaps[i] for i in idx]
        for s in snaps:
            rows.append({"id": f"{r['task_id']}@{s['turn']}", "task": tasks[r["task_id"]].to_dict(),
                         "messages": s["messages"], "protect": s["protect"], "answered": s["answered"],
                         "prompt_tokens": s["prompt_tokens"], "observed": s.get("observed"),
                         "episode_score": r.get("score")})
            stats["snapshots"] += 1
            stats["observed_edit"] += bool((s.get("observed") or {}).get("edit"))
        stats["episodes"] += 1
    rng.shuffle(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = dict(stats)
    print(json.dumps(stats))
    return stats


def load_snapshots(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("run")
    b.add_argument("out")
    b.add_argument("--max-per-episode", type=int, default=3)
    b.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    build(a.run, a.out, max_per_episode=a.max_per_episode, refresh=a.refresh)
