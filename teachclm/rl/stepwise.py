"""Arm A (CLM recipe) data path: episodes -> SkyRL step-wise GeneratorOutput.

Every LM call becomes its own training sample (prompt ids, generated ids, logprobs), so a later
prompt does not have to extend an earlier one: an agent that deletes or rewrites its own context
trains exactly like one that only appends. SkyRL's step-wise GRPO normalizes each trajectory's
reward within its group (same task) and broadcasts it to all of that trajectory's steps; the
CLM efficiency term is added per step afterwards (`step_bonus`, applied in
`teachclm.rl.stepwise_skyrl.ClmTrainer`).

This module has no SkyRL import, so it is unit tested locally (tests/test_stepwise_output.py).
A *rollout function* produces one `EpisodeResult` per trajectory:

    async def rollout(prompt: list[dict], extras: dict, llm) -> EpisodeResult

where `llm.generate(prompt_ids) -> (response_ids, logprobs, stop_reason)` samples from the
current policy, or returns None when the prompt is longer than the engine accepts.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Sequence

from teachclm.rl.advantage import W_EFF, clm_reward, efficiency_by_group, step_bonus


@dataclass
class StepRecord:
    """One LM call of an episode, in token space."""

    prompt_ids: list[int]
    response_ids: list[int]
    logprobs: list[float]
    edit_only: bool = False  # the turn's only action edited the context file (CLM's m_i[t])


@dataclass
class EpisodeResult:
    steps: list[StepRecord]
    score: float                 # fraction of sub-questions answered correctly, in [0, 1]
    success: bool                # solved the task (gates the efficiency term)
    flops: float = 0.0           # inference FLOPs of the episode (teachclm.metrics.flops)
    no_tool_call: bool = False   # the agent never called a tool
    format_failure: bool = False
    stop_reason: str = "stop"
    info: dict[str, Any] = field(default_factory=dict)
    reward: float | None = None  # set by arm T rollouts (per-edit reward); None -> CLM's outcome reward


def build_stepwise_output(
    episodes: Sequence[EpisodeResult],
    trajectory_ids: Sequence[Any],
    *,
    group_of: Callable[[Any], Hashable] = lambda tid: tid.instance_id,
    w_eff: float = W_EFF,
) -> dict[str, Any]:
    """Flatten episodes into SkyRL's step-wise GeneratorOutput (one row per LM call).

    Rows of one trajectory are contiguous and the last has is_last_step=True. The trajectory
    reward sits on its last row (SkyRL ignores the other rows' rewards in step-wise mode).
    An episode with no steps (crash, prompt too long at turn 1) becomes one masked-out row.
    Extra key `step_bonus`: per-row w_eff * a_eff on edit-only rows, 0 elsewhere.
    """
    if len(episodes) != len(trajectory_ids):
        raise ValueError("one trajectory id per episode")
    groups = [group_of(t) for t in trajectory_ids]
    # arm T: a sample whose reward could not be computed (teacher failure) is left out of the loss,
    # and gets its group's mean reward so it does not shift the group's normalization
    excluded = [bool(e.info.get("exclude")) for e in episodes]
    if any(excluded):
        by_group: dict = defaultdict(list)
        for g, e, x in zip(groups, episodes, excluded):
            if not x and e.reward is not None:
                by_group[g].append(e.reward)
        for g, e, x in zip(groups, episodes, excluded):
            if x:
                vals = by_group.get(g) or [0.0]
                e.reward = sum(vals) / len(vals)
    a_eff = efficiency_by_group(groups, [e.flops for e in episodes], [e.success for e in episodes])

    out: dict[str, list] = {k: [] for k in (
        "prompt_token_ids", "response_ids", "rewards", "loss_masks", "stop_reasons",
        "rollout_logprobs", "is_last_step", "trajectory_ids", "step_bonus")}
    n_rows = n_edit_rows = n_non_prefix = 0
    for ep, tid, a in zip(episodes, trajectory_ids, a_eff):
        reward = ep.reward if ep.reward is not None else clm_reward(
            ep.score, success=ep.success, no_tool_call=ep.no_tool_call, format_failure=ep.format_failure)
        steps = [s for s in ep.steps if s.response_ids]
        if not steps:
            out["prompt_token_ids"].append([0]); out["response_ids"].append([0])
            out["rewards"].append(0.0); out["loss_masks"].append([0])
            out["stop_reasons"].append(ep.stop_reason or "error"); out["rollout_logprobs"].append([0.0])
            out["is_last_step"].append(True); out["trajectory_ids"].append(tid); out["step_bonus"].append(0.0)
            continue
        bonuses = step_bonus(a, [s.edit_only for s in steps], w_eff=w_eff)
        prev: list[int] | None = None
        for k, (s, b) in enumerate(zip(steps, bonuses)):
            last = k == len(steps) - 1
            if len(s.logprobs) != len(s.response_ids):
                raise ValueError(f"step {k}: {len(s.logprobs)} logprobs for {len(s.response_ids)} tokens")
            out["prompt_token_ids"].append(list(s.prompt_ids))
            out["response_ids"].append(list(s.response_ids))
            out["rewards"].append(reward if last else 0.0)
            out["loss_masks"].append([0 if ep.info.get("exclude") else 1] * len(s.response_ids))
            out["stop_reasons"].append(ep.stop_reason if last else "stop")
            out["rollout_logprobs"].append(list(s.logprobs))
            out["is_last_step"].append(last)
            out["trajectory_ids"].append(tid)
            out["step_bonus"].append(b)
            n_rows += 1
            n_edit_rows += s.edit_only
            if prev is not None and list(s.prompt_ids[: len(prev)]) != prev:
                n_non_prefix += 1
            prev = list(s.prompt_ids) + list(s.response_ids)

    n_ep = max(len(episodes), 1)
    out["rollout_metrics"] = {
        "clm/score": sum(e.score for e in episodes) / n_ep,
        "clm/success_rate": sum(e.success for e in episodes) / n_ep,
        "clm/frac_a_eff_nonzero": sum(1 for a in a_eff if a != 0.0) / n_ep,
        "clm/mean_flops": sum(e.flops for e in episodes) / n_ep,
        "clm/steps_per_episode": n_rows / n_ep,
        "clm/frac_edit_steps": n_edit_rows / max(n_rows, 1),
        "clm/frac_non_prefix_steps": n_non_prefix / max(n_rows, 1),
        "clm/no_tool_call_rate": sum(e.no_tool_call for e in episodes) / n_ep,
        "clm/format_failure_rate": sum(e.format_failure for e in episodes) / n_ep,
    }
    armt = [e for e in episodes if e.reward is not None]
    if armt:
        edits = [e for e in armt if e.info.get("is_edit")]
        m = out["rollout_metrics"]
        m["armt/mean_reward"] = sum(e.reward for e in armt) / len(armt)
        m["armt/frac_edit"] = len(edits) / len(armt)
        m["armt/frac_excluded"] = sum(1 for e in armt if e.info.get("exclude")) / len(armt)
        by_g: dict = defaultdict(set)
        for g, e in zip(groups, episodes):
            if e.reward is not None and not e.info.get("exclude"):
                by_g[g].add(round(float(e.reward), 6))
        m["armt/frac_groups_with_signal"] = sum(1 for v in by_g.values() if len(v) > 1) / max(len(by_g), 1)
        for k in ("space", "retention", "faithful"):
            vals = [float(e.info[k]) for e in edits if e.info.get(k) is not None]
            if vals:
                m[f"armt/mean_{k}"] = sum(vals) / len(vals)
        for act in ("search", "answer", "no_tool_call", "format_error"):
            m[f"armt/frac_{act}"] = sum(1 for e in armt if e.info.get("action") == act) / len(armt)
        print("ARMT_METRICS " + " ".join(f"{k}={v:.4f}" for k, v in m.items() if k.startswith("armt/")), flush=True)
    return out
