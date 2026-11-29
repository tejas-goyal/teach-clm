"""Advantage pieces for the RL arms. Pure functions, unit tested in tests/test_advantage.py.

Arm A, the CLM recipe (clm/clm_rl/README.md in facebookresearch/context-language-models):

    A[i, t] = r_i + w_eff * a_eff_i * m_i[t]

- r_i: the trajectory's group-normalized GRPO reward, broadcast to every step (SkyRL's
  step-wise GRPO does this part).
- a_eff_i = clip((mean_flops - flops_i) / mean_flops, -1, 1), the mean taken over the group's
  *successful* trajectories; 0 for failed trajectories and for groups with fewer than two
  successes. Cheaper successful runs get a bonus, costlier ones a penalty.
- m_i[t] = 1 only on edit-only turns (the turn's only action edits the context file).
- w_eff = 0.25 (the paper's value; their code defaults to 1.0 when unset, so we set it here).

Reward penalties from the same README: 0.3 for a trajectory with no tool call and 0.2 for a
format failure, applied to failed trajectories only. (The README does not say how they combine
with the reward; we subtract them.)

Tejas: the arm T / O / H functions go below the arm A section.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Sequence

W_EFF = 0.25
NO_TOOL_CALL_PENALTY = 0.3
FORMAT_FAILURE_PENALTY = 0.2
MIN_SUCCESSES = 2


# ------------------------------------------------------------------------------------------
# Arm A: CLM recipe
# ------------------------------------------------------------------------------------------
def clm_reward(score: float, *, success: bool, no_tool_call: bool, format_failure: bool) -> float:
    """Trajectory reward before group normalization: the task score (fraction of sub-questions
    answered correctly), minus CLM's penalties when the trajectory failed."""
    reward = float(score)
    if not success:
        if no_tool_call:
            reward -= NO_TOOL_CALL_PENALTY
        if format_failure:
            reward -= FORMAT_FAILURE_PENALTY
    return reward


def efficiency_advantage(flops: Sequence[float], success: Sequence[bool],
                         min_successes: int = MIN_SUCCESSES) -> list[float]:
    """a_eff for one group of trajectories of the same task."""
    if len(flops) != len(success):
        raise ValueError("flops and success must have the same length")
    ok = [float(f) for f, s in zip(flops, success) if s]
    if len(ok) < min_successes:
        return [0.0] * len(flops)
    mean = sum(ok) / len(ok)
    if mean <= 0:
        return [0.0] * len(flops)
    return [max(-1.0, min(1.0, (mean - float(f)) / mean)) if s else 0.0 for f, s in zip(flops, success)]


def efficiency_by_group(group_ids: Sequence[Hashable], flops: Sequence[float],
                        success: Sequence[bool]) -> list[float]:
    """a_eff for a flat batch: trajectories with the same group id (task) form one group."""
    members: dict[Hashable, list[int]] = defaultdict(list)
    for i, g in enumerate(group_ids):
        members[g].append(i)
    out = [0.0] * len(group_ids)
    for idx in members.values():
        for i, a in zip(idx, efficiency_advantage([flops[i] for i in idx], [success[i] for i in idx])):
            out[i] = a
    return out


def step_bonus(a_eff: float, edit_only: Sequence[bool], w_eff: float = W_EFF) -> list[float]:
    """Per-step addition to the broadcast GRPO advantage: w_eff * a_eff on edit-only steps."""
    return [w_eff * a_eff if e else 0.0 for e in edit_only]
