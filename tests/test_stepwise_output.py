from dataclasses import dataclass

import pytest

from teachclm.rl.advantage import W_EFF
from teachclm.rl.stepwise import EpisodeResult, StepRecord, build_stepwise_output


@dataclass
class Tid:
    instance_id: str
    repetition_id: int


def ep(score, success, flops, edit_flags=(False, True, False)):
    steps = [StepRecord([1, 2, 3 + k], [10 + k, 11], [-0.1, -0.2], edit_only=e) for k, e in enumerate(edit_flags)]
    return EpisodeResult(steps=steps, score=score, success=success, flops=flops)


def test_rows_rewards_and_last_step_flags():
    eps = [ep(1.0, True, 100), ep(1.0, True, 300)]
    tids = [Tid("t", 0), Tid("t", 1)]
    out = build_stepwise_output(eps, tids)
    assert len(out["response_ids"]) == 6
    assert out["is_last_step"] == [False, False, True, False, False, True]
    assert out["rewards"] == [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    assert out["trajectory_ids"] == [tids[0]] * 3 + [tids[1]] * 3
    assert all(m == [1, 1] for m in out["loss_masks"])
    assert out["rollout_logprobs"][0] == [-0.1, -0.2]


def test_step_bonus_on_edit_rows_from_group_efficiency():
    out = build_stepwise_output([ep(1.0, True, 100), ep(1.0, True, 300)], [Tid("t", 0), Tid("t", 1)])
    # mean successful flops = 200: a_eff = +0.5 for the cheap run, -0.5 for the expensive one
    assert out["step_bonus"] == pytest.approx([0, W_EFF * 0.5, 0, 0, -W_EFF * 0.5, 0])
    assert out["rollout_metrics"]["clm/frac_a_eff_nonzero"] == 1.0
    assert out["rollout_metrics"]["clm/frac_edit_steps"] == pytest.approx(1 / 3)


def test_failures_get_no_bonus_and_penalties():
    bad = EpisodeResult(steps=[StepRecord([1], [2], [-1.0])], score=0.0, success=False, flops=5,
                        no_tool_call=True)
    out = build_stepwise_output([ep(1.0, True, 100), bad, ep(1.0, True, 100)],
                                [Tid("t", 0), Tid("t", 1), Tid("t", 2)])
    assert out["rewards"][3] == pytest.approx(-0.3)
    assert out["step_bonus"][3] == 0.0


def test_empty_episode_becomes_masked_placeholder():
    empty = EpisodeResult(steps=[], score=0.0, success=False, stop_reason="error")
    out = build_stepwise_output([empty], [Tid("t", 0)])
    assert out["loss_masks"] == [[0]] and out["is_last_step"] == [True] and out["stop_reasons"] == ["error"]


def test_counts_non_prefix_steps():
    a = StepRecord([1, 2], [3], [-0.1])
    b = StepRecord([1, 2, 3, 4], [5], [-0.1])        # extends prompt + response of a
    c = StepRecord([9, 4], [6], [-0.1], edit_only=True)  # rewritten context
    out = build_stepwise_output([EpisodeResult([a, b, c], 1.0, True, 1.0)], [Tid("t", 0)])
    assert out["rollout_metrics"]["clm/frac_non_prefix_steps"] == pytest.approx(1 / 3)


def test_logprob_length_must_match():
    with pytest.raises(ValueError):
        build_stepwise_output([EpisodeResult([StepRecord([1], [2, 3], [-0.1])], 1.0, True, 1.0)], [Tid("t", 0)])
