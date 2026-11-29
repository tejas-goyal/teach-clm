import pytest

from teachclm.rl.advantage import (
    W_EFF,
    clm_reward,
    efficiency_advantage,
    efficiency_by_group,
    step_bonus,
)


def test_clm_reward_penalties_only_on_failures():
    assert clm_reward(1.0, success=True, no_tool_call=True, format_failure=True) == 1.0
    assert clm_reward(0.5, success=False, no_tool_call=False, format_failure=False) == 0.5
    assert clm_reward(0.0, success=False, no_tool_call=True, format_failure=False) == pytest.approx(-0.3)
    assert clm_reward(0.0, success=False, no_tool_call=False, format_failure=True) == pytest.approx(-0.2)
    assert clm_reward(0.25, success=False, no_tool_call=True, format_failure=True) == pytest.approx(-0.25)


def test_a_eff_rewards_cheaper_successes():
    a = efficiency_advantage([100, 300, 50], [True, True, False])
    mean = 200
    assert a == pytest.approx([(mean - 100) / mean, (mean - 300) / mean, 0.0])


def test_a_eff_needs_two_successes():
    assert efficiency_advantage([100, 300, 50], [True, False, False]) == [0.0, 0.0, 0.0]
    assert efficiency_advantage([], []) == []


def test_a_eff_is_clipped():
    a = efficiency_advantage([1, 1, 1, 1000], [True, True, True, True])
    assert max(a) <= 1.0 and min(a) == -1.0


def test_groups_are_independent():
    ids = ["t1", "t2", "t1", "t2", "t2"]
    flops = [100, 10, 300, 10, 10]
    succ = [True, True, True, False, False]
    out = efficiency_by_group(ids, flops, succ)
    assert out[0] == pytest.approx(0.5) and out[2] == pytest.approx(-0.5)
    assert out[1] == out[3] == out[4] == 0.0  # t2 has only one success


def test_step_bonus_only_on_edit_steps():
    assert step_bonus(0.4, [False, True, True, False]) == [0.0, W_EFF * 0.4, W_EFF * 0.4, 0.0]
    assert step_bonus(0.4, [True], w_eff=1.0) == [0.4]
