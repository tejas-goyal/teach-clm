"""Sahil's compact-early prompt as a CLM prompt add-on, and arm T's "half" space rule."""
from pathlib import Path

import pytest

from teachclm.agent.loop import episode_settings
from teachclm.agent.policies import make_policy
from teachclm.teacher.mem1 import OBSERVATION_TOKENS, WALL_TOKENS, space_for

ADDENDUM = (Path(__file__).resolve().parents[1] / "configs" / "prompts" / "compact_early.md").read_text(encoding="utf-8")


def test_addendum_goes_at_the_end_of_the_context_section():
    plain = make_policy("clm", 8192).system_prompt()
    with_it = make_policy("clm", 8192, prompt_addendum=ADDENDUM).system_prompt()
    assert "Compact early, not at the limit." not in plain
    i = with_it.index("Compact early, not at the limit.")
    assert with_it.index("## Managing your context") < with_it.index("**Be generous in the summary**") < i
    assert with_it.index("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT") > i       # finish instructions stay last
    assert "cat > /tmp/.live_ctx/LIVE_CTX_MAIN.txt <<'EOF'" in with_it      # the example survives intact
    # removing the add-on gives back the paper's prompt exactly
    end = with_it.index("\n", with_it.index("Do not compact again")) + 2
    assert with_it[:i] + with_it[end:] == plain


def test_no_addendum_is_the_paper_prompt():
    assert make_policy("clm", 8192, prompt_addendum="").system_prompt() == make_policy("clm", 8192).system_prompt()


def test_addendum_is_clm_only():
    with pytest.raises(ValueError):
        make_policy("summarize", 8192, prompt_addendum=ADDENDUM)


def test_settings_carry_the_addendum():
    s = episode_settings({"context_budget_tokens": 8192, "prompt_addendum": ADDENDUM}, 4)
    assert s["prompt_addendum"] == ADDENDUM
    assert episode_settings({"context_budget_tokens": 8192}, 4)["prompt_addendum"] == ""


def test_half_space_rule():
    half = WALL_TOKENS // 2
    # not past half: never due
    assert space_for(half, 500, "half") == 0.0
    # past half, compacted to plenty of room: full credit (the comfort rule gives 0 here: room was already >= 2)
    assert space_for(half + 300, 1500, "half") == 1.0
    assert space_for(half + 300, 1500, "comfort") == 0.0
    # past half but bought less than one search of room
    assert space_for(5000, 5000 - OBSERVATION_TOKENS // 2, "half") == 0.0
    # near the wall, bought one search but not comfortable room
    assert space_for(6000, 6000 - OBSERVATION_TOKENS - 10, "half") == 0.5
    # the comfort rule (main arm T run) is unchanged
    assert space_for(5900, 2000, "comfort") == 1.0
    with pytest.raises(ValueError):
        space_for(5000, 1000, "other")
