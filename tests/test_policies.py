from clm_harness.context_utils.context_string import parse_back, render_editable
from clm_harness.utils.finish_policy import FINISH_INSTRUCTIONS

from teachclm.agent.policies import (
    BASELINE_GOAL, CLM_MAX_RETRY_ON_LIMIT, CLM_PERSISTENT_NUDGE_RATIO, CLM_SYSTEM_TEMPLATE, make_policy,
)


def test_clm_system_prompt_is_the_papers_exactly():
    pol = make_policy("clm", 8192)
    expected = (CLM_SYSTEM_TEMPLATE.replace("{{context_budget}}", "6144 tokens")
                .replace("{{finish_instructions}}", FINISH_INSTRUCTIONS))
    assert pol.system_prompt() == expected
    b = pol.budget
    assert b.strict_target == 6144 and b.max_num_retry_on_limit == CLM_MAX_RETRY_ON_LIMIT == 6
    assert b.persistent_nudge_ratio == CLM_PERSISTENT_NUDGE_RATIO == 0.9


def test_baseline_prompt_drops_only_the_context_file_protocol():
    p = make_policy("full", 8192).system_prompt()
    assert "## Managing your context" not in p and "LIVE_CTX_MAIN" not in p
    assert "Goal: maximize task success" in p and "6144 tokens" in p and FINISH_INSTRUCTIONS in p
    assert p.startswith(CLM_SYSTEM_TEMPLATE.split("## Managing your context")[0])
    assert make_policy("full", 8192).budget.max_num_retry_on_limit == 0


def test_context_string_round_trip():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "T"},
            {"role": "assistant", "content": "thinking", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]},
            {"role": "tool", "tool_call_id": "c", "content": "file.txt"},
            {"role": "assistant", "content": "done"}]
    text = render_editable(msgs, protect=2)
    assert "[[CTX_TURN 1 role=assistant]]" in text and "[[CTX_TURN 2 role=tool]]" in text
    back = parse_back(text, msgs[:2])
    assert back[:2] == msgs[:2]
    assert [m["role"] for m in back[2:]] == ["assistant", "user", "assistant"]  # tool folds to user
    assert "file.txt" in back[3]["content"] and 'bash {"command": "ls"}' in back[2]["content"]
    # deleting a turn's text drops the turn
    edited = text.replace("file.txt", "")
    assert len(parse_back(edited, msgs[:2])) == 3  # tool turn emptied, assistants merged
