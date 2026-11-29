import asyncio

from teachclm.agent.baselines import (
    MEM1_PROMPT_TEMPLATE,
    PINNED,
    SUMMARY_HEADER,
    Mem1State,
    mem1_close_tag,
    mem1_messages,
    mem1_next,
    mem1_parse_action,
    mem1_prompt,
    mem1_stop,
    summarize,
    truncate,
    turn_groups,
)


def count(messages):
    """Toy token counter: one token per character of content."""
    return sum(len(m.get("content") or "") for m in messages)


def turn(i, obs_len=100):
    return [
        {"role": "assistant", "content": f"a{i}", "tool_calls": [{"id": f"c{i}", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": f"c{i}", "content": "x" * obs_len},
    ]


def episode(n_turns, obs_len=100):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    for i in range(n_turns):
        msgs += turn(i, obs_len)
    return msgs


def test_turn_groups_keep_calls_with_results():
    groups = turn_groups(episode(3))
    assert len(groups) == 3
    assert all(g[0]["role"] == "assistant" and g[1]["role"] == "tool" for g in groups)


def test_truncate_drops_oldest_whole_turns_and_keeps_pinned():
    msgs = episode(5)  # 7 + 5 * 102 chars
    out = truncate(msgs, cap=250, count=count)
    assert out[:PINNED] == msgs[:PINNED]
    assert count(out) <= 250
    assert out[-2:] == msgs[-2:]  # newest turn kept
    assert out[PINNED]["role"] == "assistant"  # cut at a turn boundary
    assert [m["content"] for m in out if m["role"] == "assistant"] == ["a3", "a4"]


def test_truncate_noop_when_under_cap_and_keeps_newest_turn_always():
    msgs = episode(2)
    assert truncate(msgs, cap=10_000, count=count) == msgs
    big = episode(3, obs_len=1000)
    out = truncate(big, cap=50, count=count)
    assert out == big[:PINNED] + big[-2:]


def fake_lm(calls):
    def lm(request):
        calls.append(request)
        return "Questions: q1 ANSWERED", 123, 45
    return lm


def test_summarize_only_past_threshold():
    calls = []
    msgs = episode(2)
    res = _summ(msgs, cap=10_000, count=count, lm=fake_lm(calls))
    assert not res.triggered and res.messages == msgs and calls == []


def test_summarize_replaces_old_turns_keeps_recent_and_bills_tokens():
    calls = []
    msgs = episode(6)
    res = _summ(msgs, cap=600, count=count, lm=fake_lm(calls), ratio=0.9, keep_recent=2)
    assert res.triggered
    assert res.messages[:PINNED] == msgs[:PINNED]
    assert res.messages[PINNED]["content"].startswith(SUMMARY_HEADER)
    assert res.messages[PINNED + 1:] == msgs[-4:]  # last two turns untouched
    assert (res.aux_prefill_tokens, res.aux_gen_tokens) == (123, 45)
    transcript = calls[0][1]["content"]
    assert "a0" in transcript and "a3" in transcript and "a4" not in transcript and "task" in transcript


def test_summarize_folds_previous_summary_into_new_one():
    calls = []
    first = _summ(episode(6), cap=600, count=count, lm=fake_lm(calls)).messages
    grown = first + turn(6) + turn(7) + turn(8)
    second = _summ(grown, cap=600, count=count, lm=fake_lm(calls))
    assert second.triggered
    assert sum(1 for m in second.messages if SUMMARY_HEADER in (m.get("content") or "")) == 1
    assert SUMMARY_HEADER in calls[1][1]["content"]  # the old summary was part of what got summarized


def test_mem1_prompt_matches_template():
    p = mem1_prompt(["who wrote Dune", "capital of France?"])
    assert p == MEM1_PROMPT_TEMPLATE.format(questions="who wrote Dune?; capital of France?")
    assert p.startswith("You will answer multiple complex questions")


def test_mem1_keeps_only_prompt_last_response_and_newest_info():
    s = Mem1State(prompt=mem1_prompt(["q1", "q2"]), max_turns=4)
    assert mem1_messages(s) == [{"role": "user", "content": s.prompt}]

    r1 = "<think>need q1</think><search>q1</search>"
    s = mem1_next(s, r1, [{"title": "T1", "text": "fact one"}])
    r2 = "<think>q1 = fact one</think><search>q2</search>"
    s = mem1_next(s, r2, [{"title": "T2", "text": "fact two"}])

    msgs = mem1_messages(s)
    assert len(msgs) == 2 and msgs[1]["role"] == "assistant"
    kept = msgs[1]["content"]
    assert kept.startswith(r2) and "Doc 1(Title: T2) fact two" in kept
    assert r1 not in kept and "fact one\n" not in kept.replace("q1 = fact one", "")
    # only the latest hint survives: after 2 of 4 turns, 2 are left (MEM1: max - turn - 1)
    assert "[HINT]You have 2 turns left.[/HINT]" in kept
    assert "[HINT]You have 3 turns left.[/HINT]" not in kept
    assert s.history == [r1, r2]

    s = mem1_next(s, "<think>q2?</think><search>q2 again</search>", [{"title": "T3", "text": "f3"}])
    assert "[HINT]You have 1 turn left. You must answer the question now.[/HINT]" in mem1_messages(s)[1]["content"]
    assert s.last_turn


def test_mem1_actions_stops_and_close_tag():
    assert mem1_parse_action("<think>x</think><search> dune author </search>") == ("search", "dune author")
    assert mem1_parse_action("<think>x</think><answer> Herbert; Paris </answer>") == ("answer", ["Herbert", "Paris"])
    assert mem1_parse_action("<think>no action</think>") is None
    assert mem1_close_tag("<think>x</think><search>q", "</search>") == "<think>x</think><search>q</search>"
    assert mem1_close_tag("done", None) == "done"
    s = Mem1State(prompt="p", max_turns=2)
    assert mem1_stop(s) == ["</search>", "</answer>"]
    assert mem1_stop(Mem1State(prompt="p", max_turns=2, turn=1)) == ["</answer>"]


def _summ(*args, **kw):
    return asyncio.run(summarize(*args, **kw))


def test_summarize_with_async_lm_and_empty_summary():
    async def alm(request):
        return "", 50, 0
    msgs = episode(6)
    res = _summ(msgs, cap=600, count=count, lm=alm)
    assert not res.triggered and res.messages == msgs and res.aux_prefill_tokens == 50
