"""Agent-loop tests with a scripted fake model and real bash sandboxes (Linux only:
run with `uv run modal run infra/run_tests.py`)."""

import asyncio
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="real bash sandboxes; run via infra/run_tests.py")

from teachclm.agent.lm import Generation  # noqa: E402
from teachclm.agent.loop import run_episode  # noqa: E402
from teachclm.agent.policies import CLM_SYSTEM_TEMPLATE  # noqa: E402
from teachclm.rl.qwen_chat import load_tokenizer  # noqa: E402
from teachclm.tasks.mem1_qa import Mem1Task, SubQuestion  # noqa: E402

TOK = load_tokenizer()


def tool_call(cmd: str) -> str:
    return f"ok\n\n<tool_call>\n<function=bash>\n<parameter=command>\n{cmd}\n</parameter>\n</function>\n</tool_call>"


class ScriptedLM:
    tokenizer = TOK

    def __init__(self, commands, cut_off=()):
        self.commands = list(commands)
        self.cut_off = set(cut_off)  # indices of replies that hit the token limit
        self.prompts = []

    async def generate(self, prompt_ids, *, max_tokens, stop=None):
        i = len(self.prompts)
        self.prompts.append(list(prompt_ids))
        text = tool_call(self.commands.pop(0)) if self.commands else "I am done."
        return Generation(text=text, n_tokens=len(TOK(text, add_special_tokens=False)["input_ids"]),
                          stop_reason="length" if i in self.cut_off else "stop")


def task(n=2):
    return Mem1Task("t1", "nq", "test", n, [SubQuestion(f"q{i}", f"Question {i}?", [f"Answer {i}"]) for i in range(n)])


# prints ~200 tokens of markers; the edit collapses them (CLM's edit gate: edits must shrink the context)
LONG = "python3 -c \"print(('hello-marker ' * 40 + chr(10)) * 4)\""
EDIT = ("python3 -c \"import re;p='/tmp/.live_ctx/LIVE_CTX_MAIN.txt';s=open(p).read();"
        "s=re.sub(r'(hello-marker )+', '[gone] ', s);open(p,'w').write(s)\"")
SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def run(policy, commands, cut_off=(), **kw):
    lm = ScriptedLM(commands, cut_off)
    kw.setdefault("budget_tokens", 8192)
    ep = asyncio.run(run_episode(task(), policy, lm=lm, retriever_url="http://unused", flops_model_key="9b", **kw))
    return ep, lm


def test_clm_episode_edit_answer_submit():
    ep, lm = run("clm", [LONG, EDIT, 'answer 1 "Answer 0"', SUBMIT])
    assert ep.stop_reason == "submitted"
    assert [c.action for c in ep.calls] == ["command", "command", "command", "done"]
    edit_call = ep.calls[1]
    assert edit_call.ctx_changed and edit_call.edit_only and not ep.calls[0].edit_only
    assert ep.counters["free_turns"] == 1 and ep.counters["steps"] == 2
    assert len(ep.edits) == 1
    assert "hello-marker hello-marker" in ep.edits[0]["before"]
    assert "hello-marker hello-marker" not in ep.edits[0]["after"]
    assert "[gone]" in ep.edits[0]["after"]
    assert ep.answers == {1: "Answer 0"}
    assert ep.grade["score"] == 0.5 and not ep.grade["success"]
    assert ep.flops["cache_aware_flops"] > 0 and ep.flops["n_reprefill_turns"] >= 1  # the edit re-prefills
    first = TOK.decode(lm.prompts[0])
    assert "## Managing your context" in first and "6144 tokens" in first  # strict target = 8192 - 2048
    assert CLM_SYSTEM_TEMPLATE.splitlines()[0] in first
    # the next prompt no longer contains the edited-away tool output (the edit command itself,
    # which names the string it replaces, is still there as the edit turn)
    nxt = TOK.decode(lm.prompts[2])
    assert "hello-marker hello-marker" not in nxt and "[gone]" in nxt


def test_full_policy_prompt_and_no_readout():
    ep, lm = run("full", ["echo hi", 'answer 2 "Answer 1"', SUBMIT])
    first = TOK.decode(lm.prompts[0])
    assert "## Managing your context" not in first and "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in first
    assert "[context:" not in TOK.decode(lm.prompts[1])
    assert ep.stop_reason == "submitted" and ep.answers == {2: "Answer 1"} and ep.grade["score"] == 0.5


def test_path_mapping_and_tools_in_sandbox():
    ep, lm = run("clm", ["ls /tmp/.live_ctx && pwd && touch /tmp/scratch && ls /tmp", "answer 7 x", SUBMIT])
    out = TOK.decode(lm.prompts[1])
    assert "LIVE_CTX_MAIN.txt" in out and "/app" in out and "scratch" in out
    assert "there are only 2 questions" in TOK.decode(lm.prompts[2])


def test_truncate_keeps_context_under_budget():
    big = "python3 -c \"print('word ' * 1500)\""
    ep, lm = run("truncate", [big, big, big, big, SUBMIT], budget_tokens=4096, reserve_tokens=512)
    lengths = [len(p) for p in lm.prompts]
    assert max(lengths) < 4096 + 600, lengths  # rendered-template overhead on top of the counted budget
    assert ep.stop_reason == "submitted"


def test_full_hits_budget_and_stops():
    big = "python3 -c \"print('word ' * 1500)\""
    ep, lm = run("full", [big] * 10, budget_tokens=4096, reserve_tokens=512)
    assert ep.stop_reason == "context_budget"
    assert any("FINAL turn" in TOK.decode(p) for p in lm.prompts)


def test_no_tool_call_counts_a_step():
    ep, lm = run("clm", [], max_steps=2)
    assert [c.action for c in ep.calls] == ["no_tool_call", "no_tool_call"]
    assert ep.stop_reason == "max_steps"


def test_cut_off_reply_is_never_executed():
    ep, lm = run("clm", ["touch /tmp/.live_ctx/SHOULD_NOT_EXIST", "ls /tmp/.live_ctx", SUBMIT], cut_off={0})
    assert ep.calls[0].action == "format_error" and ep.calls[0].stop_reason == "length"
    assert "SHOULD_NOT_EXIST" not in TOK.decode(lm.prompts[2]).split("role=")[-1]
    assert ep.stop_reason == "submitted" and ep.counters["n_length_stops"] == 1


def test_baseline_never_touches_context_file():
    ep, lm = run("full", [LONG, EDIT, SUBMIT])
    assert not ep.calls[0].ctx_changed and ep.edits == []


def test_edit_matching_on_a_path_applies():
    show = "pwd; python3 -c \"print('pad ' * 300)\""
    drop = ("python3 -c \"import re;p='/tmp/.live_ctx/LIVE_CTX_MAIN.txt';s=open(p).read();"
            "s=s.replace('/app','');s=re.sub(r'(pad )+','',s);open(p,'w').write(s)\"")
    ep, lm = run("clm", [show, drop, SUBMIT])
    assert ep.calls[1].ctx_changed, ep.counters
    assert "/app" in ep.edits[0]["before"]
    assert ep.edits[0]["after"].count("/app") < ep.edits[0]["before"].count("/app")
    assert "/var/tmp" not in "".join(TOK.decode(p) for p in lm.prompts)  # real paths never reach the model


def test_summarize_policy_summarizes_and_bills():
    big = "python3 -c \"print('word ' * 900)\""
    ep, lm = run("summarize", [big] * 6 + [SUBMIT], budget_tokens=4096, reserve_tokens=512)
    assert ep.n_aux_calls >= 1 and ep.aux_prefill_tokens > 0
    assert any("[Summary of earlier work" in TOK.decode(p) for p in lm.prompts)


def test_command_that_closes_pipes_and_sleeps_times_out():
    ep, lm = run("full", ["exec >&- 2>&-; sleep 600", SUBMIT], command_timeout=3)
    assert "timed out" in TOK.decode(lm.prompts[1]) and ep.stop_reason == "submitted"


def test_background_job_does_not_stretch_the_command():
    import time
    t0 = time.time()
    ep, lm = run("full", ["sleep 300 & echo started", SUBMIT], command_timeout=60)
    assert time.time() - t0 < 30 and ep.calls[0].return_code == 0


def test_unedited_mirror_with_mapped_paths_is_not_an_edit():
    ep, lm = run("clm", ["ls -a /tmp /tmp/.bash_ctx_state; echo /tmp/.live_ctx/x /app/y /episode/z", "echo hi", SUBMIT])
    assert not any(c.ctx_changed for c in ep.calls) and ep.edits == []


def test_key_is_redacted():
    import os
    os.environ["TEACHCLM_API_KEY"] = "sekrit-key-123"
    try:
        ep, lm = run("full", ['cat "$TEACHCLM_KEY_FILE"', SUBMIT])
    finally:
        del os.environ["TEACHCLM_API_KEY"]
    assert "sekrit-key-123" not in TOK.decode(lm.prompts[1]) and "[REDACTED]" in TOK.decode(lm.prompts[1])


def test_episodes_have_private_tmp():
    import asyncio as aio
    from teachclm.agent.sandbox import LocalSandbox
    a, b = LocalSandbox(), LocalSandbox()
    try:
        aio.run(a.exec("echo secret > /tmp/note"))
        res = aio.run(b.exec("cat /tmp/note; ls /tmp"))
        assert "secret" not in res.stdout and "No such file" in res.stderr
        assert "/var/tmp" not in aio.run(a.exec("pwd; echo $HOME $TMPDIR; which search")).stdout
    finally:
        a.cleanup()
        b.cleanup()
