"""Our way of running the paper's loop: replay of the recorded M2 runs, and what we changed in it."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from clm_contextbench import ClmStream
from clm_harness.clm_agent.harness import ClmAgent

from teachclm.agent.episode import Agent, StreamAgent, preview_edit
from teachclm.agent.replay import Recording, ReplayLM, ReplaySandbox, differences
from teachclm.metrics.edits import read_run
from teachclm.tasks.contextbench import load_task, run_task

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "third_party" / "ContextBench" / "tasks"
TRIALS = sorted(p.parent for p in (ROOT / "runs" / "m2").glob("*/*/agent")) if TASKS.is_dir() else []
needs_recordings = pytest.mark.skipif(not TRIALS, reason="runs/m2 or third_party/ContextBench is not on this machine")
trial_ids = [f"{t.parent.name}/{t.name}" for t in TRIALS]

# What an edit preview cannot know (it has no trial, call index or server token count).
NOT_IN_A_PREVIEW = ("trial", "call", "tokens_sent", "budget_used")


def record_of(edit) -> dict:
    return {k: v for k, v in edit.to_json().items() if k not in NOT_IN_A_PREVIEW}


# ------------------------------------------------------- what we changed

def test_agent_changes_only_the_model_call():
    # `_abc_impl` is bookkeeping Python adds to every subclass of an abstract class.
    own = lambda cls: {name for name in vars(cls) if not name.startswith("__")} - {"_abc_impl"}
    assert own(Agent) == {"lm", "_query_with_retry"}
    assert own(StreamAgent) == set()
    assert Agent.run is ClmAgent.run and Agent.setup is ClmAgent.setup
    assert StreamAgent.run is ClmStream.run
    assert StreamAgent._is_successful_submit is ClmStream._is_successful_submit
    # ClmStream's own wrapper around the model call still runs first, then ours, then upstream's.
    order = [c for c in StreamAgent.__mro__ if "_query_with_retry" in vars(c)]
    assert order == [ClmStream, Agent, ClmAgent]


def test_model_call_is_upstreams_unless_replaced(tmp_path, monkeypatch):
    async def upstream(self, model, messages):
        return "upstream"

    async def ours(model, messages):
        return "ours"

    monkeypatch.setattr(ClmAgent, "_query_with_retry", upstream)
    agent = Agent(logs_dir=tmp_path, model_name="openai/x", context_budget_tokens=4096, cost_metric="usd")
    assert asyncio.run(agent._query_with_retry("openai/x", [])) == "upstream"
    agent.lm = ours
    assert asyncio.run(agent._query_with_retry("openai/x", [])) == "ours"


# ------------------------------------------------------------------ replay

@needs_recordings
@pytest.mark.parametrize("trial", TRIALS, ids=trial_ids)
def test_replay_rebuilds_every_context_of_the_recorded_run(trial, tmp_path):
    """Recorded replies and command outputs in; the loop must send the same context on every call,
    end in the same context, count the same things, and earn the same grade as the Harbor run."""
    task = load_task(TASKS / trial.name)
    recording = Recording.load(trial / "agent")
    sandbox = ReplaySandbox(recording, task.workdir, task.env)

    reward = asyncio.run(run_task(task, tmp_path / trial.name, sandbox,
                                  model="openai/qwen35-9b", lm=ReplayLM(recording)))

    assert differences(trial / "agent", tmp_path / trial.name / "agent") == []
    assert reward == json.loads((trial / "verifier" / "reward.json").read_text())
    assert sandbox._next == len(recording.steps)      # every recorded command was asked for


@needs_recordings
@pytest.mark.parametrize("trial", TRIALS, ids=trial_ids)
def test_edit_preview_matches_the_edit_and_leaves_no_trace(trial, tmp_path):
    """Before each recorded edit is applied, preview it twice. Both previews must equal the record
    the extractor made from the saved run, and the run must then continue exactly as recorded."""
    task = load_task(TASKS / trial.name)
    recording = Recording.load(trial / "agent")
    sandbox = ReplaySandbox(recording, task.workdir, task.env)
    expected = {e.call: record_of(e) for e in read_run(trial / "agent")[0]}
    seen: dict[int, list[dict]] = {}
    holder = {}

    async def preview_twice(call, messages, reply):
        if call in expected:
            sent = recording.usage[call]["prompt_tokens"]
            seen[call] = [record_of(await preview_edit(holder["agent"], messages, reply, sandbox, sent))
                          for _ in range(2)]

    async def run():
        from teachclm.agent.episode import run_episode
        from teachclm.tasks.contextbench import make_agent, prepare
        holder["agent"] = make_agent(tmp_path / "agent", model="openai/qwen35-9b",
                                     lm=ReplayLM(recording, before_reply=preview_twice))
        await prepare(task, sandbox)
        await run_episode(holder["agent"], task.instruction, sandbox)

    asyncio.run(run())

    assert seen.keys() == expected.keys()
    assert all(previews == [expected[call]] * 2 for call, previews in seen.items())
    assert differences(trial / "agent", tmp_path / "agent") == []


@needs_recordings
def test_replay_sandbox_refuses_what_the_recording_does_not_cover():
    recording = Recording.load(TRIALS[0] / "agent")
    sandbox = ReplaySandbox(recording)

    with pytest.raises(AssertionError, match="no recording covers"):
        asyncio.run(sandbox.exec("curl http://example.com"))
    with pytest.raises(AssertionError, match="different command than recorded"):
        asyncio.run(sandbox.exec('cd "$(cat /tmp/.bash_ctx_state/cwd)" 2>/dev/null || true\nrm -rf /\n'))


@needs_recordings
def test_differences_reports_the_first_context_that_differs(tmp_path):
    trial = TRIALS[0]
    task = load_task(TASKS / trial.name)
    recording = Recording.load(trial / "agent")
    recording.steps[3].output += "\nan extra line the recording does not have"
    asyncio.run(run_task(task, tmp_path / "run", ReplaySandbox(recording, task.workdir, task.env),
                         model="openai/qwen35-9b", lm=ReplayLM(recording)))

    problems = differences(trial / "agent", tmp_path / "run" / "agent")
    assert problems and problems[0].startswith(f"context {recording.steps[3].call + 1} differs")
