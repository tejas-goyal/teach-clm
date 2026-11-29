"""Edit extraction: unit tests on hand-built contexts, and a backtest over the saved M2 runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from clm_harness.context_utils.context_string import parse_back, render_editable
from clm_harness.utils.tokens import count_tokens

from teachclm.metrics.edits import (
    check_against_harness, context_text, find_runs, make_edit, read_run, sent_tokens,
)

BLOCK = "\n".join(f"K{i:05d} = value-{i}" for i in range(100))
MARKER = "[batch offloaded]"


def bash(command: str, call_id: str = "c1") -> dict:
    return {"role": "assistant", "content": "", "reasoning_content": "thinking",
            "tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": "bash", "arguments": json.dumps({"command": command})}}]}


def tool(content: str, call_id: str = "c1") -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def context() -> list[dict]:
    """System, task, a big batch, one ordinary bash turn, then the next task message."""
    return [
        {"role": "system", "content": "You manage your own context."},
        {"role": "user", "content": "Task: answer lookups."},
        {"role": "user", "content": f"=== batch ===\n{BLOCK}"},
        bash("cat notes.txt", "c0"),
        tool("note A\n\n(exit_code=0)", "c0"),
        {"role": "user", "content": "next op"},
    ]


def harness_apply(messages: list[dict], edit) -> list[dict]:
    """What the harness does with an edit: render the file, let `edit` change it, parse it back."""
    return parse_back(edit(render_editable(messages, 2)), messages[:2])


def receipt(before: list[dict], after: list[dict]) -> str:
    return (f"READY\n\n(exit_code=0)\n[context: ~500/30720 tokens]\n[LIVE_CTX_MAIN.txt: edit applied — "
            f"context ~{count_tokens(before)[0]}->{count_tokens(after)[0]} tokens, {len(after)} turns]")


# ----------------------------------------------------------------- make_edit

def test_applied_edit_reports_what_changed():
    before = context()
    after = harness_apply(before, lambda text: text.replace(BLOCK, MARKER))
    edit = make_edit(before, [bash("python3 edit.py"), tool(receipt(before, after))], after)

    assert edit.outcome == "applied"
    assert edit.removed == [BLOCK]
    assert edit.added == [MARKER]
    assert edit.tokens_after < edit.tokens_before and not edit.grew and edit.compression > 1
    assert not edit.trivial
    assert edit.command == "python3 edit.py" and edit.reasoning == "thinking"
    assert edit.had_output
    assert edit.budget_used == round(edit.tokens_before / 30720, 3)
    assert "before" not in edit.to_json() and edit.to_json()["compression"] == edit.compression


def test_budget_share_uses_the_server_count_when_given():
    before = context()
    after = harness_apply(before, lambda text: text.replace(BLOCK, MARKER))
    edit = make_edit(before, [bash("python3 edit.py"), tool(receipt(before, after))], after, tokens_sent=9216)
    edit.labels["teacher"] = -1

    assert (edit.tokens_sent, edit.budget, edit.budget_used) == (9216, 30720, 0.3)
    assert edit.to_json()["labels"] == {"teacher": -1}


def test_changes_keeps_the_unchanged_text_around_the_edit():
    before = context()
    after = harness_apply(before, lambda text: text.replace(BLOCK, MARKER))
    changes = make_edit(before, [bash("python3 edit.py"), tool("\n\n(exit_code=0)")], after).changes()

    assert [op for op, _, _ in changes] == ["equal", "replace", "equal"]
    assert changes[0][1] == ["[[CTX_TURN role=user]]", "=== batch ==="]
    assert changes[1] == ("replace", BLOCK.splitlines(), [MARKER])


def test_turns_the_model_left_alone_are_not_in_the_diff():
    """Deleting the first turn renumbers the rest, and the harness flattens the tool-call turns and
    merges the tool result with the next user message. None of that is the model's change."""
    before = context()

    def drop_first_turn(text: str) -> str:
        return text[text.index("[[CTX_TURN 2 "):]

    after = harness_apply(before, drop_first_turn)
    edit = make_edit(before, [bash("python3 drop.py"), tool("\n\n(exit_code=0)")], after)

    assert len(edit.removed) == 1 and BLOCK in edit.removed[0]
    assert edit.added == []
    assert "note A" not in edit.removed[0] and "cat notes.txt" not in edit.removed[0]
    assert (edit.turns_before, edit.turns_after) == (3, 2)
    assert not edit.had_output


def test_small_change_is_trivial():
    before = context()
    after = harness_apply(before, lambda text: text.replace("note A", "note B"))
    edit = make_edit(before, [bash("sed -i s/A/B/ f"), tool("\n\n(exit_code=0)")], after)

    assert edit.outcome == "applied" and edit.trivial
    assert edit.removed == ["note A"] and edit.added == ["note B"]


@pytest.mark.parametrize("note, outcome", [
    ("[LIVE_CTX_MAIN.txt: edit REJECTED — it GREW context ~900->1400 tokens, so it was NOT applied]", "rejected"),
    ("[LIVE_CTX_MAIN.txt: NO change — your edit matched nothing, so context is still ~900 tokens.]", "no_change"),
])
def test_edit_that_was_not_applied(note, outcome):
    edit = make_edit(context(), [bash("python3 edit.py"), tool(f"\n\n(exit_code=0)\n{note}")], None)

    assert edit.outcome == outcome
    assert edit.removed == [] and edit.added == []
    assert edit.tokens_after == edit.tokens_before and not edit.trivial


# ------------------------------------------------------------------ read_run

def write_run(agent_dir: Path, snapshots: list[list[dict]], timing: list[dict], usage: dict) -> None:
    (agent_dir / "context_snapshots").mkdir(parents=True)
    for k, messages in enumerate(snapshots):
        kind = "final" if k == len(snapshots) - 1 else "agent"
        (agent_dir / "context_snapshots" / f"turn-{k:04d}.json").write_text(
            json.dumps({"step": k, "kind": kind, "messages": messages}))
    (agent_dir / "timing.json").write_text(json.dumps(timing))
    (agent_dir / "usage.json").write_text(json.dumps(usage))


@pytest.fixture
def run(tmp_path):
    """Three LM calls: an ordinary command, an applied edit, then a look at the file that changes nothing."""
    snap0 = context()[:3]
    snap1 = snap0 + [bash("ls", "c0"), tool("files\n\n(exit_code=0)", "c0")]
    after = harness_apply(snap1, lambda text: text.replace(BLOCK, MARKER))
    snap2 = after + [bash("python3 edit.py", "c1"), tool(receipt(snap1, after), "c1"),
                     {"role": "user", "content": "next op"}]
    final = snap2 + [bash("cat /tmp/.live_ctx/LIVE_CTX_MAIN.txt", "c2"),
                     tool("...\n\n(exit_code=0)\n[LIVE_CTX_MAIN.txt: NO change — your edit matched nothing]", "c2")]
    timing = [
        {"step": 1, "llm_s": 1.0, "ctx_touched": False, "ctx_synced": False},
        {"step": 2, "llm_s": 1.0, "ctx_touched": True, "ctx_synced": True},
        {"iter": 2, "free_ctx_turn": True},
        {"step": 2, "llm_s": 1.0, "ctx_touched": True, "ctx_synced": False},
    ]
    agent_dir = tmp_path / "trial-a" / "agent"
    write_run(agent_dir, [snap0, snap1, snap2, final], timing,
              {"n_ctx_syncs": 1, "n_ctx_syncs_real": 1, "n_ctx_rejected": 0})
    agent = [{"source": "agent", "metrics": {"prompt_tokens": n}} for n in (1000, 9216, 1200)]
    (agent_dir / "trajectory.ctx.json").write_text(json.dumps(
        {"segments": [{"steps": [agent[0], {"source": "user"}, agent[1]]}, {"steps": [agent[2]]}]}))
    return agent_dir, snap1, after


def test_read_run_finds_the_edit_and_cuts_the_reply_off(run):
    agent_dir, snap1, after = run
    edits, rewrites = read_run(agent_dir)

    assert rewrites == []
    assert [(e.call, e.outcome, e.trial) for e in edits] == [(1, "applied", "trial-a"), (2, "no_change", "trial-a")]
    assert edits[0].before == snap1 and edits[0].after == after
    assert edits[0].removed == [BLOCK] and edits[0].command == "python3 edit.py"
    assert sent_tokens(agent_dir) == [1000, 9216, 1200]
    assert (edits[0].tokens_sent, edits[0].budget_used) == (9216, 0.3)
    assert check_against_harness(agent_dir, edits) == []
    assert find_runs(agent_dir.parent.parent) == [agent_dir]


def test_check_against_harness_reports_a_wrong_count(run):
    agent_dir, _, _ = run
    (agent_dir / "usage.json").write_text(json.dumps({"n_ctx_syncs": 2}))
    assert check_against_harness(agent_dir, read_run(agent_dir)[0]) == ["n_ctx_syncs: extracted 1, harness logged 2"]


def test_harness_rollback_is_not_an_edit(tmp_path):
    snap0 = context()
    snap1 = snap0[:3] + [{"role": "user", "content": "[earlier turns were dropped to fit the budget]"}]
    agent_dir = tmp_path / "trial-b" / "agent"
    write_run(agent_dir, [snap0, snap1, snap1], [{"step": 1, "llm_s": 1.0}, {"step": 2, "llm_s": 1.0}], {})

    assert read_run(agent_dir) == ([], [0])
    assert sent_tokens(agent_dir) is None


def test_read_run_refuses_snapshots_that_do_not_line_up(tmp_path):
    agent_dir = tmp_path / "trial-c" / "agent"
    write_run(agent_dir, [context()] * 5, [{"step": 1, "llm_s": 1.0}], {})
    with pytest.raises(ValueError, match="5 snapshots for 1 timed LM calls"):
        read_run(agent_dir)


# ------------------------------------------------------------------ backtest

M2 = Path(__file__).resolve().parents[1] / "runs" / "m2"
M2_RUNS = find_runs(M2) if M2.is_dir() else []
needs_m2 = pytest.mark.skipif(not M2_RUNS, reason="runs/m2 is not on this machine")


@needs_m2
@pytest.mark.parametrize("agent_dir", M2_RUNS, ids=lambda p: f"{p.parent.parent.name}/{p.parent.name}")
def test_backtest_on_saved_runs(agent_dir):
    edits, rewrites = read_run(agent_dir)
    applied = [e for e in edits if e.outcome == "applied"]

    # Edit counts and post-edit token counts equal what the harness logged during the run.
    assert check_against_harness(agent_dir, edits) == []
    assert rewrites == []

    for e in applied:
        # "after" is exactly the harness's parsed context: a second round trip leaves it unchanged,
        # which fails if the edit turn or its tool result were left inside it.
        assert parse_back(render_editable(e.after, 2), e.after[:2]) == e.after
        # Every reported span exists on the side it is reported for.
        before_text = context_text(parse_back(render_editable(e.before, 2), e.before[:2]))
        after_text = context_text(e.after)
        assert all(span in before_text for span in e.removed)
        assert all(span in after_text for span in e.added)

    # Between edits the context only grows, so each "after" must open the context at the next edit,
    # and the last one must open the final context the harness saved.
    final = json.loads((agent_dir / "trajectory.json").read_text())
    later = [e.before for e in applied[1:]] + [final]
    for e, nxt in zip(applied, later):
        assert json.loads(json.dumps(nxt[:len(e.after)])) == e.after


@needs_m2
def test_backtest_known_edit():
    """The first call of the kv-store run: 100 key-value pairs go to disk, a marker stays."""
    agent_dir = M2 / "slice1" / "kv-store-R1000-seed42" / "agent"
    if not agent_dir.is_dir():
        pytest.skip("that trial is not on this machine")
    edit = read_run(agent_dir)[0][0]

    assert (edit.call, edit.outcome) == (0, "applied")
    assert (edit.tokens_before, edit.tokens_after) == (7853, 2958)
    assert (edit.tokens_sent, edit.budget, edit.budget_used) == (9424, 30720, 0.307)
    assert edit.added == ["[batch 0000 offloaded]"]
    assert len(edit.removed) == 1 and edit.removed[0].startswith("<<<SET-BATCH 0000")
    assert "/tmp/ctx_offload" in edit.command
