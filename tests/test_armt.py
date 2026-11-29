"""Arm T pieces: the per-edit formula (local), and snapshot -> one sampled edit -> reward
(Linux only, real bash sandboxes: `uv run modal run infra/run_tests.py`)."""

import asyncio
import sys

import pytest

from teachclm.reward.edit_formula import (
    edit_score,
    faithfulness_score,
    retention_score,
    space_score,
)
from teachclm.rl.stepwise import EpisodeResult, StepRecord, build_stepwise_output
from teachclm.tasks.mem1_qa import Mem1Task, SubQuestion

FACT = "Jane Doe served as a probation officer from 1988 to 1996 in Ohio."


def qa_task():
    return Mem1Task("t9", "hotpotqa", "train", 2, [
        SubQuestion("a", "When did Jane Doe work as a probation officer?", ["1988-96", "1988 to 1996"],
                    [{"title": "Jane Doe", "sentence": FACT}]),
        SubQuestion("b", "Which river runs through Springfield town?", ["Kettle River"], []),
    ])


# ----------------------------------------------------------------------------- space

def test_space_pays_only_near_the_limit():
    assert space_score(5644, 1144) == pytest.approx(2 / 3)        # 1 search of room -> capped 3
    assert space_score(2000, 1000) == 0.0                         # plenty of room already
    assert space_score(6144, 1000) == 1.0                         # from no room to full headroom
    assert space_score(5000, 5600) < 0                            # the edit grew the context
    assert -1.0 <= space_score(1000, 9000) <= 1.0


# ----------------------------------------------------------------------------- retention

def test_retention_keeps_answer_string_or_fact():
    t = qa_task()
    before = f"Doc 1(Title: Jane Doe) {FACT}\nDoc 2 filler text about other things."
    assert retention_score(before, "notes: Q1 answer is 1988 to 1996", t, {})[0] == 1.0   # extract-then-delete
    assert retention_score(before, "notes: Q1 see doc 68543", t, {})[0] == 0.0           # evidence gone
    assert retention_score(before, f"kept: {FACT}", t, {})[0] == 1.0                       # fact kept verbatim
    assert retention_score(before, "nothing", t, {1: "1988-96"})[0] == 1.0                # Q1 answered correctly
    assert retention_score("unrelated text", "", t, {})[0] == 1.0                         # nothing needed was there


# ----------------------------------------------------------------------------- faithfulness

def test_faithfulness_flags_invented_names_and_numbers():
    t = qa_task()
    before = f"Doc 1(Title: Jane Doe) {FACT}"
    assert faithfulness_score(before, before + "\nNote: Jane Doe was an officer in Ohio from 1988.", t)[0] == 1
    ok, bad = faithfulness_score(before, before + "\nNote: Jane Doe later moved to Venezuela in 2004.", t)
    assert ok == 0 and "Venezuela" in bad and "2004" in bad
    # a capitalized word starting a sentence or line is not treated as a name
    assert faithfulness_score(before, before + "\nActually the officer years are known. Verify later.", t)[0] == 1
    # names from the questions themselves are allowed
    assert faithfulness_score(before, before + "\nStill need the river through Springfield.", t)[0] == 1


def test_edit_score_multiplies_parts():
    t = qa_task()
    before = f"Doc 1(Title: Jane Doe) {FACT}\n" + "filler " * 300
    good = edit_score(before, "Q1: Jane Doe probation officer 1988 to 1996", t, {}, tokens_before=5644, tokens_after=1144)
    wipe = edit_score(before, "", t, {}, tokens_before=5644, tokens_after=1144)
    lazy = edit_score(before, "Q1: see doc 68543", t, {}, tokens_before=5644, tokens_after=1144)
    assert good.score == pytest.approx(2 / 3) and good.retention == 1.0 and good.faithful == 1
    assert wipe.score == 0.0 and lazy.score == 0.0
    early = edit_score(before, "Q1: Jane Doe probation officer 1988 to 1996", t, {}, tokens_before=2000, tokens_after=900)
    assert early.score == 0.0  # plenty of room: no credit


# ----------------------------------------------------------------------------- training rows

def test_armt_reward_overrides_outcome_reward():
    class Tid:
        def __init__(self, i):
            self.instance_id = i

    eps = [EpisodeResult(steps=[StepRecord([1, 2], [3], [0.0], edit_only=True)], score=0.4, success=False, reward=0.4,
                         info={"is_edit": True, "space": 0.5, "retention": 0.8, "faithful": 1, "action": "edit"}),
           EpisodeResult(steps=[StepRecord([1, 2], [4], [0.0])], score=0.0, success=False, reward=0.0,
                         no_tool_call=True, info={"action": "search"})]
    out = build_stepwise_output(eps, [Tid("s1"), Tid("s1")], w_eff=0.0)
    assert out["rewards"] == [0.4, 0.0]  # no no-tool-call penalty, no outcome reward
    assert out["is_last_step"] == [True, True] and out["step_bonus"] == [0.0, 0.0]
    m = out["rollout_metrics"]
    assert m["armt/mean_reward"] == pytest.approx(0.2) and m["armt/frac_edit"] == 0.5
    assert m["armt/mean_retention"] == pytest.approx(0.8) and m["armt/frac_search"] == 0.5


# ----------------------------------------------------------------------------- snapshot -> edit (Linux)

linux = pytest.mark.skipif(sys.platform != "linux", reason="real bash sandboxes; run via infra/run_tests.py")


@linux
def test_snapshot_then_one_sampled_edit_is_scored():
    from test_loop import EDIT, LONG, TOK, ScriptedLM, task

    from teachclm.agent.loop import episode_settings, run_episode
    from teachclm.rl.edit_rollout import edit_sample

    snaps = []
    asyncio.run(run_episode(task(), "clm", lm=ScriptedLM([LONG, LONG, "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]),
                            retriever_url="http://unused", budget_tokens=8192, snapshot_hook=snaps.append))
    assert len(snaps) == 3 and snaps[2]["prompt_tokens"] > snaps[0]["prompt_tokens"]
    snap = {"id": "t1@3", "task": task().to_dict(), "messages": snaps[2]["messages"], "protect": snaps[2]["protect"],
            "answered": snaps[2]["answered"]}
    settings = episode_settings({"context_budget_tokens": 8192}, 2)

    seen = {}

    def reward(before, after, t, answered, tb, ta):
        seen.update(before=before, after=after, tb=tb, ta=ta)
        return 0.7, {"space": 0.7, "retention": 1.0, "faithful": 1}

    res = asyncio.run(edit_sample(snap, ScriptedLM([EDIT]), settings=settings, reward=reward))
    assert res["is_edit"] and res["action"] == "edit" and res["reward"] == 0.7
    assert "hello-marker hello-marker" in seen["before"] and "hello-marker hello-marker" not in seen["after"]
    assert seen["ta"] < seen["tb"] == len(res["prompt_ids"])

    # the default reward (formula) runs on a real edit without errors
    res = asyncio.run(edit_sample(snap, ScriptedLM([EDIT]), settings=settings))
    assert res["is_edit"] and 0.0 <= res["reward"] <= 1.0 and set(res["info"]) >= {"space", "retention", "faithful"}

    # not an edit -> 0, with the action recorded; the snapshot's state is untouched
    for cmd, act in (('answer 1 "Answer 0"', "answer"), ("search \"x\"", "search")):
        res = asyncio.run(edit_sample(snap, ScriptedLM([cmd]), settings=settings, reward=reward))
        assert not res["is_edit"] and res["reward"] == 0.0 and res["action"] == act
    res = asyncio.run(edit_sample(snap, ScriptedLM([]), settings=settings, reward=reward))
    assert res["action"] == "no_tool_call" and res["reward"] == 0.0

    # with the compact notice, the prompt ends with the harness's urgent nudge
    lm = ScriptedLM([EDIT])
    res = asyncio.run(edit_sample(snap, lm, settings=settings, reward=reward, compact_notice=True))
    assert res.get("notice") and res["is_edit"]
    assert "Compact your context THIS TURN" in TOK.decode(lm.prompts[0])
    res = asyncio.run(edit_sample(snap, ScriptedLM([EDIT]), settings=settings, reward=reward))
    assert not res.get("notice")
    assert "hello-marker hello-marker" in str(snap["messages"])


def test_teacher_failure_is_left_out_not_scored_zero():
    class Tid:
        def __init__(self, i):
            self.instance_id = i

    mk = lambda r, info: EpisodeResult(steps=[StepRecord([1], [2, 3], [0.0, 0.0], edit_only=True)], score=r or 0.0,
                                       success=False, reward=r, info={"is_edit": True, "action": "edit", **info})
    eps = [mk(0.8, {}), mk(0.2, {}), mk(0.0, {"exclude": True, "reward_error": "Timeout"})]
    out = build_stepwise_output(eps, [Tid("s"), Tid("s"), Tid("s")], w_eff=0.0)
    assert out["rewards"][2] == pytest.approx(0.5)          # the group mean: does not move the baseline
    assert out["loss_masks"][2] == [0, 0] and out["loss_masks"][0] == [1, 1]
    assert out["rollout_metrics"]["armt/frac_excluded"] == pytest.approx(1 / 3)
