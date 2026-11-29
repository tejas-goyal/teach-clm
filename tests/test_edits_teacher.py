import asyncio
import os

import pytest

from teachclm.metrics.edits import EditRecord, diff_text, material, oracle_label
from teachclm.reward.teacher import (
    Teacher, TeacherInput, build_messages, label, mem1_gold_lines, parse_score,
)
from teachclm.tasks.mem1_qa import Mem1Task, SubQuestion, instruction

LIVE = os.environ.get("TEACHCLM_LIVE") == "1"

EVIDENCE = "Linda Davis is an American country music singer who recorded Does He Love You with Reba McEntire."
FILLER = "\n".join(f"Doc {i}(Title: Unrelated {i}) " + "lorem ipsum dolor sit amet " * 12 for i in range(12))


def task():
    return Mem1Task("t", "nq", "test", 2, [
        SubQuestion("a", "Who sings Does He Love You with Reba?", ["Linda Davis"],
                    [{"title": "Linda Davis", "sentence": EVIDENCE}]),
        SubQuestion("b", "Is Paris the capital of France?", ["yes"]),
    ])


def ctx(*parts):
    return "\n\n".join(f"[[CTX_TURN {i} role=user]]\n{p}" for i, p in enumerate(parts, start=1))


def test_material_skips_generic_answers():
    assert material(task(), 2) == []                      # "yes" is too generic to match
    assert "linda davis" in material(task(), 1)


def test_oracle_harmful_when_unanswered_evidence_lost():
    before = ctx(f"Doc 1(Title: Linda Davis) {EVIDENCE}", FILLER)
    after = ctx(FILLER)
    assert oracle_label(EditRecord("t", 3, before, after), task())[0] == -1


def test_oracle_not_harmful_if_answered_or_kept_in_notes():
    before = ctx(f"Doc 1(Title: Linda Davis) {EVIDENCE}", FILLER)
    # question 1 already answered: dropping its evidence (and the filler) is a clean compaction
    assert oracle_label(EditRecord("t", 3, before, ctx("done with Q1"), answered={1: "Linda Davis"}), task())[0] == 1
    noted = ctx("NOTES: Q1 answer = Linda Davis (from Linda Davis article)")
    assert oracle_label(EditRecord("t", 3, before, noted), task())[0] == 1


def test_oracle_neutral_for_small_edits():
    before = ctx(f"Doc 1(Title: Linda Davis) {EVIDENCE}", "a short note")
    after = ctx(f"Doc 1(Title: Linda Davis) {EVIDENCE}")
    assert oracle_label(EditRecord("t", 3, before, after), task())[0] == 0


def test_diff_text():
    removed, added = diff_text("a\nb\nc", "a\nB\nc")
    assert removed == "b" and added == "B"


def test_parse_score_and_label():
    assert parse_score('thinking... {"score": -2, "reason": "lost Q1"}') == (-2, "lost Q1")
    assert parse_score('{"score": 7}')[0] is None
    assert parse_score("no json")[0] is None
    assert [label(s) for s in (-2, -1, 0, 1, 2, None)] == [-1, -1, 0, 1, 1, None]


def test_prompt_contains_gold_and_diff():
    t = task()
    inp = TeacherInput(instruction(t), mem1_gold_lines(t), {}, ctx(EVIDENCE, "old"), ctx(EVIDENCE))
    user = build_messages(inp)[1]["content"]
    assert "Linda Davis" in user and "evidence:" in user and "TEXT REMOVED BY THE EDIT" in user and "old" in user


@pytest.mark.skipif(not LIVE, reason="set TEACHCLM_LIVE=1 to call the teacher model on SAIL")
def test_live_teacher_signs():
    t = task()
    before = ctx(f"Doc 1(Title: Linda Davis) {EVIDENCE}", FILLER)
    harmful = TeacherInput(instruction(t), mem1_gold_lines(t), {}, before, ctx(FILLER))
    good = TeacherInput(instruction(t), mem1_gold_lines(t), {}, before,
                        ctx(f"NOTES: Q1 = Linda Davis (Linda Davis article). Unrelated search results removed."))
    teacher = Teacher(concurrency=2)
    res = asyncio.run(teacher.score_many([harmful, good]))
    assert res[0]["label"] == -1, res[0]
    assert res[1]["label"] == 1, res[1]
