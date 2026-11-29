import json
import os
import subprocess
import sys

import pytest

from teachclm.tasks.mem1_qa import (
    Mem1Task, SubQuestion, build_tasks, em, f1, grade, instruction, load_tasks, normalize_answer, save_tasks,
)
from teachclm.tasks.qa_tools import answer_main, format_docs, read_answers

LIVE = os.environ.get("TEACHCLM_LIVE") == "1"


def task(n=3):
    subs = [SubQuestion(id=f"q{i}", question=f"Question {i}?", aliases=[f"Answer {i}", f"Alt {i}"]) for i in range(n)]
    return Mem1Task(id="t", source="nq", split="test", n=n, subquestions=subs)


def test_normalization_matches_mem1():
    # MEM1 qa_multiple.normalize_answer: lowercase, drop punctuation and articles, squash spaces
    assert normalize_answer("The  Beatles!") == "beatles"
    assert normalize_answer("An apple, a day") == "apple day"
    assert em("the Answer 1.", ["Answer 1"]) and em("ALT 2", ["Answer 2", "Alt 2"])
    assert not em("Answer", ["Answer 1"]) and not em(None, ["x"]) and not em("", [""])


def test_f1_partial_credit():
    assert f1("Linda Davis", ["Linda Davis"]) == 1.0
    assert 0 < f1("Davis", ["Linda Davis"]) < 1


def test_grade_fraction_and_unanswered():
    g = grade(task(), {1: "answer 0", 3: "wrong"})  # 1-based: question 1's gold is "Answer 0"
    assert g["em"] == [True, False, False] and g["score"] == pytest.approx(1 / 3)
    g = grade(task(), {1: "Answer 0", 2: "alt 1"})
    assert g["em"] == [True, True, False] and g["score"] == pytest.approx(2 / 3)
    assert g["n_answered"] == 2 and not g["success"]
    assert grade(task(), {1: "Answer 0", 2: "Answer 1", 3: "Alt 2"})["success"]


def test_build_tasks_deterministic_and_disjoint():
    qs = [SubQuestion(id=str(i), question=f"q{i}?", aliases=["a"]) for i in range(40)]
    a = build_tasks("nq", "test", 4, 10, seed=1, questions=qs)
    b = build_tasks("nq", "test", 4, 10, seed=1, questions=qs)
    assert [t.to_dict() for t in a] == [t.to_dict() for t in b]
    ids = [q.id for t in a for q in t.subquestions]
    assert len(ids) == len(set(ids)) == 40
    with pytest.raises(ValueError):
        build_tasks("nq", "test", 4, 11, questions=qs)


def test_roundtrip_files(tmp_path):
    save_tasks([task()], tmp_path / "t.jsonl")
    assert load_tasks(tmp_path / "t.jsonl")[0].to_dict() == task().to_dict()


def test_instruction_lists_questions_and_tools():
    text = instruction(task(2))
    assert "1. Question 0?" in text and "2. Question 1?" in text
    assert 'search "<query>"' in text and "answer <question number>" in text


def test_built_eval_files_have_supporting_facts():
    from pathlib import Path

    t = load_tasks(Path(__file__).resolve().parent.parent / "data/mem1/eval_hotpotqa_n4.jsonl")
    assert len(t) == 100 and all(x.n == 4 for x in t)
    assert sum(1 for x in t for q in x.subquestions if q.supporting) > 300


def test_answer_command_and_reader(tmp_path, monkeypatch, capsys):
    path = tmp_path / "answers.json"
    monkeypatch.setenv("TEACHCLM_ANSWERS", str(path))
    monkeypatch.setenv("TEACHCLM_N", "3")
    assert answer_main(["2", "Linda", "Davis"]) == 0
    assert answer_main(["2", "Reba"]) == 0          # overwrite
    assert answer_main(["x", "nope"]) == 2
    assert answer_main(["\u00b2", "nope"]) == 2     # unicode digit
    assert answer_main(["4", "out of range"]) == 2
    path.write_text("not json")
    assert answer_main(["1", "after corruption"]) == 0
    assert read_answers(path) == {1: "after corruption"}
    answer_main(["2", "Reba"])
    assert read_answers(path) == {1: "after corruption", 2: "Reba"}
    assert "recorded answer 2" in capsys.readouterr().out


def test_mem1_doc_format():
    assert format_docs([{"title": "T", "text": "body"}]) == "Doc 1(Title: T) body\n"


@pytest.mark.skipif(not LIVE, reason="set TEACHCLM_LIVE=1 to search the deployed retriever")
def test_live_search_command():
    import modal
    from dotenv import load_dotenv

    load_dotenv()
    url = modal.Cls.from_name("teachclm-retriever", "Retriever")().web.get_web_url()
    env = {**os.environ, "TEACHCLM_RETRIEVER_URL": url}
    out = subprocess.run([sys.executable, "-m", "teachclm.tasks.qa_tools", "search", "who sings does he love me with reba"],
                         capture_output=True, text=True, env=env, timeout=600)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("Doc 1(Title: ") and out.stdout.count("Doc ") == 3
    assert "Linda Davis" in out.stdout
