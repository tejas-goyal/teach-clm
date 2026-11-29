"""BrowseComp-Plus task: settings, brief, judge parsing, and the sandbox commands against a fake service."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from teachclm.tasks import browsecomp as bcp


def test_setups_use_the_papers_numbers_on_top_of_the_released_settings():
    figure17, table2 = bcp.settings("figure17"), bcp.settings("table2")
    assert (figure17["max_steps"], figure17["context_budget_tokens"]) == (100, 23560)
    assert (table2["max_steps"], table2["context_budget_tokens"]) == (80, 28672)
    for chosen in (figure17, table2):
        assert chosen["temperature"] == 0.7 and chosen["top_p"] == 0.95 and chosen["max_tokens"] == 4096
        assert chosen["max_num_retry_on_limit"] == 6 and chosen["context_budget_reserve_tokens"] == 2048
        assert chosen["allow_edit_growth"] == "shrink" and chosen["flops_model_key"] == "9b"


def test_brief_names_the_question_the_commands_and_the_answer_file_but_not_the_answer():
    question = bcp.Question("7", "Who founded the observatory?", "GOLD-ANSWER")
    text = bcp.brief(question)
    assert "Who founded the observatory?" in text and "GOLD-ANSWER" not in text
    assert "bcp_search" in text and "bcp_get_document" in text and bcp.ANSWER_FILE in text
    assert "Exact Answer: {your succinct, final answer}" in text


def test_judge_prompt_and_verdict_parsing():
    question = bcp.Question("7", "Q?", "Paris")
    prompt = bcp.judge_prompt(question, "Exact Answer: Paris")
    assert "[correct_answer]: Paris" in prompt and "[response]: Exact Answer: Paris" in prompt
    assert bcp.parse_verdict("extracted_final_answer: Paris\nreasoning: same\ncorrect: yes\nconfidence: 90") is True
    assert bcp.parse_verdict("**correct:** no") is False
    assert bcp.parse_verdict("**correct**: Yes") is True
    assert bcp.parse_verdict("correct: no\n...\ncorrect: yes") is True      # the last one is the verdict
    assert bcp.parse_verdict("the answer is incorrect") is None


class _Service(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((self.path, body, self.headers["Authorization"]))
        if self.path == "/search":
            reply, code = {"results": [{"docid": "11", "score": 0.5, "snippet": "first"},
                                       {"docid": "22", "score": 0.4, "snippet": "second"}]}, 200
        elif body["docid"] == "11":
            reply, code = {"docid": "11", "text": "full text", "truncated": True}, 200
        else:
            reply, code = {"detail": "no document with docid '99'"}, 404
        data = json.dumps(reply).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture()
def commands(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), _Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in ("bcp_search", "bcp_get_document"):
        (tmp_path / name).write_text(bcp.TOOL.read_text())
    env = {**os.environ, "BCP_URL": f"http://127.0.0.1:{server.server_port}", "BCP_TOOL_KEY": "k"}

    def run(name, *arguments):
        return subprocess.run([sys.executable, str(tmp_path / name), *arguments], env=env, capture_output=True, text=True)

    _Service.seen.clear()
    yield run
    server.shutdown()


def test_search_command_prints_ranked_hits(commands):
    done = commands("bcp_search", "who founded", "the observatory")
    assert done.returncode == 0
    assert done.stdout == "[1] docid: 11  score: 0.5\nfirst\n\n[2] docid: 22  score: 0.4\nsecond\n"
    assert _Service.seen == [("/search", {"query": "who founded the observatory", "k": 10}, "Bearer k")]


def test_get_document_command_marks_a_cut_document_and_reports_a_missing_one(commands):
    done = commands("bcp_get_document", "11")
    assert done.stdout == "docid: 11\nfull text\n[document cut off at 8192 tokens]\n"
    missing = commands("bcp_get_document", "99")
    assert missing.returncode != 0 and "no document with docid" in missing.stderr
    assert commands("bcp_get_document").returncode != 0 and commands("bcp_search").returncode != 0


def test_report_counts_an_unanswered_question_as_wrong(tmp_path):
    questions = [bcp.Question(str(i), f"q{i}", f"a{i}") for i in range(4)]
    for q, answered, verdict in zip(questions, (True, True, False, True), (True, False, None, None)):
        folder = tmp_path / q.query_id
        folder.mkdir()
        (folder / "episode.json").write_text(json.dumps({"query_id": q.query_id, "answered": answered, "error": None}))
        if verdict is not None or (answered and q.query_id == "3"):
            (folder / "verdict.j.json").write_text(json.dumps({"correct": verdict}))
    summary = bcp.report(tmp_path, questions, flops=False)
    assert summary["finished"] == 4 and summary["answered"] == 3
    assert summary["judge:j"]["accuracy"] == 25.0 and summary["judge:j"]["unparsed"] == 1


def test_deepsearchqa_rubric_prompt_and_parsing():
    question = bcp.Question("7", "Q?", "Paris")
    prompt = bcp.judge_prompt(question, "Exact Answer: Paris", rubric="dsqa")
    assert "Prompt Type: Single Answer" in prompt and "<answer>\nParis\n</answer>" in prompt
    assert "<response>\nExact Answer: Paris\n</response>" in prompt and "{" + "prompt}" not in prompt
    good = '```json\n{"Answer Correctness": {"Explanation": "ok", "Correctness Details": {"Paris": true}, "Excessive Answers": []}}\n```'
    extra = '{"Answer Correctness": {"Explanation": "x", "Correctness Details": {"Paris": true,}, "Excessive Answers": ["Lyon"]}}'
    wrong = '{"Answer Correctness": {"Explanation": "x", "Correctness Details": {"Paris": false}, "Excessive Answers": []}}'
    assert bcp.parse_dsqa(good) == {"correct": True, "strict": True}
    assert bcp.parse_dsqa(extra) == {"correct": True, "strict": False}        # trailing comma tolerated
    assert bcp.parse_dsqa(wrong) == {"correct": False, "strict": False}
    assert bcp.parse_dsqa("NULL") == {"correct": None, "strict": None}
