"""The two shell commands the QA agent uses: `search` and `answer`.

They run inside the episode's sandbox as small Python scripts on PATH. Settings come from the
sandbox environment:
    TEACHCLM_RETRIEVER_URL   base URL of infra/retriever.py's deployment
    TEACHCLM_API_KEY         bearer key for it
    TEACHCLM_ANSWERS         path of the answers file (JSON: {"1": "...", ...})

`search` prints MEM1's passage format (Mem1/inference/data_pipelines.py):
    Doc 1(Title: <title>) <text>
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TOPK = 3


def format_docs(docs: list[dict]) -> str:
    return "".join(f"Doc {i + 1}(Title: {d['title']}) {d['text']}\n" for i, d in enumerate(docs))


def search(query: str, url: str, key: str, topk: int = TOPK, retries: int = 5) -> list[dict]:
    body = json.dumps({"queries": [query], "topk": topk}).encode()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url.rstrip("/") + "/retrieve", body, headers)
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)["result"][0]
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return []


def search_main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    query = " ".join(args).strip()
    if not query:
        print('usage: search "<query>"', file=sys.stderr)
        return 2
    try:
        docs = search(query, os.environ["TEACHCLM_RETRIEVER_URL"], os.environ["TEACHCLM_API_KEY"])
    except Exception as exc:  # the agent sees a short error, not a traceback
        print(f"search failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    print(format_docs(docs), end="")
    return 0


def answer_main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2 or not args[0].strip().isdigit():
        print('usage: answer <question number> "<answer>"', file=sys.stderr)
        return 2
    k, text = int(args[0]), " ".join(args[1:]).strip()
    path = Path(os.environ.get("TEACHCLM_ANSWERS", "answers.json"))
    answers = json.loads(path.read_text()) if path.exists() else {}
    answers[str(k)] = text
    path.write_text(json.dumps(answers))
    print(f"recorded answer {k}")
    return 0


def read_answers(path: str | Path) -> dict[int, str]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text())
    except json.JSONDecodeError:
        return {}
    return {int(k): str(v) for k, v in raw.items() if str(k).isdigit()}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"search": search_main, "answer": answer_main}.get(cmd, lambda a: 2)(sys.argv[2:]))
