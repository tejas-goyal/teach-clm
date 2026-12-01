"""The reward for training: the teacher's score of the replies sampled from one context.

    uv run modal deploy infra/reward.py

    score = modal.Function.from_name("teachclm-reward", "score")
    result = score.remote(context, question, oracle, replies)     # one call per group

`context` is a group point (its `messages`, the server's `prompt_tokens`, the `commands` run so
far), `question` has the `query` and the gold `answer`, `oracle` is `bcp.oracle(...)` as text, and
`replies` are assistant messages sampled from the context. Each edit command is run on a copy of
the context in a sandbox and scored by the teacher (teachclm/teacher/replies.py), exactly as in
the group pilot. The gold data arrives as arguments only; nothing is stored.

Returns `{"replies": [{"total", "kind", "space", "retention", "faithfulness", ...}], "n_facts",
"usage"}`, replies in the order given. `total` is None when the grader gave no usable verdict.
"""

import os
import subprocess
import tempfile
from pathlib import Path

import modal

MINUTES = 60
CONTEXTBENCH = "contextbench[tokenizer] @ git+https://github.com/RulinShao/ContextBench.git@fb533c18c78a82d3f1b2047a9c1700735cf829ae"

app = modal.App("teachclm-reward")

image = modal.Image.debian_slim(python_version="3.12").apt_install("git")
if modal.is_local():     # the locked versions, as in infra/bcp_run.py
    locked = subprocess.run(["uv", "export", "--no-hashes", "--no-emit-project", "--no-dev", "--format",
                             "requirements-txt"], capture_output=True, text=True, check=True).stdout
    lines = [line for line in locked.splitlines() if not line.startswith("-e ")] + [CONTEXTBENCH]
    requirements = Path(tempfile.gettempdir()) / "teachclm-requirements.txt"
    requirements.write_text("\n".join(lines) + "\n")
    image = image.uv_pip_install(requirements=[str(requirements)])
image = image.add_local_python_source("teachclm")

SECRETS = [modal.Secret.from_name("teachclm-fireworks-key"), modal.Secret.from_name("teachclm-bcp-tool-key")]


@app.function(image=image, secrets=SECRETS, timeout=30 * MINUTES, cpu=2, memory=4096, max_containers=64,
              retries=modal.Retries(max_retries=2, initial_delay=5.0))
async def score(context: dict, question: dict, oracle: str, replies: list[dict], model: str = "", rule: str = "v4") -> dict:
    from teachclm.teacher.replies import score_replies
    from teachclm.teacher.score import DEEPSEEK, Teacher

    teacher = Teacher(os.environ["FIREWORKS_API_KEY"], model=model or DEEPSEEK, parallel=8)
    search_url = modal.Cls.from_name("teachclm-bcp-retriever", "Retriever")().web.get_web_url()
    tool_env = {"BCP_URL": search_url, "BCP_TOOL_KEY": os.environ["BCP_TOOL_KEY"]}
    scored = await score_replies(context, question, oracle, replies, teacher, tool_env, rule=rule)
    keep = ("total", "kind", "space", "retention", "faithfulness", "command")
    rows = []
    for r in scored["replies"]:
        row = {k: r.get(k) for k in keep}
        details = r.get("details") or {}
        row["tokens_after"], row["reply_tokens"] = details.get("tokens_after"), details.get("reply_tokens")
        row["work_kept"] = next((c["share"] for c in details.get("checks", []) if c["name"] == "work"), None)
        rows.append(row)
    return {"replies": rows, "n_facts": scored["n_facts"], "usage": teacher.usage}
