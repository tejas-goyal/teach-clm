"""The BrowseComp-Plus runs inside Modal: episodes, judging and the report, next to the servers.

Each container runs the loop of teachclm/tasks/browsecomp.py over a share of the questions and
writes to the volume teachclm-bcp-runs (/runs/<name>/<question id>/...), so nothing depends on
the launching machine staying online.

    uv run modal deploy infra/bcp_run.py                                       # once, and after code changes
    uv run modal run infra/bcp_run.py::start --setups table2,figure17
    uv run modal run infra/bcp_run.py::status                                 # progress, any time
    uv run modal run infra/bcp_run.py::grade --name figure17                  # Qwen3.6-27B judge + report
    uv run modal run infra/bcp_run.py::fetch --name table2                    # small files, for a local OpenAI judge
    uv run modal volume get teachclm-bcp-runs /table2 runs/bcp/               # the logs, for the edit tools

`start` can be run again: finished questions are skipped. The questions are read from the
untracked local file; gold answers leave this machine only for `grade`, as function arguments.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import modal

MINUTES = 60
RUNS = "/runs"
CONTEXTBENCH = "contextbench[tokenizer] @ git+https://github.com/RulinShao/ContextBench.git@fb533c18c78a82d3f1b2047a9c1700735cf829ae"

app = modal.App("teachclm-bcp-run")
runs = modal.Volume.from_name("teachclm-bcp-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("teachclm-hf-cache", create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.12").apt_install("git")
if modal.is_local():
    # The versions in uv.lock, so the loop here is the loop the tests ran on this machine.
    locked = subprocess.run(["uv", "export", "--no-hashes", "--no-emit-project", "--no-dev", "--format",
                             "requirements-txt"], capture_output=True, text=True, check=True).stdout
    lines = [line for line in locked.splitlines() if not line.startswith("-e ")] + [CONTEXTBENCH]
    requirements = Path(tempfile.gettempdir()) / "teachclm-requirements.txt"
    requirements.write_text("\n".join(lines) + "\n")
    image = image.uv_pip_install(requirements=[str(requirements)])
image = image.add_local_python_source("teachclm")

SECRETS = [modal.Secret.from_name("teachclm-api-key"), modal.Secret.from_name("teachclm-bcp-tool-key")]


def _questions(rows: list[dict]):
    from teachclm.tasks.browsecomp import Question
    return [Question(str(r["query_id"]), r["query"], r.get("answer", "")) for r in rows]


@app.function(image=image, volumes={RUNS: runs}, secrets=SECRETS, timeout=8 * 60 * MINUTES, cpu=4, memory=8192,
              retries=modal.Retries(max_retries=2, initial_delay=10.0), max_containers=16)
async def episodes(name: str, setup: str, rows: list[dict], api_base: str, search_url: str, parallel: int,
                   model: str = "openai/qwen35-9b") -> dict:
    """Run `rows` (question ids and texts, no answers) under /runs/<name>; skips finished ones.
    `model` is the name the server at `api_base` serves: the base model, or a trained adapter."""
    from teachclm.tasks import browsecomp

    os.environ["OPENAI_API_KEY"] = os.environ["TEACHCLM_API_KEY"]      # what litellm sends to our server
    runs.reload()
    finished = {"n": 0}

    def saved() -> None:
        finished["n"] += 1
        if finished["n"] % 8 == 0:
            runs.commit()

    try:
        return await browsecomp.run_many(
            _questions(rows), Path(RUNS) / name, setup=setup, model=model, api_base=api_base,
            tool_env={"BCP_URL": search_url, "BCP_TOOL_KEY": os.environ["BCP_TOOL_KEY"]},
            parallel=parallel, after_each=saved)
    finally:
        runs.commit()


@app.function(image=image, volumes={RUNS: runs}, timeout=30 * MINUTES)
def progress(names: list[str]) -> dict:
    runs.reload()
    out = {}
    for name in names:
        records = [json.loads(p.read_text()) for p in Path(RUNS, name).glob("*/episode.json")]
        out[name] = {"finished": len(records), "answered": sum(r["answered"] for r in records),
                     "ended_with_error": sum(bool(r["error"]) for r in records)}
    return out


@app.function(image=image, volumes={RUNS: runs, "/root/.cache/huggingface": hf_cache}, secrets=SECRETS,
              timeout=4 * 60 * MINUTES, cpu=8, memory=16384)
async def judge_and_report(name: str, rows: list[dict], judge_base: str | None, judge_model: str,
                           judge_name: str, key_env: str = "TEACHCLM_API_KEY", thinking: bool = False) -> dict:
    """Judge the answered episodes of /runs/<name> (skipped when `judge_base` is None) and summarize."""
    from teachclm.tasks import browsecomp

    runs.reload()
    questions, out = _questions(rows), Path(RUNS) / name
    if judge_base:
        await browsecomp.judge_run(out, questions, api_base=judge_base, model=judge_model, key=os.environ[key_env],
                                   name=judge_name, parallel=32, thinking=thinking)
        runs.commit()
    summary = browsecomp.report(out, questions)
    (out / "report.json").write_text(json.dumps(summary, indent=1))
    runs.commit()
    return summary


@app.function(image=image, volumes={RUNS: runs}, timeout=30 * MINUTES)
def small_files(name: str) -> dict[str, dict[str, str]]:
    """Each episode's small files (record, answer, verdicts, usage), without the large logs."""
    runs.reload()
    out: dict[str, dict[str, str]] = {}
    for record in Path(RUNS, name).glob("*/episode.json"):
        folder = record.parent
        files = [record, folder / "answer.txt", folder / "agent" / "usage.json", *folder.glob("verdict.*.json")]
        out[folder.name] = {str(f.relative_to(folder)): f.read_text(encoding="utf-8") for f in files if f.exists()}
    return out


def _local_rows(limit: int = 0, answers: bool = False) -> list[dict]:
    path = Path("third_party/BrowseComp-Plus/data/questions.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[:limit] if limit else rows
    return rows if answers else [{"query_id": r["query_id"], "query": r["query"]} for r in rows]


@app.local_entrypoint()
def start(setups: str = "table2,figure17", limit: int = 0, containers: int = 6, parallel: int = 12, suffix: str = "",
          heldout: bool = False, train: int = 0, skip: int = 0, validation: int = 0, adapter: str = ""):
    """Hand the runs to the deployed app and return; they continue without this machine.
    `containers` x `parallel` episodes run at once per setup. `--heldout` runs only the 200
    held-out questions; `--train N` the training questions `--skip`..N in file order (validation
    questions are not among them); `--validation N` the first N validation questions.
    `--adapter <run>/<step>` evaluates a trained adapter served by infra/serve_lora.py."""
    deployed = modal.Function.from_name("teachclm-bcp-run", "episodes")
    server = "teachclm-vllm-lora" if adapter else "teachclm-vllm"
    model = "openai/" + (adapter.replace("/", "-") if adapter else "qwen35-9b")
    api_base = modal.Function.from_name(server, "serve").get_web_url() + "/v1"
    search_url = modal.Cls.from_name("teachclm-bcp-retriever", "Retriever")().web.get_web_url()
    rows = _local_rows(limit)
    if heldout:
        kept = set(json.loads(Path("teachclm/tasks/bcp_split.json").read_text())["eval"])
        rows = [r for r in rows if str(r["query_id"]) in kept]
    split = json.loads(Path("teachclm/tasks/bcp_split.json").read_text())
    if train:
        apart = set(split["eval"]) | set(split["validation"])
        rows = [r for r in rows if str(r["query_id"]) not in apart][skip:train]
    if validation:
        kept = set(split["validation"][:validation])
        rows = [r for r in rows if str(r["query_id"]) in kept]
    for setup in setups.split(","):
        shards = [rows[i::containers] for i in range(containers)]
        for shard in shards:
            if shard:
                deployed.spawn(setup + suffix, setup, shard, api_base, search_url, parallel, model)
        print(f"{setup + suffix}: {len(rows)} questions in {len([s for s in shards if s])} containers, {parallel} at once each")


@app.local_entrypoint()
def status(names: str = "table2,figure17"):
    print(json.dumps(modal.Function.from_name("teachclm-bcp-run", "progress").remote(names.split(",")), indent=1))


@app.local_entrypoint()
def grade(name: str, judge: str = "qwen27b", limit: int = 0):
    """Judge /runs/<name> with the served Qwen3.6-27B (infra/serve_judge.py) and print the report.
    `--judge none` only recomputes the report."""
    judge_base = None if judge == "none" else modal.Function.from_name("teachclm-judge", "serve").get_web_url() + "/v1"
    deployed = modal.Function.from_name("teachclm-bcp-run", "judge_and_report")
    summary = deployed.remote(name, _local_rows(limit, answers=True), judge_base, "qwen36-27b", judge)
    print(json.dumps(summary, indent=1))


@app.local_entrypoint()
def fetch(name: str, out: str = "runs/bcp"):
    """Copy each episode's small files to this machine, e.g. to judge with an OpenAI model whose key
    stays here:  uv run python -m teachclm.tasks.browsecomp judge runs/bcp/table2 --rubric dsqa \\
                     --model gpt-5.4-nano --name gpt54nano --key-env openai_api_key"""
    episodes_ = small_files.remote(name)
    for query_id, files in episodes_.items():
        for relative, text in files.items():
            target = Path(out, name, query_id, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
    print(f"{name}: {len(episodes_)} episodes copied to {out}/{name}")
