"""ContextBench tasks through our runner, for checking it against the Harbor runs.

    task = load_task("third_party/ContextBench/tasks/kv-store-R1000-seed42")
    async with await ModalSandbox.create(task.image, task.workdir, task.env) as sandbox:
        reward = await run_task(task, "runs/m3/kv-store-R1000-seed42", sandbox,
                                model="openai/qwen35-9b", api_base="https://.../v1")

The output folder has the same layout as a Harbor trial (`agent/`, `verifier/reward.json`), so the
edit extractor and viewer read it unchanged.

From the command line, against the model server deployed by infra/serve_vllm.py:

    uv run python -m teachclm.tasks.contextbench runs/m3/ours \
        third_party/ContextBench/tasks/kv-store-R1000-seed42 --repeats 3
"""

from __future__ import annotations

import argparse
import asyncio
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from contextbench.harbor.reward import write_rewards

from teachclm.agent.episode import LM, StreamAgent, run_episode
from teachclm.agent.sandbox import ModalSandbox

STREAM_PATH = "CONTEXTBENCH_STREAM_PATH"


@dataclass(frozen=True)
class Task:
    name: str
    instruction: str
    image: str                 # the container image the task names
    workdir: str
    env: dict[str, str]        # the task's own environment variables
    stream: Path               # the operations the harness delivers one at a time
    gold: Path                 # the answers; never copied into the sandbox


def load_task(task_dir: Path | str) -> Task:
    task_dir = Path(task_dir)
    environment = tomllib.loads((task_dir / "task.toml").read_text())["environment"]
    return Task(
        name=task_dir.name,
        instruction=(task_dir / "instruction.md").read_text(encoding="utf-8"),
        image=environment["docker_image"],
        workdir=environment["workdir"],
        env={k: str(v) for k, v in environment.get("env", {}).items()},
        stream=task_dir / "environment" / "stream" / "chunks.jsonl",
        gold=task_dir / "tests" / "gold.json",
    )


async def prepare(task: Task, sandbox: Any) -> None:
    """Put the task's stream file where its image would have it."""
    target = task.env[STREAM_PATH]
    await sandbox.exec(f"mkdir -p {target.rsplit('/', 1)[0]}", timeout_sec=60)
    await sandbox.upload_file(task.stream, target)


def make_agent(logs_dir: Path | str, *, model: str, api_base: str | None = None,
               lm: LM | None = None, **settings: Any) -> StreamAgent:
    """The paper's ContextBench agent with its paper settings; `settings` override them."""
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    agent = StreamAgent(logs_dir=logs_dir, model_name=model, api_base=api_base, **settings)
    agent.lm = lm
    return agent


def grade(task: Task, out_dir: Path | str) -> dict[str, float]:
    """Grade `<out_dir>/agent` with ContextBench's graders; writes `<out_dir>/verifier/reward.json`."""
    out_dir = Path(out_dir)
    return write_rewards(out_dir / "agent", task.gold, out_dir / "verifier")


async def run_task(task: Task, out_dir: Path | str, sandbox: Any, *, model: str,
                   api_base: str | None = None, lm: LM | None = None, **settings: Any) -> dict[str, float]:
    """One episode of `task` in `sandbox`, graded. Returns the reward record.

    A run that raises (a command timeout, a context overflow the server reports) is still graded
    on what it logged, as Harbor does, and the error is raised afterwards."""
    out_dir = Path(out_dir)
    agent = make_agent(out_dir / "agent", model=model, api_base=api_base, lm=lm, **settings)
    await prepare(task, sandbox)
    try:
        await run_episode(agent, task.instruction, sandbox)
    finally:
        reward = grade(task, out_dir)
    return reward


# ------------------------------------------------------------------------ CLI

def _served_model_url() -> str:
    import modal
    return modal.Function.from_name("teachclm-vllm", "serve").get_web_url() + "/v1"


async def _run_many(args: argparse.Namespace) -> int:
    api_base = args.api_base or _served_model_url()
    settings = {} if args.temperature is None else {"temperature": args.temperature}
    limit = asyncio.Semaphore(args.parallel)
    print(f"endpoint: {api_base}   out: {args.out}   episodes: {len(args.tasks) * args.repeats}")

    async def one(task: Task, repeat: int) -> bool:
        name = f"{task.name}-r{repeat}" if args.repeats > 1 else task.name
        async with limit:
            try:
                async with await ModalSandbox.create(task.image, task.workdir, task.env) as sandbox:
                    reward = await run_task(task, args.out / name, sandbox, model=args.model,
                                            api_base=api_base, **settings)
            except Exception as exc:  # noqa: BLE001 - one failed episode must not stop the others
                print(f"FAILED {name}: {type(exc).__name__}: {exc}")
                return False
        print(f"done {name}: reward {reward.get('reward')}")
        return True

    tasks = [load_task(path) for path in args.tasks]
    results = await asyncio.gather(*(one(task, r) for task in tasks for r in range(1, args.repeats + 1)))
    return 0 if all(results) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ContextBench tasks with the paper's agent in Modal sandboxes.")
    parser.add_argument("out", type=Path, help="folder for the episodes, one subfolder each")
    parser.add_argument("tasks", type=Path, nargs="+", help="ContextBench task folders")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--parallel", type=int, default=8, help="episodes running at once")
    parser.add_argument("--model", default="openai/qwen35-9b")
    parser.add_argument("--api-base", help="default: the teachclm-vllm app's endpoint")
    parser.add_argument("--temperature", type=float, help="default: the paper's setting (0.7)")
    args = parser.parse_args(argv)

    # The served model checks the key kept in .env. Upstream sets a placeholder when it is imported.
    if os.environ.get("OPENAI_API_KEY") in (None, "", "dummy"):
        from dotenv import dotenv_values
        key = dotenv_values(".env").get("TEACHCLM_API_KEY")
        if key:
            os.environ["OPENAI_API_KEY"] = key
    return asyncio.run(_run_many(args))


if __name__ == "__main__":
    raise SystemExit(main())
