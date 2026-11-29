"""A recorded run as scripted model replies and command outputs.

Feeding a recording back through the agent loop is how we check that our way of running the loop
behaves like the Harbor run that produced it: every context the replay sends must equal the
recorded one. `ReplayLM` supplies the recorded replies. `ReplaySandbox` supplies the recorded
command outputs without running anything; swap it for a real sandbox to check that too.
"""

from __future__ import annotations

import json
import posixpath
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable

from clm_harness.agent_trajectory_format.harness_export import read_snapshots
from clm_harness.context_utils.context_string import render_editable
from harbor.environments.base import ExecResult

from teachclm.metrics.edits import PROTECT, Message, command_of, split_reply

_EXIT = re.compile(r"\n\n\(exit_code=(-?\d+)\)")
_WRAPPED = 'cd "$(cat '        # how upstream's persistent-shell wrapper starts every agent command
COUNTERS = ("n_lm_calls", "n_bash", "n_ctx_syncs", "n_ctx_syncs_real", "n_ctx_grew", "n_ctx_rejected",
            "free_ctx_turns", "total_iters", "prompt_tokens", "completion_tokens")


@dataclass
class Step:
    """One command the agent ran, as recorded."""

    call: int                    # the LM call that issued it
    command: str
    output: str                  # stdout and stderr together, as the agent received it
    return_code: int
    context_after: str | None    # the context file once the harness applied the edit, if it did


@dataclass
class Recording:
    """What a saved ClmAgent run sent, received and ran."""

    snapshots: list[list[Message]]   # the context sent on each LM call, then the final context
    replies: list[Message]           # the assistant turn each LM call returned
    usage: list[dict[str, int]]      # prompt and completion tokens the server reported per call
    steps: list[Step]

    @classmethod
    def load(cls, agent_dir: Path | str) -> "Recording":
        agent_dir = Path(agent_dir)
        snapshots = read_snapshots(agent_dir)
        trajectory = json.loads((agent_dir / "trajectory.ctx.json").read_text())
        usage = [step["metrics"] for segment in trajectory["segments"]
                 for step in segment["steps"] if step.get("source") == "agent"]
        calls = [t for t in json.loads((agent_dir / "timing.json").read_text()) if "llm_s" in t]
        if not len(snapshots) - 1 == len(calls) == len(usage):
            raise ValueError(f"{agent_dir}: {len(snapshots)} snapshots, {len(calls)} timed calls, "
                             f"{len(usage)} usage records do not line up")
        replies: list[Message] = []
        steps: list[Step] = []
        for k, timing in enumerate(calls):
            before, after = snapshots[k], snapshots[k + 1]
            if "bash_s" not in timing:            # a turn with no command: the reply was just appended
                replies.append(after[len(before)])
                continue
            split = split_reply(after)
            if split is None:
                raise ValueError(f"{agent_dir}: call {k} ran a command but its reply is not in the next context")
            context, reply = split
            replies.append(reply[0])
            result = next(m for m in reply[1:] if m.get("role") == "tool")["content"]
            exit_note = list(_EXIT.finditer(result))[-1]
            output = result[:exit_note.start()]
            steps.append(Step(
                call=k, command=command_of(reply[0]),
                output="" if output == "(no output)" else output,
                return_code=int(exit_note.group(1)),
                context_after=render_editable(context, PROTECT) if timing.get("ctx_synced") else None))
        return cls(snapshots, replies, usage, steps)


class ReplayLM:
    """Answers each model call with the recorded reply and the recorded token usage.

    `before_reply(call, messages, reply)`, if given, runs first: the place to try things at the
    moment the model would be answering."""

    def __init__(self, recording: Recording,
                 before_reply: Callable[[int, list[Message], Message], Awaitable[None]] | None = None):
        self.recording = recording
        self.before_reply = before_reply
        self.calls = 0

    async def __call__(self, model: str, messages: list[Message]) -> Any:
        k = self.calls
        self.calls += 1
        reply = json.loads(json.dumps(self.recording.replies[k]))
        if self.before_reply is not None:
            await self.before_reply(k, messages, reply)
        usage = self.recording.usage[k]
        return SimpleNamespace(
            model=model,
            choices=[SimpleNamespace(message=SimpleNamespace(model_dump=lambda: reply))],
            usage=SimpleNamespace(prompt_tokens=usage["prompt_tokens"],
                                  completion_tokens=usage["completion_tokens"],
                                  total_tokens=usage["prompt_tokens"] + usage["completion_tokens"]))


class ReplaySandbox:
    """Stands in for the container: returns the recorded output of each agent command and the
    recorded context file after each edit, and runs nothing.

    It keeps uploaded files in memory and understands the few setup commands the harness and the
    ContextBench stream loader issue. Anything else is an error, so a change in what the loop
    asks of its environment cannot pass unnoticed."""

    def __init__(self, recording: Recording, workdir: str = "/app", env: dict[str, str] | None = None):
        self.steps = list(recording.steps)
        self.files: dict[str, str] = {}
        self.task_env_config = SimpleNamespace(env=dict(env or {}), workdir=workdir)
        self._next = 0
        self._context_after: str | None = None

    async def exec(self, command: str, timeout_sec: int | None = None, **_: Any) -> ExecResult:
        if command.startswith(_WRAPPED):
            step = self.steps[self._next]
            self._next += 1
            if step.command not in command:
                raise AssertionError(f"call {step.call}: the loop ran a different command than recorded")
            self._context_after = step.context_after
            return ExecResult(stdout=step.output or None, stderr=None, return_code=step.return_code)
        words = shlex.split(command)
        if words[:1] == ["mkdir"] or words == ["pwd"]:
            return ExecResult(stdout=None if words[0] == "mkdir" else self.task_env_config.workdir + "\n",
                              stderr=None, return_code=0)
        if words[:1] == ["cat"] and len(words) == 2:
            found = words[1] in self.files
            return ExecResult(stdout=self.files.get(words[1]), stderr=None, return_code=0 if found else 1)
        if words[:2] == ["rm", "-rf"] and len(words) == 3:
            for path in [p for p in self.files if p == words[2] or p.startswith(words[2].rstrip("/") + "/")]:
                del self.files[path]
            return ExecResult(stdout=None, stderr=None, return_code=0)
        if words[:2] == ["test", "-e"] and len(words) == 3:
            return ExecResult(stdout=None, stderr=None, return_code=0 if words[2] in self.files else 1)
        raise AssertionError(f"the loop ran a command no recording covers: {command[:200]}")

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.files[posixpath.normpath(target_path)] = Path(source_path).read_text(encoding="utf-8")

    async def snapshot(self) -> tuple[dict[str, str], int, str | None]:
        return dict(self.files), self._next, self._context_after

    async def restore(self, saved: tuple[dict[str, str], int, str | None]) -> None:
        self.files, self._next, self._context_after = dict(saved[0]), saved[1], saved[2]

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        text = self.files[posixpath.normpath(source_path)] if self._context_after is None else self._context_after
        Path(target_path).write_text(text, encoding="utf-8")


def differences(recorded_dir: Path | str, replayed_dir: Path | str) -> list[str]:
    """How a replayed run's log directory differs from the recording's. Empty means identical:
    the same context on every LM call, the same final context, and the same counters."""
    recorded_dir, replayed_dir = Path(recorded_dir), Path(replayed_dir)
    recorded, replayed = read_snapshots(recorded_dir), read_snapshots(replayed_dir)
    problems = []
    if len(recorded) != len(replayed):
        problems.append(f"{len(replayed)} contexts sent, recording has {len(recorded)}")
    for k, (a, b) in enumerate(zip(recorded, replayed)):
        if a != b:
            where = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            ours = json.dumps(b[where], ensure_ascii=False)[:300] if where < len(b) else "(no such message)"
            theirs = json.dumps(a[where], ensure_ascii=False)[:300] if where < len(a) else "(no such message)"
            problems.append(f"context {k} differs at message {where}: recorded {theirs} | replayed {ours}")
            break    # later contexts inherit the difference
    old, new = (json.loads((d / "usage.json").read_text()) for d in (recorded_dir, replayed_dir))
    problems += [f"{key}: recorded {old.get(key)}, replayed {new.get(key)}" for key in COUNTERS
                 if old.get(key) != new.get(key)]
    return problems
