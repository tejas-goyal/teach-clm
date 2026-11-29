"""Replay of the recorded M2 runs with every command really executed in a Modal sandbox.

The recorded model replies go in; the sandbox runs their commands. If the sandbox behaves like the
Docker container the recordings were made in, every command prints what it printed then, every
edit leaves the same context file, and so every context the loop sends equals the recorded one.

Before each recorded edit is applied, a destructive edit and then the recorded edit are previewed.
The second preview must equal the extractor's record of that edit, and the run must go on exactly
as recorded: that is the check that a preview leaves nothing behind, in the files or in the loop.

One kind of output cannot repeat: a file listing (`ls -l`) shows times, and directory sizes and
block counts that depend on the filesystem. Where a command's output differs from the recording
only in those, the loop is handed the recorded output so the contexts after it stay comparable,
and the command is counted (two such commands in the nine runs).

    TEACHCLM_MODAL=1 uv run pytest tests/test_replay_modal.py      # about ten minutes
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

import pytest

from teachclm.agent.episode import preview_edit, run_episode
from harbor.environments.base import ExecResult

from teachclm.agent.replay import Recording, ReplayLM, differences
from teachclm.agent.sandbox import ModalSandbox
from teachclm.metrics.edits import read_run
from teachclm.tasks.contextbench import grade, load_task, make_agent, prepare
from test_episode import TASKS, TRIALS, record_of

pytestmark = pytest.mark.skipif(os.environ.get("TEACHCLM_MODAL") != "1" or not TRIALS,
                                reason="set TEACHCLM_MODAL=1 (and have runs/m2) to replay in Modal sandboxes")

# The image the recordings were made in, as Docker had it locally.
IMAGE = json.loads((Path(__file__).parent / "fixtures" / "harbor_battery.json").read_text())["image_digest"]

WRECK = ("printf 'wiped' > /tmp/.live_ctx/LIVE_CTX_MAIN.txt; rm -rf /tmp/ctx_offload /tmp/.bash_ctx_state; "
         "echo junk > /tmp/junk; echo junk > junk_in_workdir; echo junk > /root/junk")
WRECKING_REPLY = {"role": "assistant", "content": "", "tool_calls": [
    {"id": "wreck", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": WRECK})}}]}


_LISTED = re.compile(r"^([dl-][rwxsStT-]{9})\S?\s+\d+\s+(\S+)\s+(\S+)\s+(\d+)\s+\w{3}\s+\d{1,2}\s+[\d:]+\s+(.*)$")


def without_filesystem_details(output: str) -> list[str]:
    """`output` with what `ls -l` says about the filesystem removed: the block total, link counts,
    directory sizes and times. Permissions, owners, file sizes and names stay."""
    lines = []
    for line in output.splitlines():
        entry = _LISTED.match(line)
        if entry:
            mode, owner, group, size, name = entry.groups()
            line = f"{mode} {owner} {group} {'-' if mode[0] == 'd' else size} {name}"
        lines.append("total -" if re.fullmatch(r"total \d+", line) else line)
    return lines


class RecordedListings:
    """The sandbox, except that a recorded command whose real output differs from the recording
    only in filesystem details of a listing returns the recorded output. `calls` collects them."""

    def __init__(self, sandbox: ModalSandbox, recording: Recording):
        self._sandbox = sandbox
        self._steps = {step.call: step for step in recording.steps}
        self.call = -1          # the LM call being answered; set by the replay
        self.calls: set[int] = set()

    def __getattr__(self, name):
        return getattr(self._sandbox, name)

    async def exec(self, command: str, **kwargs) -> ExecResult:
        result = await self._sandbox.exec(command, **kwargs)
        step = self._steps.get(self.call)
        real = (result.stdout or "").rstrip()
        if (step is not None and step.command in command and real != step.output
                and without_filesystem_details(real) == without_filesystem_details(step.output)):
            self.calls.add(self.call)
            return ExecResult(stdout=step.output or None, stderr=None, return_code=result.return_code)
        return result


async def replay(trial: Path, out: Path) -> dict:
    task = load_task(TASKS / trial.name)
    recording = Recording.load(trial / "agent")
    expected = {e.call: record_of(e) for e in read_run(trial / "agent")[0]}
    previews: dict[int, dict] = {}
    wrecks: list[str] = []

    async with await ModalSandbox.create(IMAGE, task.workdir, task.env) as modal_sandbox:
        sandbox = RecordedListings(modal_sandbox, recording)

        async def preview_before_applying(call, messages, reply):
            sandbox.call = call
            if call not in expected:
                return
            sent = recording.usage[call]["prompt_tokens"]
            wrecks.append((await preview_edit(agent, messages, WRECKING_REPLY, sandbox, sent)).outcome)
            previews[call] = record_of(await preview_edit(agent, messages, reply, sandbox, sent))

        agent = make_agent(out / "agent", model="openai/qwen35-9b",
                           lm=ReplayLM(recording, before_reply=preview_before_applying))
        await prepare(task, sandbox)
        await run_episode(agent, task.instruction, sandbox)

    problems = differences(trial / "agent", out / "agent")
    if grade(task, out) != json.loads((trial / "verifier" / "reward.json").read_text()):
        problems.append("the grade differs from the recorded one")
    wrong = sorted(call for call in expected if previews.get(call) != expected[call])
    if wrong:
        fields = sorted(k for k in expected[wrong[0]] if previews.get(wrong[0], {}).get(k) != expected[wrong[0]][k])
        problems.append(f"{len(wrong)} of {len(expected)} previews differ from the recorded edit; "
                        f"first at call {wrong[0]}, fields {fields}")
    if set(wrecks) - {"applied"}:
        problems.append(f"the wrecking edit did not apply every time: {sorted(set(wrecks))}")
    return {"problems": problems, "commands": len(recording.steps), "previews": len(previews),
            "listings": sorted(sandbox.calls)}


def test_replay_with_real_execution_and_previews(tmp_path):
    async def run_all():
        results = await asyncio.gather(*(replay(t, tmp_path / t.parent.name / t.name) for t in TRIALS),
                                       return_exceptions=True)
        return dict(zip((f"{t.parent.name}/{t.name}" for t in TRIALS), results))

    results = asyncio.run(run_all())
    for name, result in results.items():
        print(name, result if isinstance(result, Exception) else
              f"{result['commands']} commands, {result['previews']} previewed edits, "
              f"{len(result['listings'])} listings handed back as recorded, {len(result['problems'])} problems")
    assert {name: (repr(r) if isinstance(r, Exception) else r["problems"]) for name, r in results.items()
            if isinstance(r, Exception) or r["problems"]} == {}
    assert sum(len(r["listings"]) for r in results.values()) <= 2
