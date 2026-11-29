"""Run the paper's agent loop outside Harbor.

Nothing in the loop is reimplemented. `Agent` and `StreamAgent` are upstream ClmAgent and ClmStream
with one change: the model call can be replaced (scripted replies in tests, an RL engine later).
`run_episode` does what a Harbor trial does around the agent, and `preview_edit` shows what an edit
would do to the context without doing it.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable

from clm_contextbench import ClmStream
from clm_harness.clm_agent.harness import ClmAgent

from teachclm.metrics.edits import Edit, Message, command_of, make_edit

#: A model call: (model name, messages) -> a response shaped like litellm's.
LM = Callable[[str, list[Message]], Awaitable[Any]]


class Agent(ClmAgent):
    """ClmAgent. Set `lm` to answer model calls yourself; left as None, upstream's own call runs."""

    lm: LM | None = None

    async def _query_with_retry(self, model: str, messages: list[Message]) -> Any:
        if self.lm is None:
            return await super()._query_with_retry(model, messages)
        return await self.lm(model, messages)


class StreamAgent(ClmStream, Agent):
    """ClmStream (ClmAgent on ContextBench tasks) with the same replaceable model call."""


async def run_episode(agent: ClmAgent, instruction: str, sandbox: Any) -> dict[str, Any]:
    """Set the agent up in `sandbox` and run it on `instruction`, as a Harbor trial does.

    The agent writes its usual log directory (`agent.logs_dir`); this returns its usage record.
    If the run raises, the logs written so far are still there."""
    await agent.setup(sandbox)
    await agent.run(instruction, sandbox, SimpleNamespace())
    return json.loads((Path(agent.logs_dir) / "usage.json").read_text())


async def preview_edit(agent: ClmAgent, messages: list[Message], reply: Message, sandbox: Any,
                       prompt_tokens: int | None = None) -> Edit:
    """What `reply` would do to the context if it were the agent's next turn, as an Edit record.

    `messages` is the context the agent is about to send or has just sent, and `reply` an assistant
    turn with a bash command. The command really runs, through upstream's own step logic, on copies:
    `messages`, the agent's counters and the sandbox's files are left as they were. `sandbox` must
    offer `snapshot()` and `restore()`.

    `prompt_tokens` is what the server counted for `messages` on the call that produced `reply`.
    The loop folds that count into its token estimate before it runs a command, so pass it to get
    the same `[context: ~N/budget tokens]` line the real turn would show; every reply sampled
    from the same context shares it.
    """
    step_logic = copy.copy(agent._ctx)                       # counters are plain ints: copied
    step_logic.budget = copy.deepcopy(agent._ctx.budget)     # an applied edit updates the budget state
    if prompt_tokens is not None:
        step_logic.budget.calibrate(SimpleNamespace(usage=SimpleNamespace(prompt_tokens=prompt_tokens)), messages)
    handle, mirror = tempfile.mkstemp(prefix="preview_mirror_", suffix=".txt")
    os.close(handle)
    step_logic.host_mirror = Path(mirror)
    trial = copy.deepcopy(messages)
    saved = await sandbox.snapshot()
    try:
        step = await step_logic.step(command_of(reply), trial, environment=sandbox, pending=reply)
    finally:
        await sandbox.restore(saved)
        step_logic.host_mirror.unlink(missing_ok=True)
    result = {"role": "tool", "content": step.render()}
    return make_edit(messages, [reply, result], trial if step.ctx_changed else None, protect=step_logic.protect)
