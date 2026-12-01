"""Headroom check: a stronger model writes the turns where the harness tells the agent to compact.

How far can accuracy rise if the edits are good? Run the usual episode, but whenever the last
message is the harness's urgent reminder ("compact this turn, do nothing else"), the reply comes
from a Claude model. It gets what the agent gets (system prompt, task, the context file as it is on
disk, the reminder), is told to use only what is in the context, and must answer with one `bash`
command. Every other turn is the served model's.

    use_editor(agent, "claude-sonnet-5-5", api_key)      # before run_episode

The served model is still called on those turns: the harness sizes the budget from the server's
token count, which only that call gives, and its reply is logged next to the editor's
(`<logs>/editor.jsonl`), so the two can be compared turn by turn.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from clm_harness.clm_agent.harness import ClmAgent
from clm_harness.context_utils.context_string import render_editable
from clm_harness.utils.tool_schemas import BASH_TOOL

from teachclm.metrics.edits import Message, command_of

URGENT = "CONTEXT BUDGET NUDGE (URGENT)"

EDITOR_NOTE = """\
You are standing in for the agent for this one turn only. The harness has told the agent to compact its \
context now. Do that, and nothing else: one `bash` command that rewrites the context file so that it keeps \
what the task still needs (facts with the ids of the documents they came from, candidates ruled out and why, \
the queries already tried, what to do next) and drops the rest. Use only what is in the context: do not add \
facts, guesses or answers from your own knowledge, and do not search. The agent continues from your note."""


def wants_edit(messages: list[Message]) -> bool:
    """The harness's urgent reminder is the last thing in the context."""
    last = messages[-1] if messages else {}
    return last.get("role") == "user" and str(last.get("content") or "").startswith(URGENT)


def editor_messages(messages: list[Message], protect: int) -> list[Message]:
    """The agent's view as two plain messages: the protected turns (system prompt, task, and the
    harness's rollback ledger if there is one), then the editable context as the file shows it."""
    system = str(messages[0].get("content") or "") + "\n\n" + EDITOR_NOTE
    pinned = "\n\n".join(str(m.get("content") or "") for m in messages[1:protect])
    user = (f"{pinned}\n\n<context_file path=\"/tmp/.live_ctx/LIVE_CTX_MAIN.txt\">\n"
            f"{render_editable(messages, protect)}\n</context_file>\n\n{messages[-1].get('content')}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def use_editor(agent: ClmAgent, model: str, api_key: str, spent: dict[str, int] | None = None) -> None:
    """Make `agent` hand the turns after an urgent reminder to the Claude model `model`."""
    import litellm

    served = super(type(agent), agent)._query_with_retry      # upstream's own call to the served model
    log = Path(agent.logs_dir) / "editor.jsonl"

    async def lm(name: str, messages: list[Message]) -> Any:
        response = await served(name, messages)
        if not wants_edit(messages):
            return response
        reply = await litellm.acompletion(
            model=f"anthropic/{model}", api_key=api_key, messages=editor_messages(messages, agent._ctx.protect),
            tools=[BASH_TOOL], max_tokens=4096, num_retries=6, timeout=600)     # this model refuses a forced tool
        own, theirs = response.choices[0].message, reply.choices[0].message
        record = {"served_command": command_of(own.model_dump())[:400],
                  "editor_command": command_of(theirs.model_dump())[:4000],
                  "editor_input_tokens": reply.usage.prompt_tokens, "editor_output_tokens": reply.usage.completion_tokens}
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if spent is not None:
            spent["turns"] += 1
            spent["input"] += reply.usage.prompt_tokens or 0
            spent["output"] += reply.usage.completion_tokens or 0
        if theirs.tool_calls:                # otherwise the served model's own reply stands
            own.content, own.tool_calls = theirs.content or "", theirs.tool_calls
            if hasattr(own, "reasoning_content"):
                own.reasoning_content = None
        return response

    agent.lm = lm
