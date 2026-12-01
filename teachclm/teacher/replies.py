"""Score the replies sampled from one BrowseComp-Plus context: the reward of a training group.

    scored = await score_replies(context, question, oracle, replies, teacher, tool_env)

`context` is a group point (its `messages`, the server's `prompt_tokens` for them, the search and
read `commands` run so far). `replies` are assistant messages sampled from it. Each reply is turned
into what it would do: an edit command is really run, through upstream's step logic, on a copy of
the context in a Modal sandbox. Then the teacher scores it (see score.py):

    an applied edit                      space x retention x faithfulness
    a submitted answer                   1 if right, else 0
    anything else                        0
    the grader gave no usable verdict    total None: leave the reply out

The group pilot and the reward service for training both call this, so they score alike.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from teachclm.metrics.edits import command_of, context_text
from teachclm.teacher import bcp
from teachclm.teacher.score import NOT_AN_EDIT, Score, Teacher, size_value, space_value

WALL = 26624            # the budget less the harness's reserve: where the limit bites
SETUP = "table2"        # budget and step settings for the preview; the reminder setting plays no part in it


_READERS = ("cat ", "head ", "tail ", "wc ", "grep ", "less ", "sed -n ")


def kind_of(command: str) -> str:
    """What a reply's command is, by its text. "edit command" means it may write the context file;
    whether it did is decided by running it. Only a plain read of the file (a reader with no
    redirection, e.g. `cat FILE | head`) is ruled out here: `cat > FILE <<EOF` is the usual edit."""
    text = command.strip()
    if not text:
        return "no command"
    if "LIVE_CTX" in text and not (text.startswith(_READERS) and ">" not in text and "tee " not in text):
        return "edit command"
    if "answer.txt" in command and "Exact Answer" in command:
        return "answer"
    if "bcp_search" in command:
        return "search"
    if "bcp_get_document" in command:
        return "read"
    return "other"


async def score_replies(context: dict[str, Any], question: dict[str, Any], oracle: str, replies: list[dict[str, Any]],
                        teacher: Teacher, tool_env: dict[str, str], audit: bool = False,
                        prototype: bool = False, rule: str = "v4") -> dict[str, Any]:
    """The score of every reply, in order, with its kind and parts, and the facts they were judged on.
    `prototype` also records, for every applied edit, what the candidate reward rules need: the
    share of earlier queries still listed, and the status of each item of work the context recorded."""
    from teachclm.agent.episode import Agent, preview_edit
    from teachclm.agent.sandbox import ModalSandbox
    from teachclm.tasks import browsecomp

    messages = context["messages"]
    kinds = [kind_of(command_of(r)) for r in replies]
    before = context_text(messages)
    edits: dict[int, Any] = {}
    if "edit command" in kinds:
        async with await ModalSandbox.create(browsecomp.IMAGE, browsecomp.WORKDIR, tool_env) as sandbox:
            with tempfile.TemporaryDirectory() as logs:
                agent = Agent(logs_dir=Path(logs), model_name="openai/qwen35-9b", api_base="http://unused",
                              **browsecomp.settings(SETUP))
                await browsecomp.install_tools(sandbox)
                await agent.setup(sandbox)
                agent._ctx.protect = 2                      # the system prompt and the task
                for i, reply in enumerate(replies):
                    if kinds[i] == "edit command":
                        try:
                            edits[i] = await preview_edit(agent, messages, reply, sandbox, context["prompt_tokens"])
                        except Exception as exc:  # noqa: BLE001 - e.g. the command timed out
                            edits[i] = f"{type(exc).__name__}: {exc}"[:200]
    applied = {i: e for i, e in edits.items() if not isinstance(e, str) and e.outcome == "applied"}
    scale = {i: context["prompt_tokens"] / max(e.tokens_before, 1) for i, e in applied.items()}      # the harness's count to the server's
    # Rule v4 (30 Nov): size and the reply's own tokens are charged, and the record is the teacher's
    # list of work done. Rule v3 is the earlier one: space is pass/fail, the record is `bcp.trail`.
    v4 = rule == "v4"
    tokens = [r.get("reply_tokens") or round(len(json.dumps(r, ensure_ascii=False)) / 3.6) for r in replies]
    gate = size_value if v4 else (lambda b, a, _r, w, o: space_value(b, a, w, o))
    buys_room = any(gate(context["prompt_tokens"], round(e.tokens_after * scale[i]), 0, WALL, bcp.OBSERVATION_TOKENS) > 0
                    for i, e in applied.items())
    facts = await teacher.needed_facts(oracle, before) if buys_room else []
    work = await teacher.work_done(before) if (v4 and buys_room) or (prototype and applied) else []

    async def score(i: int) -> tuple[str, Score]:
        if kinds[i] == "answer":
            return "answer", await teacher.score_answer(question["query"], question["answer"], command_of(replies[i])[-1500:])
        edit = edits.get(i)
        if edit is None or isinstance(edit, str) or edit.outcome != "applied":
            label = kinds[i] if edit is None else ("edit command, failed" if isinstance(edit, str) else f"edit command, {edit.outcome}")
            return label, NOT_AN_EDIT
        after = context_text(edit.after)
        result = await teacher.score_edit(facts, before, after, edit.added, task=question["query"],
                                          tokens_before=context["prompt_tokens"], tokens_after=round(edit.tokens_after * scale[i]),
                                          budget=WALL, observation=bcp.OBSERVATION_TOKENS, audit=audit,
                                          checks=[] if v4 else [bcp.trail(before, after, context.get("commands", ()))],
                                          work=work if v4 else None, reply_tokens=tokens[i] if v4 else 0)
        result.details["added"] = edit.added[:6]
        result.details["tokens_after"] = round(edit.tokens_after * scale[i])
        result.details["tokens_before"] = context["prompt_tokens"]
        if prototype and not v4:
            kept = await teacher.retention(work, after, question["query"]) if work else {"facts": []}
            result.details["prototype"] = {
                "queries": bcp.queries_kept(before, after, context.get("commands", ())),
                "work": None if kept is None else [f["status"] for f in kept["facts"]], "note_chars": len(after)}
        return ("applied edit" if result.total is not None else "no verdict"), result

    import asyncio

    scored = await asyncio.gather(*(score(i) for i in range(len(replies))))
    return {"n_facts": len(facts), "facts": facts, "work": work,
            "replies": [{**s.to_json(), "kind": label, "command": command_of(replies[i])[:300]} for i, (label, s) in enumerate(scored)]}
