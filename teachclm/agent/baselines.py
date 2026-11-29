"""Harness-side context strategies for the M5 baselines: Truncate, Summarize, Mem1Loop.

These are pure functions over OpenAI-style message lists (or, for MEM1, a small state), so
they are testable without the agent loop. Thin Policy wrappers that plug them into
`teachclm.agent.policies` come once the Policy interface lands.

Conventions:
- `messages[:PINNED]` is the system prompt and the task; it is never dropped or summarized.
- A *turn* is an assistant message plus the observations (tool / user messages) that follow it.
  Strategies drop or summarize whole turns, so a tool result never loses its tool call.
- `count(messages) -> int` gives the prompt tokens of a message list as the model sees it.
- `lm(messages) -> (text, prompt_tokens, completion_tokens)` is one plain LM call.

Mem1Loop follows MEM1 (github.com/MIT-MI/MEM1, Mem1/inference/data_pipelines.py): the model
keeps a running summary in <think>, and each turn's context is only the original prompt plus
the latest response and the newest <information>. MEM1 continues a partial *assistant*
message and its tags clash with Qwen's own <think> reasoning parser, so a Mem1Loop policy must
call the model through the raw completions API on a rendered prompt, not chat completions.
"""

from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

Message = dict[str, Any]
CountFn = Callable[[list[Message]], int]
LmFn = Callable[[list[Message]], tuple[str, int, int]]

PINNED = 2  # system prompt + task


def turn_groups(messages: list[Message], pinned: int = PINNED) -> list[list[Message]]:
    """Split everything after the pinned prefix into turns. A turn starts at an assistant
    message; non-assistant messages before the first one (e.g. an earlier summary) form
    their own group."""
    groups: list[list[Message]] = []
    for m in messages[pinned:]:
        if m.get("role") == "assistant" or not groups:
            groups.append([m])
        else:
            groups[-1].append(m)
    return groups


def _flat(groups: list[list[Message]]) -> list[Message]:
    return [m for g in groups for m in g]


# --------------------------------------------------------------------------------------
# Truncate: drop the oldest turns until the context fits.
# --------------------------------------------------------------------------------------
def truncate(messages: list[Message], cap: int, count: CountFn, pinned: int = PINNED) -> list[Message]:
    """Drop the oldest whole turns until the context is within `cap` tokens. The newest turn
    is always kept (if it alone is too long, the harness's observation cap handles it)."""
    head, groups = messages[:pinned], turn_groups(messages, pinned)
    while len(groups) > 1 and count(head + _flat(groups)) > cap:
        groups.pop(0)
    return head + _flat(groups)


# --------------------------------------------------------------------------------------
# Summarize: near the cap, replace older turns with an LM-written summary.
# --------------------------------------------------------------------------------------
SUMMARY_SYSTEM_PROMPT = """You compress the working memory of an agent that answers several questions with a search tool. Your summary replaces the older part of its transcript, so anything you leave out is lost to the agent.

Write, under these headings:
- Questions: every question in the task, each marked ANSWERED (give the answer and the title of the passage that supports it), PARTIAL (what is known so far), or OPEN.
- Facts found: other facts from search results that an unanswered question may still need, with the passage title.
- Searches tried: queries that returned nothing useful, so they are not repeated.
- Next step: the single most useful thing to do next.

Rules:
- Copy names, dates and numbers exactly as they appear in the passages.
- Do not paste whole passages; keep only the facts.
- Never invent an answer or a fact. If something was not established, say it is unknown.
- Omit a heading if nothing belongs under it."""

SUMMARY_HEADER = "[Summary of earlier work, written when the context got long. Older turns were removed.]\n"


@dataclass
class SummarizeResult:
    messages: list[Message]
    triggered: bool
    aux_prefill_tokens: int = 0  # the summary call's tokens, billed in FLOPs as auxiliary
    aux_gen_tokens: int = 0


def render_transcript(messages: list[Message]) -> str:
    """Readable transcript of messages for the summarizer, keeping actions and observations apart."""
    parts = []
    for m in messages:
        label = m.get("role", "unknown")
        lines = []
        content = m.get("content")
        if isinstance(content, str) and content.strip():
            lines.append(content.strip())
        elif content:
            lines.append(json.dumps(content, ensure_ascii=False))
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            lines.append(f"calls {fn.get('name', '?')}({fn.get('arguments', '')})")
        parts.append(f"[{label}]\n" + ("\n".join(lines) or "(empty)"))
    return "\n\n".join(parts)


async def summarize(
    messages: list[Message],
    cap: int,
    count: CountFn,
    lm: LmFn,
    ratio: float = 0.9,
    keep_recent: int = 2,
    pinned: int = PINNED,
) -> SummarizeResult:
    """Once the context passes `ratio * cap` tokens, summarize every turn except the newest
    `keep_recent` (an earlier summary is folded into the new one) and continue from
    [system, task, summary, recent turns]."""
    if count(messages) <= ratio * cap:
        return SummarizeResult(messages, False)
    head, groups = messages[:pinned], turn_groups(messages, pinned)
    if len(groups) <= keep_recent:
        return SummarizeResult(messages, False)
    old, recent = groups[:-keep_recent], groups[-keep_recent:]
    task = head[-1].get("content", "") if head else ""
    request = [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": f"The agent's task:\n{task}\n\nTranscript to summarize:\n\n{render_transcript(_flat(old))}"},
    ]
    out = lm(request)
    text, prompt_tokens, completion_tokens = (await out) if inspect.isawaitable(out) else out
    if not text.strip():  # failed summary call: bill it, but never replace turns with nothing
        return SummarizeResult(messages, False, prompt_tokens, completion_tokens)
    summary = {"role": "user", "content": SUMMARY_HEADER + text.strip()}
    return SummarizeResult(head + [summary] + _flat(recent), True, prompt_tokens, completion_tokens)


# --------------------------------------------------------------------------------------
# Mem1Loop: MEM1's prompt and context pruning.
# --------------------------------------------------------------------------------------
# Verbatim from Mem1/gen_data/data_process/qa_search_{train,test}_merge_multi.py::make_prefix.
MEM1_PROMPT_TEMPLATE = """You will answer multiple complex questions using iterative reasoning, summarization, and web search.

At each step, you will see the questions, a cumulative summary of relevant information, the current search query, and search results (except in the first step, where only the questions are provided). Your task is to:

1. Perform reasoning and update a cumulative, concise summary within <think> ... </think>. This acts as persistent memory and must include all essential information from previous <think> and <information> tags.

2. Then choose one of the following actions:
   - If any question remains unanswered, issue a single query for one question inside <search> ... </search>. The query should consist of keywords or a short phrase. Only search one question at a time.
   - If all questions are answered, provide the final answers—separated by semicolons—within <answer> answer1; answer2; ... </answer>. The answers must be concise, contain only essential words, and avoid any explanations.

Important:
- Always follow this structure after <information> or the initial questions: <think> ... </think><search> ... </search> or <think> ... </think><answer> ... </answer>.
- Do not search multiple queries or questions simultaneously.

Answer the following questions: {questions}\n"""

MEM1_STOP = ["</search>", "</answer>"]


def mem1_prompt(questions: list[str]) -> str:
    """MEM1's multi-question prompt: each question ends in '?', joined with '; '."""
    qs = [q if q.endswith("?") else q + "?" for q in questions]
    return MEM1_PROMPT_TEMPLATE.format(questions="; ".join(qs))


@dataclass
class Mem1State:
    """MEM1 context. `memory` holds the only kept history: last response + newest <information>.

    MEM1 uses 6 turns for 3 questions; with N questions use a budget that allows at least one
    search per question (e.g. 2N), and the same budget as the other policies."""

    prompt: str
    max_turns: int
    memory: str = ""
    turn: int = 0
    history: list[str] = field(default_factory=list)  # all responses, for logging only

    @property
    def last_turn(self) -> bool:
        return self.turn >= self.max_turns - 1


def mem1_messages(state: Mem1State) -> list[Message]:
    """What the model sees: the prompt as a user message, then (after turn 1) a partial
    assistant message holding `memory` that the model continues."""
    msgs: list[Message] = [{"role": "user", "content": state.prompt}]
    if state.memory:
        msgs.append({"role": "assistant", "content": state.memory})
    return msgs


def mem1_stop(state: Mem1State) -> list[str]:
    """MEM1 only allows answering on the last turn."""
    return ["</answer>"] if state.last_turn else list(MEM1_STOP)


def mem1_close_tag(text: str, stop_reason: str | None) -> str:
    """APIs drop the stop string from the output; MEM1 appends it back."""
    if stop_reason in MEM1_STOP and not text.rstrip().endswith(stop_reason):
        return text + stop_reason
    return text


def mem1_parse_action(response: str) -> tuple[str, Any] | None:
    """('search', query) or ('answer', [answers]) or None, checked in MEM1's order."""
    if "<search>" in response and "</search>" in response:
        return "search", re.findall(r"<search>(.*?)</search>", response, re.DOTALL)[0].strip()
    if "<answer>" in response and "</answer>" in response:
        answer = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL)[0].strip()
        return "answer", [a.strip() for a in answer.split(";")]
    return None


def mem1_format_docs(docs: list[dict[str, Any]]) -> str:
    """MEM1's passage format, from our retriever's {"title", "text"} results."""
    return "".join(f"Doc {i + 1}(Title: {d['title']}) {d['text']}\n" for i, d in enumerate(docs))


def mem1_hint(state: Mem1State) -> str:
    left = state.max_turns - state.turn - 1
    if left > 1:
        return f"[HINT]You have {left} turns left.[/HINT]"
    return f"[HINT]You have {left} turn left. You must answer the question now.[/HINT]"


def mem1_next(state: Mem1State, response: str, docs: list[dict[str, Any]]) -> Mem1State:
    """After a search: drop everything older, keep this response + the new <information>."""
    info = f"<information>\n{mem1_hint(state)}\n{mem1_format_docs(docs)}\n</information>"
    return Mem1State(
        prompt=state.prompt,
        max_turns=state.max_turns,
        memory=response + info,
        turn=state.turn + 1,
        history=state.history + [response],
    )
