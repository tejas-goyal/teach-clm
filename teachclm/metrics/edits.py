"""Context edits as records: what the model saw, what it ran, and what the context became.

    uv run python -m teachclm.metrics.edits runs/m2/slice1            # writes runs/m2/slice1/edits.jsonl
    uv run python -m teachclm.metrics.edits runs/m2/slice1 --show 2   # also prints 2 edits per trial

`make_edit` is the core: (before, reply, after) -> Edit, with no I/O, so an agent loop or RL code
can call it live. `read_run` feeds it from a saved ClmAgent run directory.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from clm_harness.agent_trajectory_format.harness_export import read_snapshots
from clm_harness.context_env.env import TRIVIAL_EDIT_FRACTION, TRIVIAL_EDIT_TOKENS
from clm_harness.context_utils.context_string import content_text, parse_back, render_editable
from clm_harness.utils.tokens import count_tokens

Message = dict[str, Any]
Change = tuple[str, list[str], list[str]]

PROTECT = 2  # system prompt + task: pinned by the harness, never editable

_TURN_NUMBER = re.compile(r"^\[\[CTX_TURN\s+\d+\s+", re.M)
_EXIT = "\n\n(exit_code="
_SHOWN_BUDGET = re.compile(r"\[context: ~\d+/(\d+) tokens")
_RECEIPT = re.compile(r"\[LIVE_CTX_MAIN\.txt: edit [^\]]*?~\d+->(\d+) tokens")


@dataclass
class Edit:
    """One LM call that touched the context file."""

    outcome: str             # "applied", "rejected" (it grew the context) or "no_change"
    tokens_before: int       # context the model saw, on the harness's ruler (see make_edit)
    tokens_after: int        # context after the turn; equals tokens_before unless applied
    turns_before: int        # editable turns
    turns_after: int
    reasoning: str
    command: str
    output: str              # the tool result, including the harness's receipt
    removed: list[str]       # spans of text the edit took out
    added: list[str]         # spans of text the edit put in
    trivial: bool            # applied, but below the harness's bar for a real edit
    had_output: bool         # the command also printed something
    tokens_sent: int | None = None     # prompt tokens the server counted for this call, if recorded
    budget: int | None = None          # the context budget the harness shows the model
    budget_used: float | None = None   # tokens_sent / budget (tokens_before if the server count is unknown)
    trial: str = ""
    call: int = -1           # LM call index: before = snapshot `call`, after is in snapshot `call + 1`
    labels: dict[str, Any] = field(default_factory=dict)   # anything added later: oracle, teacher score, tag
    before: list[Message] = field(default_factory=list, repr=False)
    after: list[Message] = field(default_factory=list, repr=False)

    @property
    def grew(self) -> bool:
        return self.tokens_after > self.tokens_before

    @property
    def compression(self) -> float:
        return round(self.tokens_before / max(self.tokens_after, 1), 2)

    def to_json(self) -> dict[str, Any]:
        """The record without the two full contexts, which the snapshots already hold."""
        out = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("before", "after")}
        return {**out, "grew": self.grew, "compression": self.compression}

    def changes(self, protect: int = PROTECT) -> list[Change]:
        """The edit as an ordered line diff with the unchanged stretches included, for display."""
        return diff_lines(context_text(_round_trip(self.before, protect), protect),
                          context_text(self.after, protect))


def context_text(messages: list[Message], protect: int = PROTECT) -> str:
    """The editable context as the model's file shows it, minus turn numbers.

    Deleting a turn renumbers every later header, which a diff would report as a change."""
    return _TURN_NUMBER.sub("[[CTX_TURN ", render_editable(messages, protect))


def diff_lines(before: str, after: str) -> list[Change]:
    """Ordered line diff: (op, lines before, lines after), op in equal / delete / insert / replace."""
    a, b = before.splitlines(), after.splitlines()
    opcodes = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return [(op, a[i1:i2], b[j1:j2]) for op, i1, i2, j1, j2 in opcodes]


def diff_text(before: str, after: str) -> tuple[list[str], list[str]]:
    """The spans removed from `before` and the spans added in `after`.

    Blank lines at the edges of a span are dropped, and so are spans that are only blank lines."""
    changes = diff_lines(before, after)
    removed = ["\n".join(old).strip("\n") for op, old, _ in changes if op in ("delete", "replace")]
    added = ["\n".join(new).strip("\n") for op, _, new in changes if op in ("insert", "replace")]
    return [s for s in removed if s.strip()], [s for s in added if s.strip()]


def _round_trip(messages: list[Message], protect: int) -> list[Message]:
    """`messages` as the harness holds them once any edit is applied: rendered, then parsed back."""
    return parse_back(render_editable(messages, protect), messages[:protect])


def command_of(msg: Message) -> str:
    """The bash command an assistant turn issued, or "" if it issued none."""
    for call in msg.get("tool_calls") or []:
        args = (call.get("function") or {}).get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return args
        if isinstance(args, dict):
            return str(args.get("command") or "")
    return ""


def make_edit(
    before: list[Message],
    reply: list[Message],
    after: list[Message] | None = None,
    *,
    protect: int = PROTECT,
    budget: int | None = None,
    tokens_sent: int | None = None,
    trial: str = "",
    call: int = -1,
) -> Edit:
    """One edit turn as a record.

    `before` is the message list the model was sent. `reply` is its assistant turn followed by the
    tool result. `after` is the context once the harness applied the edit, without `reply`; None
    means nothing was applied.

    Applying an edit sends the whole context through render -> parse_back, which drops tool-call
    structure and merges same-role turns even where the model changed nothing. `before` goes
    through the same round trip first, so only the model's change shows up in the diff.

    `tokens_sent` is the server's prompt token count for the call. The budget is enforced on that
    scale, and the harness's own counter (tokens_before) reads lower, so pass it when it is known.
    """
    baseline = _round_trip(before, protect)
    result = baseline if after is None else after
    tokens_before, tokens_after = count_tokens(baseline)[0], count_tokens(result)[0]
    removed, added = ([], []) if after is None else diff_text(
        context_text(baseline, protect), context_text(result, protect))

    output = next((str(m.get("content") or "") for m in reply[1:] if m.get("role") == "tool"), "")
    outcome = "applied" if after is not None else "rejected" if "edit REJECTED" in output else "no_change"
    editable = max(tokens_before - count_tokens(before[:protect])[0], 1)
    bar = max(TRIVIAL_EDIT_TOKENS, int(TRIVIAL_EDIT_FRACTION * editable))
    if budget is None and (shown := _SHOWN_BUDGET.search(output)):
        budget = int(shown.group(1))
    printed = output.rpartition(_EXIT)[0] if _EXIT in output else output

    assistant = reply[0] if reply else {}
    return Edit(
        outcome=outcome,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        turns_before=len(baseline) - protect,
        turns_after=len(result) - protect,
        reasoning="\n".join(p for p in (assistant.get("reasoning_content"),
                                        content_text(assistant.get("content"))) if p),
        command=command_of(assistant),
        output=output,
        removed=removed,
        added=added,
        trivial=after is not None and abs(tokens_before - tokens_after) < bar,
        had_output=printed.strip() not in ("", "(no output)"),
        tokens_sent=tokens_sent,
        budget=budget,
        budget_used=round((tokens_sent or tokens_before) / budget, 3) if budget else None,
        trial=trial,
        call=call,
        before=before,
        after=result,
    )


# ------------------------------------------------------------------ saved runs

def _same(a: Message, b: Message) -> bool:
    keys = ("role", "content", "tool_calls", "tool_call_id")
    return all(a.get(k) == b.get(k) for k in keys)


def _extends(cur: list[Message], nxt: list[Message]) -> bool:
    return len(nxt) >= len(cur) and all(_same(a, b) for a, b in zip(cur, nxt))


def split_reply(snapshot: list[Message]) -> tuple[list[Message], list[Message]] | None:
    """(context, reply) of the snapshot taken after a turn.

    The reply is the last assistant turn that carries a tool call, with its tool results; only
    user or system messages (the next task message, harness notices) may follow it. parse_back
    never produces tool calls, so right after an edit that turn is the edit itself.
    """
    end = len(snapshot)
    while end and snapshot[end - 1].get("role") in ("user", "system"):
        end -= 1
    start = end
    while start and snapshot[start - 1].get("role") == "tool":
        start -= 1
    j = start - 1
    if j < 0 or snapshot[j].get("role") != "assistant" or not snapshot[j].get("tool_calls"):
        return None
    return snapshot[:j], snapshot[j:end]


def sent_tokens(agent_dir: Path | str) -> list[int] | None:
    """Prompt tokens the server counted for each LM call, or None if the run did not record them."""
    path = Path(agent_dir) / "trajectory.ctx.json"
    if not path.is_file():
        return None
    steps = [step for segment in json.loads(path.read_text())["segments"]
             for step in segment["steps"] if step.get("source") == "agent"]
    counts = [(step.get("metrics") or {}).get("prompt_tokens") for step in steps]
    return counts if counts and all(isinstance(c, int) for c in counts) else None


def read_run(agent_dir: Path | str) -> tuple[list[Edit], list[int]]:
    """The edits of one ClmAgent run, from its `agent/` log directory.

    Also returns the calls after which the context changed without an edit (the harness rolled
    turns back, or the reply is gone). Those are not edits.
    """
    agent_dir = Path(agent_dir)
    snapshots = read_snapshots(agent_dir)  # one per LM call, then the final context
    calls = [t for t in json.loads((agent_dir / "timing.json").read_text()) if "llm_s" in t]
    # A call that raised (context overflow) has a snapshot but no timing entry; it is the last one.
    if len(snapshots) - len(calls) not in (1, 2):
        raise ValueError(f"{agent_dir}: {len(snapshots)} snapshots for {len(calls)} timed LM calls")

    sent = sent_tokens(agent_dir)
    if sent is not None and len(sent) != len(calls):
        sent = None  # cannot be matched to calls one to one
    edits: list[Edit] = []
    harness_rewrites: list[int] = []
    for k, timing in enumerate(calls):
        cur, nxt = snapshots[k], snapshots[k + 1]
        applied = bool(timing.get("ctx_synced"))
        if not applied and not _extends(cur, nxt):
            harness_rewrites.append(k)
            continue
        if not (applied or timing.get("ctx_touched")):
            continue
        split = split_reply(nxt)
        if split is None:
            harness_rewrites.append(k)
            continue
        context, reply = split
        edits.append(make_edit(cur, reply, context if applied else None,
                               tokens_sent=sent[k] if sent else None,
                               trial=agent_dir.parent.name, call=k))
    return edits, harness_rewrites


def check_against_harness(agent_dir: Path | str, edits: list[Edit]) -> list[str]:
    """Disagreements between the extracted edits and what the harness logged about the same run."""
    usage = json.loads((Path(agent_dir) / "usage.json").read_text())
    applied = [e for e in edits if e.outcome == "applied"]
    counts = {
        "n_ctx_syncs": len(applied),
        "n_ctx_syncs_real": sum(not e.trivial for e in applied),
        "n_ctx_rejected": sum(e.outcome == "rejected" for e in edits),
    }
    problems = [f"{key}: extracted {got}, harness logged {usage[key]}"
                for key, got in counts.items() if key in usage and usage[key] != got]
    for e in applied:
        receipt = _RECEIPT.search(e.output)
        if receipt is None:
            problems.append(f"call {e.call}: applied edit has no receipt")
        elif int(receipt.group(1)) != e.tokens_after:
            problems.append(f"call {e.call}: {e.tokens_after} tokens after, receipt says {receipt.group(1)}")
    return problems


def find_runs(path: Path | str) -> list[Path]:
    """Every ClmAgent log directory under `path`."""
    return sorted(p.parent for p in Path(path).rglob("timing.json")
                  if (p.parent / "context_snapshots").is_dir())


# ------------------------------------------------------------------------ CLI

def _clip(text: str, limit: int = 300) -> str:
    text = text.strip()
    return text if len(text) <= limit else f"{text[:limit]} ... [{len(text) - limit} more chars]"


def _show(e: Edit) -> str:
    lines = [f"--- {e.trial} call {e.call}: {e.tokens_before} -> {e.tokens_after} tokens "
             f"({e.compression}x), {e.turns_before} -> {e.turns_after} turns",
             f"reasoning: {_clip(e.reasoning)}", f"command:   {_clip(e.command, 500)}"]
    lines += [f"removed:   {_clip(s)}" for s in e.removed[:3]]
    lines += [f"added:     {_clip(s)}" for s in e.added[:3]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract context edits from ClmAgent runs.")
    parser.add_argument("path", type=Path, help="a runs folder, a trial folder or an agent/ folder")
    parser.add_argument("--out", type=Path, help="default: <path>/edits.jsonl")
    parser.add_argument("--show", type=int, default=0, help="print this many applied edits per trial")
    args = parser.parse_args(argv)

    runs = find_runs(args.path)
    if not runs:
        parser.error(f"no ClmAgent runs under {args.path}")
    out = args.out or args.path / "edits.jsonl"
    failed = False
    print(f"{'trial':34} {'applied':>7} {'real':>5} {'rejected':>8} {'no_change':>9} "
          f"{'rewrites':>8} {'median x':>8}  harness")
    with out.open("w", encoding="utf-8") as f:
        for run in runs:
            edits, rewrites = read_run(run)
            problems = check_against_harness(run, edits)
            failed |= bool(problems)
            f.writelines(json.dumps(e.to_json(), ensure_ascii=False) + "\n" for e in edits)
            applied = [e for e in edits if e.outcome == "applied"]
            real = [e for e in applied if not e.trivial]
            median = f"{statistics.median(e.compression for e in real):.2f}" if real else "-"
            print(f"{run.parent.name:34} {len(applied):7} {len(real):5} "
                  f"{sum(e.outcome == 'rejected' for e in edits):8} "
                  f"{sum(e.outcome == 'no_change' for e in edits):9} {len(rewrites):8} {median:>8}  "
                  f"{'ok' if not problems else 'MISMATCH: ' + '; '.join(problems)}")
            for e in applied[:args.show]:
                print(_show(e))
    print(f"wrote {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
