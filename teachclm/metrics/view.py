"""Edits as a page: each edit's reasoning, command, harness reply, and the before/after as one diff.

    uv run python -m teachclm.metrics.view runs/m2/slice1 --open     # writes runs/m2/slice1/edits.html

`render_page` takes Trial objects built from Edit records, so code that makes edits live (an agent
loop, RL) can call it without a run directory. `load_trial` builds a Trial from a saved ClmAgent run.
The page is one self-contained file: no server, no network, no dependencies beyond the extractor.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import statistics
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clm_harness.agent_trajectory_format.harness_export import read_snapshots
from clm_harness.context_utils.context_string import content_text
from clm_harness.utils.tokens import count_tokens

from teachclm.metrics.edits import PROTECT, Edit, Message, find_runs, read_run, sent_tokens

CONTEXT = 3   # unchanged lines kept visible on each side of a change
FOLD = 8      # a removed or added block longer than this is folded after its first HEAD lines
HEAD = 4

_TURN = re.compile(r"^\[\[CTX_TURN role=(\w+)\]\]$")


@dataclass
class Trial:
    """One rollout and what the page shows about it. Only `name` and `edits` are required."""

    name: str
    edits: list[Edit]
    sizes: list[int] = field(default_factory=list)       # tokens sent on each LM call, for the chart
    budget: int | None = None
    prefix: list[Message] = field(default_factory=list)  # system prompt and task
    result: dict[str, Any] = field(default_factory=dict)  # the grader's output
    rewrites: list[int] = field(default_factory=list)    # calls where the harness rewrote the context


def load_trial(agent_dir: Path | str) -> Trial:
    """A saved ClmAgent run, from its `agent/` log directory."""
    agent_dir = Path(agent_dir)
    edits, rewrites = read_run(agent_dir)
    snapshots = read_snapshots(agent_dir)
    reward = agent_dir.parent / "verifier" / "reward.json"
    return Trial(
        name=agent_dir.parent.name,
        edits=edits,
        sizes=sent_tokens(agent_dir) or [count_tokens(m)[0] for m in snapshots[:-1]],
        budget=next((e.budget for e in edits if e.budget), None),
        prefix=snapshots[0][:PROTECT] if snapshots else [],
        result=json.loads(reward.read_text()) if reward.is_file() else {},
        rewrites=rewrites,
    )


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


# ------------------------------------------------------------------ the diff

class _Blocks:
    """Collects diff lines into <pre> blocks of one kind, with turn labels between them."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self._kind = ""
        self._lines: list[str] = []
        self.role = ""          # role of the turn the current line belongs to
        self.orphan = False     # the turn's label is hidden (folded away), so repeat it

    def flush(self) -> None:
        if self._lines:
            self.parts.append(f'<pre class="{self._kind}">' + "\n".join(self._lines) + "</pre>")
        self._lines = []

    def raw(self, markup: str) -> None:
        self.flush()
        self.parts.append(markup)

    def line(self, kind: str, text: str, marked: str | None = None) -> None:
        """One diff line; `marked` is its ready-made HTML when part of it is highlighted."""
        sign = {"eq": " ", "del": "−", "add": "+"}[kind]
        turn = _TURN.match(text)
        if turn:
            self.role, self.orphan = turn.group(1), False
            note = {"eq": "", "del": " · removed", "add": " · added"}[kind]
            self.raw(f'<div class="turn {kind}">{esc(self.role)}{note}</div>')
            return
        if self.orphan and self.role:
            self.raw(f'<div class="turn eq">{esc(self.role)} · continued</div>')
            self.orphan = False
        if kind != self._kind:
            self.flush()
            self._kind = kind
        self._lines.append(f"{sign} {marked if marked is not None else esc(text)}")

    def lines(self, kind: str, texts: list[str], marked: dict[int, str] | None = None) -> None:
        for i, text in enumerate(texts):
            self.line(kind, text, (marked or {}).get(i))

    def fold(self, kind: str, texts: list[str], summary: str) -> None:
        """`texts` behind a click. Roles seen inside still update, so later labels stay right."""
        inner = _Blocks()
        inner.role = self.role
        inner.lines(kind, texts)
        inner.flush()
        self.role = inner.role
        self.orphan = kind == "eq"
        self.raw(f'<details class="fold {kind}"><summary>{summary}</summary>{"".join(inner.parts)}</details>')

    def markup(self) -> str:
        self.flush()
        return "".join(self.parts)


def _tidy(lines: list[str]) -> list[str]:
    """Drop the blank separator line the context file puts before each turn label."""
    return [line for i, line in enumerate(lines)
            if line.strip() or not (i + 1 == len(lines) or _TURN.match(lines[i + 1]))]


def _strip_blank(lines: list[str]) -> list[str]:
    """`lines` without the blank ones at either end."""
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return lines[start:end]


def _mark_pair(old: str, new: str) -> tuple[str, str] | None:
    """Both lines with the part that differs highlighted, if they share enough to be one line rewritten."""
    start = len(os.path.commonprefix([old, new]))
    end = len(os.path.commonprefix([old[start:][::-1], new[start:][::-1]]))
    if start + end < 8 or start + end < 0.3 * min(len(old), len(new)):
        return None

    def wrap(text: str) -> str:
        middle = text[start:len(text) - end]
        return esc(text[:start]) + (f"<mark>{esc(middle)}</mark>" if middle else "") + esc(text[len(text) - end:])

    return wrap(old), wrap(new)


def _marks(old: list[str], new: list[str]) -> tuple[dict[int, str], dict[int, str]]:
    """Line pairs worth highlighting: index by index when the counts match, else first and last."""
    if len(old) == len(new):
        pairs = [(i, i) for i in range(len(old))]
    else:
        pairs = list({(0, 0), (len(old) - 1, len(new) - 1)})
    old_marked: dict[int, str] = {}
    new_marked: dict[int, str] = {}
    for i, j in pairs:
        if _TURN.match(old[i]) or _TURN.match(new[j]) or i in old_marked or j in new_marked:
            continue
        if (pair := _mark_pair(old[i], new[j])) is not None:
            old_marked[i], new_marked[j] = pair
    return old_marked, new_marked


def _changed(out: _Blocks, kind: str, texts: list[str], marked: dict[int, str]) -> None:
    word = "removed" if kind == "del" else "added"
    if len(texts) <= FOLD:
        out.lines(kind, texts, marked)
        return
    last = len(texts) - 1
    hidden = texts[HEAD:last] if last in marked else texts[HEAD:]   # a highlighted last line stays visible
    out.lines(kind, texts[:HEAD], marked)
    out.fold(kind, hidden, f"{len(hidden):,} more {word} lines")
    if last in marked:
        out.line(kind, texts[last], marked[last])


def diff_markup(edit: Edit) -> str:
    """The before and after of an applied edit as one diff. Empty if no text changed."""
    changes = [(op, _tidy(old), _tidy(new)) for op, old, new in edit.changes()]
    changes = [c for c in changes if c[1] or c[2]]
    if all(op == "equal" for op, _, _ in changes):
        return ""
    out = _Blocks()
    for n, (op, old, new) in enumerate(changes):
        if op == "equal":
            head = 0 if n == 0 else CONTEXT
            tail = 0 if n == len(changes) - 1 else CONTEXT
            if len(old) <= head + tail + 1:
                out.lines("eq", old)
            else:
                hidden = old[head:len(old) - tail]
                turns = sum(bool(_TURN.match(line)) for line in hidden)
                out.lines("eq", old[:head])
                out.fold("eq", hidden, f"{len(hidden):,} unchanged lines"
                         + (f" · {turns} turn{'s' if turns != 1 else ''}" if turns else ""))
                out.lines("eq", old[len(old) - tail:] if tail else [])
            continue
        old, new = _strip_blank(old), _strip_blank(new)
        old_marked, new_marked = _marks(old, new) if old and new else ({}, {})
        if old:
            _changed(out, "del", old, old_marked)
        if new:
            _changed(out, "add", new, new_marked)
    return out.markup()


# ----------------------------------------------------------------- the chart

def _nice_step(raw: float) -> float:
    """The smallest of 1, 2, 2.5, 5 x 10^k that is at least `raw`."""
    if raw <= 0:
        return 1
    scale = 10 ** math.floor(math.log10(raw))
    return next(m * scale for m in (1, 2, 2.5, 5, 10) if m * scale >= raw)


def chart_markup(trial: Trial, tid: str) -> str:
    """Context size per LM call as a line, a tick under the axis for each applied edit, and the budget."""
    sizes = trial.sizes
    if not sizes:
        return ""
    w, h, x0, x1, y0 = 920, 214, 52, 904, 14
    y1 = h - 46
    step = _nice_step(max(max(sizes), trial.budget or 0) / 4)
    top = math.ceil(max(max(sizes), trial.budget or 0) / step) * step

    def x(call: int) -> float:
        return round(x0 + (x1 - x0) * (call / (len(sizes) - 1) if len(sizes) > 1 else 0), 1)

    def y(tokens: float) -> float:
        return round(y1 - (y1 - y0) * tokens / top, 1)

    def tokens_label(value: float) -> str:
        return f"{value / 1000:g}K" if top >= 10_000 and value else f"{value:,.0f}"

    parts = [f'<svg viewBox="0 0 {w} {h}" tabindex="0" role="img" aria-label="Context tokens sent on each '
             f'of {len(sizes)} LM calls; use the arrow keys to read values">']
    value = 0.0
    while value <= top + 1e-9:
        parts.append(f'<line class="{"base" if value == 0 else "grid"}" x1="{x0}" x2="{x1}" y1="{y(value)}" y2="{y(value)}"/>'
                     f'<text class="tick" x="{x0 - 8}" y="{y(value) + 4}" text-anchor="end">{tokens_label(value)}</text>')
        value += step
    call_step = max(1, int(_nice_step(len(sizes) / 6)))
    for call in range(0, len(sizes), call_step):
        parts.append(f'<text class="tick" x="{x(call)}" y="{y1 + 36}" text-anchor="middle">{call}</text>')
    if trial.budget:
        parts.append(f'<line class="budget" x1="{x0}" x2="{x1}" y1="{y(trial.budget)}" y2="{y(trial.budget)}"/>'
                     f'<text class="tick" x="{x0 + 6}" y="{y(trial.budget) - 5}">budget {trial.budget:,}</text>')
    points = " ".join(f"{x(i)},{y(v)}" for i, v in enumerate(sizes))
    parts.append(f'<polygon class="wash" points="{x0},{y1} {points} {x(len(sizes) - 1)},{y1}"/>'
                 f'<polyline class="series" points="{points}"/>')
    applied = {e.call: e for e in trial.edits if e.outcome == "applied" and 0 <= e.call < len(sizes)}
    parts.append(f'<text class="tick" x="{x0 - 8}" y="{y1 + 19}" text-anchor="end">edits</text>')
    parts += [f'<rect class="rug" x="{x(call) - 1}" y="{y1 + 11}" width="2" height="8"/>' for call in applied]
    parts.append(f'<line class="cross" y1="{y0}" y2="{y1}" style="display:none"/>'
                 '<circle class="dot" r="4" style="display:none"/></svg>')

    data = {"sizes": sizes, "w": w, "x0": x0, "x1": x1, "y0": y0, "y1": y1, "top": top,
            "edits": {str(call): {"id": f"{tid}-c{call}",
                                  "text": f"edit applied: {e.tokens_before:,} → {e.tokens_after:,} (harness count)"}
                      for call, e in applied.items()}}
    rows = "".join(
        f"<tr><td>{i}</td><td>{v:,}</td><td>"
        + (f'<a href="#{tid}-c{i}">{applied[i].tokens_before:,} → {applied[i].tokens_after:,}</a>' if i in applied else "")
        + "</td></tr>" for i, v in enumerate(sizes))
    return (f'<figure class="chart" data-chart="{esc(json.dumps(data))}">'
            f"<figcaption><b>Context sent per LM call</b> · tokens as the server counts them · "
            f"a tick under the axis marks an applied edit</figcaption>{''.join(parts)}"
            '<div class="tip" hidden></div>'
            '<details class="more"><summary>Table view</summary><table class="plain"><thead><tr><th>LM call</th>'
            f"<th>Tokens sent</th><th>Edit (harness count)</th></tr></thead><tbody>{rows}</tbody></table></details></figure>")


# ------------------------------------------------------------------ the page

def _clip(text: str, limit: int) -> str:
    """Text in a <pre>, with anything past `limit` characters behind a click."""
    text = text.strip()
    if len(text) <= limit:
        return f"<pre>{esc(text)}</pre>"
    cut = text.rfind("\n", 0, limit)
    cut = cut if cut > limit // 2 else limit
    return (f"<pre>{esc(text[:cut])}</pre><details class=\"more\"><summary>{len(text) - cut:,} more characters"
            f"</summary><pre>{esc(text[cut:].lstrip(chr(10)))}</pre></details>")


def _attrs(e: Edit) -> str:
    labels = " ".join(f"{k}={v}" for k, v in e.labels.items())
    return (f'data-outcome="{e.outcome}" data-trivial="{int(e.trivial)}" data-grew="{int(e.grew)}" '
            f'data-call="{e.call}" data-x="{e.compression}" data-budget="{e.budget_used or 0}" data-labels="{esc(labels)}"')


def _flags(e: Edit) -> str:
    flags = [name for name, on in (("trivial", e.trivial), ("grew", e.grew), ("printed output", e.had_output)) if on]
    return ("".join(f'<span class="flag">{name}</span>' for name in flags)
            + "".join(f'<span class="label">{esc(k)} = {esc(v)}</span>' for k, v in e.labels.items()))


def _budget(e: Edit) -> str:
    if e.budget_used is None:
        return ""
    percent = round(e.budget_used * 100)
    return (f'<span class="meter" role="img" aria-label="{percent}% of budget"><i style="width:{min(percent, 100)}%"></i></span>'
            f'<span class="muted">{percent}% of budget</span>')


def card_markup(e: Edit, tid: str) -> str:
    sections = [("Reasoning", _clip(e.reasoning, 700) if e.reasoning.strip() else '<p class="muted">none recorded</p>'),
                ("Command", _clip(e.command, 1400)), ("Harness reply", _clip(e.output, 500))]
    if e.outcome == "applied":
        diff = diff_markup(e)
        sections.append(("Change", f'<div class="diff">{diff}</div>' if diff
                         else '<p class="muted">No visible text change (whitespace only).</p>'))
    body = "".join(f"<section><h4>{name}</h4>{markup}</section>" for name, markup in sections)
    size = (f"<b>{e.tokens_before:,} → {e.tokens_after:,}</b> tokens <span class=\"muted\">({e.compression}x) · "
            f"{e.turns_before} → {e.turns_after} turns</span>" if e.outcome == "applied"
            else f"<b>{e.tokens_before:,}</b> tokens <span class=\"muted\">· context unchanged</span>")
    return (f'<article class="edit" id="{tid}-c{e.call}" {_attrs(e)}><header>'
            f'<a class="call" href="#{tid}-c{e.call}">call {e.call}</a>'
            f'<span class="badge {e.outcome}">{e.outcome.replace("_", " ")}</span>{size}{_budget(e)}{_flags(e)}'
            f"</header>{body}</article>")


def _summary(trial: Trial) -> dict[str, Any]:
    applied = [e for e in trial.edits if e.outcome == "applied"]
    real = [e for e in applied if not e.trivial]
    peak = max(trial.sizes) / trial.budget if trial.sizes and trial.budget else None
    return {
        "reward": trial.result.get("reward"),
        "calls": len(trial.sizes) or None,
        "applied": len(applied),
        "real": len(real),
        "no_change": sum(e.outcome == "no_change" for e in trial.edits),
        "rejected": sum(e.outcome == "rejected" for e in trial.edits),
        "median": statistics.median(e.compression for e in real) if real else None,
        "peak": peak,
    }


def _cell(value: Any, fmt: str = "{}") -> str:
    return "–" if value is None else fmt.format(value)


def trial_markup(trial: Trial, tid: str) -> str:
    s = _summary(trial)
    facts = [f"reward {s['reward']:.2f}" if isinstance(s["reward"], (int, float)) else "",
             f"{s['calls']} LM calls" if s["calls"] else "",
             f"{s['applied']} applied edits ({s['real']} non-trivial)",
             f"{s['no_change']} touched the file without changing it" if s["no_change"] else "",
             f"{s['rejected']} rejected" if s["rejected"] else "",
             f"{len(trial.rewrites)} harness rewrites" if trial.rewrites else "",
             f"peak {s['peak']:.0%} of budget" if s["peak"] else ""]
    prefix = ""
    if trial.prefix:
        blocks = "".join(f"<h4>{esc(m.get('role', ''))}</h4><pre>{esc(content_text(m.get('content')) or '')}</pre>"
                         for m in trial.prefix)
        prefix = (f'<details class="more prefix"><summary>System prompt and task · '
                  f"{count_tokens(trial.prefix)[0]:,} tokens, not editable</summary>{blocks}</details>")
    rows = "".join(
        f'<tr {_attrs(e)}><td><a href="#{tid}-c{e.call}">{e.call}</a></td><td>{e.outcome.replace("_", " ")}</td>'
        f"<td>{e.tokens_before:,}</td><td>{e.tokens_after:,}</td><td>{e.compression}x</td>"
        f"<td>{_cell(e.budget_used, '{:.0%}')}</td><td class=\"why\">{esc(' '.join(e.reasoning.split())[:110])}</td></tr>"
        for e in trial.edits)
    table = (f'<details class="more"{" open" if len(trial.edits) <= 30 else ""}><summary>Edit table · {len(trial.edits)} rows</summary>'
             '<table class="plain"><thead><tr><th>Call</th><th>Outcome</th><th>Before</th><th>After</th><th>Compression</th>'
             f"<th>Budget used</th><th class=\"why\">Reasoning starts</th></tr></thead><tbody>{rows}</tbody></table></details>")
    cards = "".join(card_markup(e, tid) for e in trial.edits)
    return (f'<section class="trial" id="{tid}"><h2>{esc(trial.name)}</h2>'
            f'<p class="muted">{" · ".join(f for f in facts if f)}</p>'
            f'{chart_markup(trial, tid)}{prefix}{table}<div class="cards">{cards}</div></section>')


def render_page(trials: list[Trial], title: str = "Context edits") -> str:
    """The whole page as one HTML string."""
    total = sum(len(t.edits) for t in trials)
    applied = sum(e.outcome == "applied" for t in trials for e in t.edits)
    has_labels = any(e.labels for t in trials for e in t.edits)
    index = "".join(
        f'<tr><td><a href="#t{i}">{esc(t.name)}</a></td><td>{_cell(s["reward"], "{:.2f}")}</td><td>{_cell(s["calls"])}</td>'
        f'<td>{s["applied"]}</td><td>{s["real"]}</td><td>{s["no_change"]}</td><td>{s["rejected"]}</td>'
        f'<td>{_cell(s["median"], "{:.2f}x")}</td><td>{_cell(s["peak"], "{:.0%}")}</td></tr>'
        for i, t in enumerate(trials) for s in [_summary(t)])
    label_filter = ('<label>label contains <input type="search" id="f-label" placeholder="teacher=-1"></label>'
                    if has_labels else "")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title><style>{_CSS}</style></head><body>
<header class="top"><h1>{esc(title)}</h1>
<p class="muted">{len(trials)} trial{"s" if len(trials) != 1 else ""} · {total:,} calls that touched the context file · {applied:,} applied edits</p>
<p class="muted">Before → after sizes are the harness's token counts, which is what its receipts report.
Budget shares and the charts use the server's counts, which read higher.</p></header>
<form class="filters" onsubmit="return false">
<label><input type="checkbox" class="f-outcome" value="applied" checked> applied</label>
<label><input type="checkbox" class="f-outcome" value="no_change" checked> no change</label>
<label><input type="checkbox" class="f-outcome" value="rejected" checked> rejected</label>
<label><input type="checkbox" id="f-trivial"> hide trivial</label>
<label><input type="checkbox" id="f-grew"> only edits that grew the context</label>
{label_filter}
<label>sort <select id="f-sort"><option value="call">by call</option><option value="x">largest compression first</option>
<option value="budget">most budget used first</option></select></label>
<span class="muted" id="f-count"></span></form>
<div class="index"><table class="plain"><thead><tr><th>Trial</th><th>Reward</th><th>LM calls</th><th>Applied</th><th>Non-trivial</th>
<th>No change</th><th>Rejected</th><th>Median compression</th><th>Peak budget</th></tr></thead><tbody>{index}</tbody></table></div>
{"".join(trial_markup(t, f"t{i}") for i, t in enumerate(trials))}
<script>{_JS}</script></body></html>
"""


_CSS = """
:root{color-scheme:light;--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;
--base:#c3c2b7;--border:rgba(11,11,11,.10);--series:#2a78d6;--track:#cde2fb;--del:#fbeaea;--del-mark:#f3b8b8;--del-edge:#d03b3b;
--add:#e6f4e6;--add-mark:#a9dba9;--add-edge:#0ca30c;--fold:#f0efec}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;
--grid:#2c2c2a;--base:#383835;--border:rgba(255,255,255,.10);--series:#3987e5;--track:#184f95;--del:#3a1f1f;--del-mark:#6e2c2c;
--add:#1c331c;--add-mark:#2c5a2c;--fold:#262624}}
*{box-sizing:border-box}
body{margin:0 auto;padding:0 16px 80px;max-width:1120px;background:var(--page);color:var(--ink);
font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
h1{font-size:22px;margin:24px 0 4px}h2{font-size:18px;margin:0 0 2px;overflow-wrap:anywhere}
h4{font-size:11px;letter-spacing:.04em;text-transform:uppercase;color:var(--muted);margin:14px 0 4px}
p{margin:2px 0}a{color:inherit}.muted{color:var(--ink2)}
pre{margin:0;font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
.filters{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;gap:6px 18px;align-items:center;margin:16px -16px;
padding:10px 16px;background:var(--page);border-bottom:1px solid var(--border)}
.filters input[type=search],.filters select{font:inherit;color:inherit;background:var(--surface);border:1px solid var(--base);
border-radius:6px;padding:2px 6px}
table.plain{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
table.plain th,table.plain td{text-align:right;padding:4px 10px;border-bottom:1px solid var(--grid);white-space:nowrap}
table.plain th{font-weight:600;color:var(--ink2)}
table.plain th:first-child,table.plain td:first-child,table.plain .why{text-align:left}
table.plain td.why{white-space:normal;color:var(--ink2);min-width:220px}
.index{background:var(--surface);border:1px solid var(--border);border-radius:10px;overflow-x:auto}
.index tr:last-child td{border-bottom:0}
.trial{margin-top:40px;padding-top:20px;border-top:1px solid var(--base)}
.chart{position:relative;margin:14px 0 6px;padding:14px 16px;background:var(--surface);border:1px solid var(--border);border-radius:10px}
.chart figcaption{color:var(--ink2);margin-bottom:6px}.chart figcaption b{color:var(--ink)}
.chart svg{display:block;width:100%;height:auto;cursor:crosshair;outline-offset:4px}
.grid{stroke:var(--grid);stroke-width:1}.base{stroke:var(--base);stroke-width:1}
.budget{stroke:var(--muted);stroke-width:1;stroke-dasharray:5 4}
.tick{fill:var(--muted);font-size:11px;font-variant-numeric:tabular-nums}
.series{fill:none;stroke:var(--series);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.wash{fill:var(--series);opacity:.10}.rug{fill:var(--series)}
.cross{stroke:var(--muted);stroke-width:1}.dot{fill:var(--series);stroke:var(--surface);stroke-width:2}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--border);border-radius:8px;
padding:6px 10px;box-shadow:0 4px 14px rgba(0,0,0,.12);display:flex;flex-direction:column;white-space:nowrap}
.tip[hidden]{display:none}.tip strong{font-size:14px}.tip span{color:var(--ink2);font-size:12px}
details.more{margin:8px 0}details.more>summary,details.fold>summary{cursor:pointer;color:var(--ink2)}
details.prefix pre,details.more>pre{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:10px 12px}
.edit{margin:18px 0;background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px 16px;scroll-margin-top:64px}
.edit:target{outline:2px solid var(--series)}
.edit>header{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center}
.call{font-weight:600;text-decoration:none}
.badge,.flag,.label{font-size:12px;border-radius:999px;padding:1px 9px;border:1px solid var(--base);color:var(--ink2)}
.badge{font-weight:600;color:var(--ink)}.badge.applied{background:var(--add)}.badge.rejected{background:var(--del)}
.label{border-style:dashed}
.meter{display:inline-block;width:64px;height:6px;border-radius:3px;background:var(--track);overflow:hidden}
.meter i{display:block;height:100%;background:var(--series)}
.edit section>pre,.edit section>details>pre{background:var(--page);border-radius:8px;padding:8px 10px}
.diff{border:1px solid var(--grid);border-radius:8px;overflow:hidden}
.diff pre{padding:2px 10px}.diff pre.del{background:var(--del);box-shadow:inset 3px 0 var(--del-edge)}
.diff pre.add{background:var(--add);box-shadow:inset 3px 0 var(--add-edge)}
.diff mark{color:inherit;border-radius:2px}.diff pre.del mark{background:var(--del-mark)}.diff pre.add mark{background:var(--add-mark)}
.turn{font-size:11px;letter-spacing:.04em;text-transform:uppercase;color:var(--muted);padding:6px 10px 2px;border-top:1px solid var(--grid)}
.turn.del{background:var(--del);color:var(--ink2)}.turn.add{background:var(--add);color:var(--ink2)}
.diff>.turn:first-child{border-top:0}
details.fold>summary{padding:3px 10px;background:var(--fold);font-size:12px}
details.fold.del>summary{background:var(--del)}details.fold.add>summary{background:var(--add)}
[hidden]{display:none!important}
"""

_JS = """
const $ = (q, el = document) => [...el.querySelectorAll(q)];
function applyFilters() {
  const outcomes = new Set($('.f-outcome').filter(b => b.checked).map(b => b.value));
  const hideTrivial = document.getElementById('f-trivial').checked;
  const onlyGrew = document.getElementById('f-grew').checked;
  const label = (document.getElementById('f-label')?.value || '').trim().toLowerCase();
  let shown = 0, total = 0;
  for (const el of $('[data-outcome]')) {
    const d = el.dataset;
    const show = outcomes.has(d.outcome) && !(hideTrivial && d.trivial === '1') && !(onlyGrew && d.grew !== '1')
      && (!label || d.labels.toLowerCase().includes(label));
    el.hidden = !show;
    if (el.tagName === 'ARTICLE') { total++; shown += show; }
  }
  document.getElementById('f-count').textContent = 'showing ' + shown + ' of ' + total;
}
function applySort() {
  const key = document.getElementById('f-sort').value;
  const value = el => Number(el.dataset[key]) * (key === 'call' ? 1 : -1);
  for (const box of $('.cards')) [...box.children].sort((a, b) => value(a) - value(b)).forEach(el => box.appendChild(el));
}
$('.filters input').forEach(el => el.addEventListener('input', applyFilters));
document.getElementById('f-sort').addEventListener('change', applySort);
applyFilters();

for (const fig of $('figure.chart')) {
  const d = JSON.parse(fig.dataset.chart), svg = fig.querySelector('svg'), tip = fig.querySelector('.tip');
  const cross = svg.querySelector('.cross'), dot = svg.querySelector('.dot'), n = d.sizes.length;
  let cur = -1;
  const show = i => {
    cur = Math.max(0, Math.min(n - 1, i));
    const x = d.x0 + (d.x1 - d.x0) * (n > 1 ? cur / (n - 1) : 0), y = d.y1 - (d.y1 - d.y0) * d.sizes[cur] / d.top;
    cross.setAttribute('x1', x); cross.setAttribute('x2', x); dot.setAttribute('cx', x); dot.setAttribute('cy', y);
    cross.style.display = dot.style.display = '';
    const value = document.createElement('strong'), call = document.createElement('span');
    value.textContent = d.sizes[cur].toLocaleString('en-US') + ' tokens';
    call.textContent = 'LM call ' + cur;
    tip.replaceChildren(value, call);
    const edit = d.edits[cur];
    if (edit) { const row = document.createElement('span'); row.textContent = edit.text + ' · click to open'; tip.append(row); }
    tip.hidden = false;
    const r = svg.getBoundingClientRect(), f = fig.getBoundingClientRect(), k = r.width / d.w;
    tip.style.left = Math.max(0, Math.min(r.left - f.left + x * k + 12, f.width - tip.offsetWidth - 4)) + 'px';
    tip.style.top = Math.max(0, r.top - f.top + y * k - tip.offsetHeight - 10) + 'px';
  };
  const hide = () => { cross.style.display = dot.style.display = 'none'; tip.hidden = true; };
  const open = () => { const edit = d.edits[cur]; if (edit) location.hash = edit.id; };
  svg.addEventListener('pointermove', ev => {
    const r = svg.getBoundingClientRect(), x = (ev.clientX - r.left) * d.w / r.width;
    show(Math.round((x - d.x0) / (d.x1 - d.x0) * (n - 1)));
  });
  svg.addEventListener('pointerleave', hide);
  svg.addEventListener('blur', hide);
  svg.addEventListener('click', open);
  svg.addEventListener('keydown', ev => {
    if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') { show(cur + (ev.key === 'ArrowRight' ? 1 : -1)); ev.preventDefault(); }
    else if (ev.key === 'Enter') open();
  });
}
"""


# ------------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a page of the context edits in ClmAgent runs.")
    parser.add_argument("path", type=Path, help="a runs folder, a trial folder or an agent/ folder")
    parser.add_argument("--out", type=Path, help="default: <path>/edits.html")
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    args = parser.parse_args(argv)

    runs = find_runs(args.path)
    if not runs:
        parser.error(f"no ClmAgent runs under {args.path}")
    out = args.out or args.path / "edits.html"
    out.write_text(render_page([load_trial(run) for run in runs]), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(runs)} trials)")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
