"""The edit page: what a card shows, escaping, the diff view, the chart, and a build over the M2 runs."""

from __future__ import annotations

import json
import re
from html import unescape
from html.parser import HTMLParser

import pytest

from teachclm.metrics.edits import find_runs, make_edit
from teachclm.metrics.view import Trial, card_markup, chart_markup, diff_markup, load_trial, render_page
from test_edits import BLOCK, M2, MARKER, bash, context, harness_apply, receipt, tool

VOID = {"meta", "input", "br", "line", "rect", "circle", "polyline", "polygon"}


class Balance(HTMLParser):
    """Counts tags and records any close tag that does not match the innermost open one."""

    def __init__(self) -> None:
        super().__init__()
        self.open: list[str] = []
        self.errors: list[str] = []
        self.count: dict[str, int] = {}

    def handle_starttag(self, tag, attrs):
        self.count[tag] = self.count.get(tag, 0) + 1
        if tag not in VOID:
            self.open.append(tag)

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.open or self.open.pop() != tag:
            self.errors.append(f"{tag} at {self.getpos()}")


def check(page: str) -> Balance:
    parser = Balance()
    parser.feed(page)
    assert parser.errors == [] and parser.open == []
    return parser


def applied_edit(**kwargs):
    before = context()
    after = harness_apply(before, lambda text: text.replace(BLOCK, MARKER))
    return make_edit(before, [bash("python3 edit.py"), tool(receipt(before, after))], after, call=3, **kwargs)


def test_card_shows_reasoning_command_reply_and_change():
    edit = applied_edit(tokens_sent=9216)
    page = render_page([Trial("demo", [edit])])

    check(page)
    assert 'id="t0-c3"' in page and 'class="badge applied"' in page
    assert "<h4>Reasoning</h4><pre>thinking</pre>" in page
    assert "<h4>Command</h4><pre>python3 edit.py</pre>" in page
    assert "edit applied — context" in page                      # the harness's receipt
    assert f"{edit.tokens_before:,} → {edit.tokens_after:,}" in page and "30% of budget" in page
    assert "− K00000 = value-0" in page and f"+ {MARKER}" in page
    assert "96 more removed lines" in page and "K00099 = value-99" in page   # folded, still in the page
    assert 'id="f-label"' not in page                             # no labels, so no label filter


def test_labels_become_badges_and_a_filter():
    edit = applied_edit()
    edit.labels.update(teacher=-1, tag="offload")
    page = render_page([Trial("demo", [edit])])

    assert '<span class="label">teacher = -1</span><span class="label">tag = offload</span>' in page
    assert 'data-labels="teacher=-1 tag=offload"' in page and 'id="f-label"' in page


def test_text_from_the_run_is_escaped():
    before = context() + [{"role": "user", "content": "<<<SET-BATCH 0001 BEGIN>>>\n<img src=x onerror=alert(1)>"}]
    after = harness_apply(before, lambda text: text.replace("<img src=x onerror=alert(1)>", "[gone]"))
    edit = make_edit(before, [bash("echo '<script>alert(1)</script>'"), tool("</pre><b>out</b>\n\n(exit_code=0)")], after)
    edit.trial = "<i>trial</i>"
    page = render_page([Trial("<i>trial</i>", [edit])])

    counts = check(page).count
    assert counts["script"] == 1 and "img" not in counts
    assert "<i>trial</i>" not in page and "<b>out</b>" not in page
    assert "&lt;i&gt;trial&lt;/i&gt;" in page and "&lt;/pre&gt;&lt;b&gt;out&lt;/b&gt;" in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "&lt;&lt;&lt;SET-BATCH 0001 BEGIN&gt;&gt;&gt;" in page
    assert "− &lt;img src=x onerror=alert(1)&gt;" in page


def test_unchanged_text_is_folded_and_the_turn_is_named_again():
    rows = "\n".join(f"row {i}" for i in range(40))
    before = context()[:2] + [{"role": "user", "content": f"{rows}\n=== batch ===\n{BLOCK}"}]
    after = harness_apply(before, lambda text: text.replace(BLOCK, MARKER))
    markup = diff_markup(make_edit(before, [bash("x"), tool("\n\n(exit_code=0)")], after))

    # 42 unchanged lines lead up to the change: 3 stay visible, the rest fold with their turn label.
    assert '<details class="fold eq"><summary>39 unchanged lines · 1 turn</summary>' in markup
    assert "row 20" in markup
    assert '<div class="turn eq">user · continued</div><pre class="eq">  row 38\n  row 39\n  === batch ===</pre>' in markup


def test_rewritten_line_has_the_changed_part_highlighted():
    board = "(1,1,9) (1,2,8) (1,3,.) (1,4,G) (1,5,6)"
    before = context()[:2] + [{"role": "user", "content": f"VERSION: 1\n{board}\nend"}]
    after = harness_apply(before, lambda text: text.replace("(1,3,.)", "(1,3,D)").replace("VERSION: 1", "VERSION: 2"))
    markup = diff_markup(make_edit(before, [bash("x"), tool("\n\n(exit_code=0)")], after))

    assert "− VERSION: <mark>1</mark>\n− (1,1,9) (1,2,8) (1,3,<mark>.</mark>) (1,4,G) (1,5,6)" in markup
    assert "+ VERSION: <mark>2</mark>\n+ (1,1,9) (1,2,8) (1,3,<mark>D</mark>) (1,4,G) (1,5,6)" in markup


def test_folded_block_keeps_a_highlighted_last_line_visible_once():
    """A long block is cut in the middle of its last line: the tail of that line is what stays."""
    lines = [f"log line {i}" for i in range(20)]
    before = context()[:2] + [{"role": "user", "content": "\n".join(lines) + " :: keep this tail of the line\nend"}]
    after = harness_apply(before, lambda text: text.replace("\n".join(lines) + " :: ", "[cut] "))
    markup = diff_markup(make_edit(before, [bash("x"), tool("\n\n(exit_code=0)")], after))

    assert "<summary>15 more removed lines</summary>" in markup
    assert markup.count("keep this tail of the line") == 2          # once removed, once added; not again in the fold
    assert "− <mark>log line 19 ::</mark> keep this tail of the line" in markup
    assert "+ <mark>[cut]</mark> keep this tail of the line" in markup


def test_removed_turn_is_labelled_and_blank_edges_are_dropped():
    before = context()
    after = harness_apply(before, lambda text: text[text.index("[[CTX_TURN 2 "):])
    markup = diff_markup(make_edit(before, [bash("x"), tool("\n\n(exit_code=0)")], after))

    assert markup.startswith('<div class="turn del">user · removed</div><pre class="del">− === batch ===')
    assert "\n− </pre>" not in markup and "+" not in unescape(re.sub(r"<[^>]+>", "", markup))


def test_edit_that_changed_nothing_has_no_change_section():
    note = "[LIVE_CTX_MAIN.txt: NO change — your edit matched nothing]"
    edit = make_edit(context(), [bash("python3 edit.py"), tool(f"\n\n(exit_code=0)\n{note}")], None, call=5)
    card = card_markup(edit, "t0")

    assert 'class="badge no_change">no change<' in card and "context unchanged" in card
    assert "<h4>Change</h4>" not in card and "<h4>Harness reply</h4>" in card


def test_chart_draws_the_sizes_the_budget_and_one_tick_per_applied_edit():
    edit = applied_edit()
    edit.call = 1
    trial = Trial("demo", [edit], sizes=[9000, 12000, 4000], budget=30720)
    chart = chart_markup(trial, "t0")
    data = json.loads(unescape(re.search(r'data-chart="([^"]*)"', chart).group(1)))

    assert chart.count('class="rug"') == 1 and "budget 30,720" in chart
    assert data["sizes"] == [9000, 12000, 4000] and data["top"] == 40000
    assert data["edits"] == {"1": {"id": "t0-c1", "text": f"edit applied: {edit.tokens_before:,} → {edit.tokens_after:,} (harness count)"}}
    assert "<td>1</td><td>12,000</td>" in chart                   # the table view carries every value
    assert chart_markup(Trial("no sizes", [edit]), "t0") == ""


M2_RUNS = find_runs(M2) if M2.is_dir() else []


@pytest.mark.skipif(not M2_RUNS, reason="runs/m2 is not on this machine")
def test_backtest_page_for_the_saved_runs():
    trials = [load_trial(run) for run in M2_RUNS]
    page = render_page(trials)
    counts = check(page).count

    assert counts["article"] == sum(len(t.edits) for t in trials)
    assert counts["figure"] == counts["svg"] == len(trials) and counts["script"] == 1
    assert all(t.sizes and t.budget and t.prefix and "reward" in t.result for t in trials)
    assert not re.search(r'(?:src|href)="(?!#)', page)            # self-contained: only in-page links
    assert len(page) < 10_000_000
