"""Checks of the teacher against the saved BrowseComp-Plus runs, run next to the logs on Modal.

    uv run modal run infra/teacher_check.py::coverage --names table2,figure17

`coverage` answers, before the scorer is built: at the points where groups will be sampled (the 75%
and near-limit budget reminders), how often does the context hold something the teacher knows the
task needs? If rarely, the teacher can only judge space. It also reports what the applied edits did
to those needs, and for how many questions the gold answer can be found by its words at all.
Gold answers travel to Modal as function arguments only.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import modal

MINUTES = 60
RUNS, DATA = "/runs", "/data"
CONTEXTBENCH = "contextbench[tokenizer] @ git+https://github.com/RulinShao/ContextBench.git@fb533c18c78a82d3f1b2047a9c1700735cf829ae"

app = modal.App("teachclm-teacher-check")
runs = modal.Volume.from_name("teachclm-bcp-runs")
bcp_data = modal.Volume.from_name("teachclm-bcp")

image = modal.Image.debian_slim(python_version="3.12").apt_install("git")
if modal.is_local():     # the locked versions, as in infra/bcp_run.py
    locked = subprocess.run(["uv", "export", "--no-hashes", "--no-emit-project", "--no-dev", "--format",
                             "requirements-txt"], capture_output=True, text=True, check=True).stdout
    lines = [line for line in locked.splitlines() if not line.startswith("-e ")] + [CONTEXTBENCH]
    requirements = Path(tempfile.gettempdir()) / "teachclm-requirements.txt"
    requirements.write_text("\n".join(lines) + "\n")
    image = image.uv_pip_install(requirements=[str(requirements)])
image = image.add_local_python_source("teachclm")

REMINDERS = (("near-limit reminder", "CONTEXT BUDGET NUDGE (URGENT)"),
             ("75% reminder", "CONTEXT BUDGET NUDGE: context is at ~75%"),
             ("limit hit, turns rolled back", "[SYSTEM NOTICE — CONTEXT LIMIT HIT"))


def _reminder(message: dict) -> str | None:
    content = message.get("content")
    if message.get("role") != "user" or not isinstance(content, str):
        return None
    return next((name for name, start in REMINDERS if content.startswith(start)), None)


@app.function(image=image, volumes={RUNS: runs}, timeout=60 * MINUTES, cpu=2, memory=8192)
def episodes(name: str, rows: list[dict]) -> dict:
    """Counts for the episodes in `rows` (question id, answer, evidence and gold document ids)."""
    import collections

    from teachclm.metrics.edits import context_text, read_run, read_snapshots
    from teachclm.teacher import bcp
    from teachclm.teacher.needs import Text, held

    points = collections.defaultdict(collections.Counter)     # reminder kind -> counts
    edits = collections.Counter()
    unreadable = 0
    for row in rows:
        agent = Path(RUNS, name, row["query_id"], "agent")
        needs = bcp.needs_for(row["answer"], tuple(row["evidence"]), tuple(row["gold"]))
        answer, evidence = needs[0], needs[1:]
        try:
            snapshots = read_snapshots(agent)
        except Exception:  # noqa: BLE001
            unreadable += 1
            continue
        seen = set()
        for messages in snapshots:
            kind = _reminder(messages[-1]) if messages else None
            if kind is None:
                continue
            text = Text(context_text(messages))
            answer_held = held(answer, text)
            documents = sum(held(n, text) > 0 for n in evidence)
            counts = points[kind]
            counts["contexts"] += 1
            counts["answer in words"] += answer_held == 1.0
            counts["answer by gold document id only"] += answer_held == 0.5
            counts["at least one evidence document"] += documents > 0
            counts["something needed"] += answer_held > 0 or documents > 0
            counts["evidence documents (sum)"] += documents
            if kind not in seen:
                seen.add(kind)
                counts["episodes"] += 1
        try:
            found, _ = read_run(agent)
        except Exception:  # noqa: BLE001
            continue
        for edit in found:
            if edit.outcome != "applied":
                continue
            before, after = Text(context_text(edit.before)), Text(context_text(edit.after))
            a0, a1 = held(answer, before), held(answer, after)
            d0 = sum(held(n, before) > 0 for n in evidence)
            d1 = sum(held(n, after) > 0 for n in evidence)
            edits["applied edits"] += 1
            edits["something needed before"] += a0 > 0 or d0 > 0
            edits["answer in words before"] += a0 == 1.0
            edits["  kept in words"] += a0 == 1.0 and a1 == 1.0
            edits["  kept only as a document id"] += a0 == 1.0 and a1 == 0.5
            edits["  lost"] += a0 == 1.0 and a1 == 0.0
            edits["evidence documents before (sum)"] += d0
            edits["evidence documents after (sum)"] += min(d1, d0)
            edits["edits that dropped every evidence document id"] += d0 > 0 and d1 == 0
            edits["edits that kept every evidence document id"] += d0 > 0 and d1 >= d0
    return {"points": {k: dict(v) for k, v in points.items()}, "edits": dict(edits), "unreadable": unreadable}


@app.function(image=image, volumes={DATA: bcp_data}, timeout=30 * MINUTES, cpu=4, memory=16384)
def answers_in_gold_documents(rows: list[dict]) -> dict:
    """For how many questions the gold answer is found, by its words, in one of its own gold documents."""
    import glob

    import pyarrow.parquet as pq

    from teachclm.teacher import bcp
    from teachclm.teacher.needs import Need, Text, held

    wanted = {d for row in rows for d in row["gold"]}
    corpus: dict[str, str] = {}
    for path in sorted(glob.glob(f"{DATA}/corpus/data/*.parquet")):
        table = pq.read_table(path, columns=["docid", "text"])
        for docid, text in zip(table["docid"].to_pylist(), table["text"].to_pylist()):
            if str(docid) in wanted:
                corpus[str(docid)] = text
    out = {"questions": len(rows), "no usable spelling": 0, "found in a gold document": 0, "not found": []}
    for row in rows:
        parts = bcp.answer_parts(row["answer"])
        if not parts:
            out["no usable spelling"] += 1
            continue
        need = Need("answer", parts)
        if any(held(need, Text(corpus[d])) == 1.0 for d in row["gold"] if d in corpus):
            out["found in a gold document"] += 1
        elif len(out["not found"]) < 25:
            out["not found"].append(row["answer"][:90])
    return out


@app.function(image=image, volumes={RUNS: runs}, timeout=60 * MINUTES, cpu=2, memory=8192)
def export_edits(name: str, query_ids: list[str], per_episode: int = 1) -> list[dict]:
    """The last `per_episode` applied edits of each episode, with the full context before and after."""
    from teachclm.metrics.edits import context_text, read_run

    out = []
    for query_id in query_ids:
        folder = Path(RUNS, name, query_id)
        usage_file = folder / "agent" / "usage.json"
        if not usage_file.exists() or not (json.loads(usage_file.read_text()).get("n_ctx_syncs_real") or 0):
            continue
        try:
            edits, _ = read_run(folder / "agent")
        except Exception:  # noqa: BLE001
            continue
        applied = [e for e in edits if e.outcome == "applied" and not e.trivial]
        for edit in applied[-per_episode:]:
            out.append({
                "name": name, "query_id": query_id, "call": edit.call, "n_applied": len(applied),
                "before": context_text(edit.before), "after": context_text(edit.after),
                "removed": edit.removed, "added": edit.added, "command": edit.command,
                "tokens_before": edit.tokens_before, "tokens_after": edit.tokens_after,
                "tokens_sent": edit.tokens_sent, "budget": edit.budget,
            })
    return out


@app.local_entrypoint()
def edits(name: str = "table2", out: str = "runs/teacher", shards: int = 8, per_episode: int = 1):
    """Copy real edits with their full contexts to this machine, for scoring them with the teacher."""
    ids = [r["query_id"] for r in _rows()]
    found = [e for part in export_edits.starmap([(name, ids[i::shards], per_episode) for i in range(shards)]) for e in part]
    Path(out).mkdir(parents=True, exist_ok=True)
    target = Path(out, f"edits_{name}.jsonl")
    target.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in found), encoding="utf-8")
    print(f"wrote {len(found)} edits to {target}")


@app.function(image=image, volumes={RUNS: runs}, timeout=60 * MINUTES, cpu=2, memory=8192)
def export_contexts(name: str, rows: list[dict], wall: int, keep: list[str]) -> dict:
    """Group points under the headroom rule: every request sent when less than one typical
    observation still fitted below `wall` (the server's token count). Counts them for the
    episodes in `rows`, by the state the model was in and by whether the context held something
    the task needs (literal matcher). For the episodes in `keep`, returns one such request chosen
    at random: its messages, its token count, and the search and document commands run so far."""
    import collections
    import random

    from teachclm.metrics.edits import command_of, context_text, read_snapshots, sent_tokens
    from teachclm.teacher import bcp
    from teachclm.teacher.needs import Text, held

    counts, out, keep_ids = collections.Counter(), [], set(keep)
    for row in rows:
        agent = Path(RUNS, name, row["query_id"], "agent")
        try:
            snapshots, counted = read_snapshots(agent), sent_tokens(agent) or []
        except Exception:  # noqa: BLE001
            counts["unreadable episodes"] += 1
            continue
        needs = bcp.needs_for(row["answer"], tuple(row["evidence"]), tuple(row["gold"]))
        commands: list[str] = []
        points = []
        for call, messages in enumerate(snapshots[:-1]):          # the last snapshot is the final context
            for message in messages:
                command = command_of(message) if message.get("role") == "assistant" else ""
                if ("bcp_search" in command or "bcp_get_document" in command) and command not in commands:
                    commands.append(command)
            if not messages or call >= len(counted) or not counted[call] or wall - counted[call] >= bcp.OBSERVATION_TOKENS:
                continue
            last = messages[-1]
            state = _reminder(last) or {"tool": "after a tool result"}.get(last.get("role"), "other")
            text = Text(context_text(messages))
            needed = any(held(n, text) > 0 for n in needs)
            counts[f"{state} | {'something needed' if needed else 'nothing needed'}"] += 1
            points.append({"name": name, "query_id": row["query_id"], "call": call, "kind": state, "needed": needed,
                           "prompt_tokens": counted[call], "commands": list(commands), "messages": messages})
        counts["episodes"] += 1
        counts["episodes with a group point"] += bool(points)
        if points and row["query_id"] in keep_ids:
            chosen = random.Random(row["query_id"]).choice(points)
            chosen["points_in_episode"] = len(points)
            out.append(chosen)
    return {"counts": dict(counts), "contexts": out}


@app.local_entrypoint()
def contexts(name: str = "table2", out: str = "runs/teacher", keep: int = 240, shards: int = 12):
    """Copy group points (training questions only) to this machine, for the group pilot: one per
    episode for the first `keep` episodes, and counts over all of them."""
    import collections

    from teachclm.tasks import browsecomp

    chosen = browsecomp.settings(name)
    wall = chosen["context_budget_tokens"] - chosen["context_budget_reserve_tokens"]
    held_out = set(json.loads(Path("teachclm/tasks/bcp_split.json").read_text())["eval"])
    rows = [r for r in _rows() if r["query_id"] not in held_out]
    kept = [r["query_id"] for r in rows[:keep]]
    counts, found = collections.Counter(), []
    for part in export_contexts.starmap([(name, rows[i::shards], wall, kept) for i in range(shards)]):
        counts.update(part["counts"])
        found += part["contexts"]
    Path(out).mkdir(parents=True, exist_ok=True)
    target = Path(out, f"points_{name}.jsonl")
    target.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in found), encoding="utf-8")
    Path(out, f"points_{name}_counts.json").write_text(json.dumps(dict(counts), indent=1, sort_keys=True))
    print(f"wrote {len(found)} contexts to {target}")
    print("COUNTS " + json.dumps(dict(counts), sort_keys=True))


@app.function(image=image, volumes={RUNS: runs}, timeout=60 * MINUTES, cpu=2, memory=8192)
def room_counts(name: str, query_ids: list[str], wall: int) -> dict:
    """Every request of the episodes, counted by the state the model was in, the room left (in
    typical observations, on the server's token count) and what the reply did."""
    import collections

    from teachclm.metrics.edits import read_run, read_snapshots, sent_tokens
    from teachclm.teacher import bcp

    counts = collections.Counter()
    for query_id in query_ids:
        agent = Path(RUNS, name, query_id, "agent")
        try:
            snapshots, counted = read_snapshots(agent), sent_tokens(agent) or []
            edits, rewrites = read_run(agent)
        except Exception:  # noqa: BLE001
            continue
        outcome = {e.call: e.outcome for e in edits}
        for call, messages in enumerate(snapshots[:-1]):
            if not messages or call >= len(counted) or not counted[call]:
                continue
            last = messages[-1]
            state = _reminder(last) or {"tool": "after a tool result"}.get(last.get("role"), "other")
            left = (wall - counted[call]) / bcp.OBSERVATION_TOKENS
            bucket = "under 1" if left < 1 else "1 to 2" if left < 2 else "2 or more"
            did = f"edit {outcome[call]}" if call in outcome else "reply rolled back" if call in rewrites else "no edit"
            counts[f"{state} | {bucket} | {did}"] += 1
    return dict(counts)


@app.local_entrypoint()
def rooms(name: str = "table2", shards: int = 12):
    import collections

    from teachclm.tasks import browsecomp

    chosen = browsecomp.settings(name)
    wall = chosen["context_budget_tokens"] - chosen["context_budget_reserve_tokens"]
    held_out = set(json.loads(Path("teachclm/tasks/bcp_split.json").read_text())["eval"])
    ids = [r["query_id"] for r in _rows() if r["query_id"] not in held_out]
    counts = collections.Counter()
    for part in room_counts.starmap([(name, ids[i::shards], wall) for i in range(shards)]):
        counts.update(part)
    print("ROOMS " + json.dumps(dict(counts), sort_keys=True))


def _rows() -> list[dict]:
    from teachclm.teacher import bcp

    evidence, gold = bcp.load_qrels()
    path = Path("third_party/BrowseComp-Plus/data/questions.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [{"query_id": r["query_id"], "answer": r["answer"], "evidence": list(evidence.get(r["query_id"], ())),
             "gold": list(gold.get(r["query_id"], ()))} for r in rows]


@app.local_entrypoint()
def coverage(names: str = "table2,figure17", shards: int = 12):
    import collections

    rows = _rows()
    literal = answers_in_gold_documents.spawn(rows)
    report = {}
    for name in names.split(","):
        points = collections.defaultdict(collections.Counter)
        edits, unreadable = collections.Counter(), 0
        for part in episodes.starmap([(name, rows[i::shards]) for i in range(shards)]):
            for kind, counts in part["points"].items():
                points[kind].update(counts)
            edits.update(part["edits"])
            unreadable += part["unreadable"]
        report[name] = {"points": {k: dict(v) for k, v in points.items()}, "edits": dict(edits), "unreadable": unreadable}
    report["answer spellings"] = literal.get()
    print("REPORT " + json.dumps(report))
