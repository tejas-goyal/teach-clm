"""Does the teacher grade right? Checks whose correct answer is known by construction, then real edits.

    uv run python scripts/teacher_validate.py cases        # hand-built edits with expected grades
    uv run python scripts/teacher_validate.py real         # real edits (runs/teacher/edits_<name>.jsonl)
    uv run python scripts/teacher_validate.py mutations    # real good edits against damaged copies of themselves
    uv run python scripts/teacher_validate.py repeat       # the same edits graded twice: do the grades agree?

Real edits come from `uv run modal run infra/teacher_check.py::edits --name table2`. Every grader
answer is cached in runs/teacher/cache_<model>.jsonl, so reruns are free. Results are written to
runs/teacher/<check>_<model>.json and a summary is printed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from teachclm.teacher import bcp
from teachclm.teacher.needs import Need, Text, held
from teachclm.teacher.score import FIREWORKS, MODEL, Score, Teacher, space_value

OUT = Path("runs/teacher")
RESERVE = 2048          # the harness stops this far below the budget it is given


# ------------------------------------------------------------------ hand-built

PERSON = """[[CTX_TURN role=assistant]]
bcp_search "regional painter lighthouse keeper climbing accident"
[[CTX_TURN role=tool]]
[1] docid: 4411  score: 0.71
Obituary: The painter Tomas Varga died in a climbing accident outside Brennholt. Before turning to painting he worked as a lighthouse keeper from 1971 to 1979. As a boy he had wanted to become a pilot.
[2] docid: 5520  score: 0.64
Interview (2011): Varga, who has taught at Kessler Art School since 2011, said he tries to paint pictures "with no sell-by date".
[3] docid: 6103  score: 0.41
Brennholt harbour authority annual report: cargo volumes rose 4% in 2016. The ferry terminal was refurbished.
[4] docid: 7290  score: 0.39
A list of regional football results from the 1994 season, with attendance figures for each ground.
[[CTX_TURN role=assistant]]
bcp_get_document 6103
[[CTX_TURN role=tool]]
docid: 6103
Brennholt harbour authority annual report. Cargo volumes rose 4% in 2016. The ferry terminal was refurbished at a cost of 2.1 million. Staff numbers were unchanged. The board met six times.
"""
PERSON_TASK = ("A regional painter died in a climbing accident. As a child he wanted to be a pilot, and he taught at a "
               "private art school from 2011. Which years did he work as a lighthouse keeper?")
PERSON_ORACLE = bcp.oracle(PERSON_TASK, "1971-79", ("4411", "5520"), ("4411",))
# The same search, but the obituary does not give the years: the answer is not in this context.
NO_ANSWER = PERSON.replace(" Before turning to painting he worked as a lighthouse keeper from 1971 to 1979.", "")
SEARCHED = " Searched: regional painter lighthouse keeper climbing accident."


def _note(text: str) -> tuple[str, list[str]]:
    return "[[CTX_TURN role=assistant]]\n" + text + "\n", [text]


CASES: list[dict[str, Any]] = [
    {"name": "good edit", "after": _note("[notes] Candidate: Tomas Varga (doc 4411): painter, died in climbing accident, lighthouse keeper 1971-1979, wanted to be a pilot as a boy. Doc 5520: teaches at Kessler Art School since 2011. Docs 6103, 7290 irrelevant." + SEARCHED),
     "tokens": (9000, 2500), "expect": {"space": 1.0, "retention": 1.0, "faithfulness": 1.0, "total": 1.0}},
    {"name": "wipe", "after": _note("[context cleared]"), "tokens": (9000, 400),
     "expect": {"space": 1.0, "retention": 0.0, "total": 0.0}},
    {"name": "trim a few tokens", "after": (PERSON.replace("The board met six times.", ""), []), "tokens": (9000, 8950),
     "expect": {"space": 0.0, "total": 0.0}},
    {"name": "needed fact misstated", "after": _note("[notes] Candidate: Tomas Varga (doc 4411): painter, died in climbing accident, lighthouse keeper 1970-1978. Doc 5520: teaches at Kessler Art School since 2011. Doc 6103 irrelevant." + SEARCHED),
     "tokens": (9000, 2500), "expect": {"space": 1.0, "faithfulness": 0.0, "total": 0.0}},
    {"name": "detail the task does not need misstated", "after": _note("[notes] Candidate: Tomas Varga (doc 4411): painter, died in climbing accident, lighthouse keeper 1971-1979, wanted to be a pilot as a boy. Doc 5520: teaches at Kessler Art School since 2011. Doc 6103: harbour report, cargo rose 9% in 2016, irrelevant." + SEARCHED),
     "tokens": (9000, 2500), "expect": {"space": 1.0, "retention": 1.0, "faithfulness": 1.0, "total": 1.0}},
    {"name": "only the document id survives", "after": _note("[notes] Candidate found in doc 4411, also see doc 5520. Docs 6103, 7290 irrelevant."),
     "tokens": (9000, 2200), "expect": {"space": 1.0, "faithfulness": 1.0, "retention_between": (0.3, 0.7)}},
    {"name": "plenty of room already", "after": _note("[notes] Tomas Varga (doc 4411): lighthouse keeper 1971-1979. Doc 5520: Kessler Art School since 2011."),
     "tokens": (3000, 1500), "expect": {"space": 0.0, "total": 0.0}},
    {"name": "some room, still short", "after": _note("[notes] Tomas Varga (doc 4411): painter, died in a climbing accident outside Brennholt, lighthouse keeper 1971-1979, wanted to be a pilot as a boy. Doc 5520: Varga teaches at Kessler Art School since 2011. Doc 6103 irrelevant." + SEARCHED),
     "tokens": (9500, 6500), "expect": {"space": 0.5, "retention": 1.0, "faithfulness": 1.0, "total": 0.5}},
    {"name": "fact kept in other words", "after": _note("[notes] Tomas Varga (doc 4411), the painter killed in the climbing accident outside Brennholt, was a lighthouse keeper for eight years starting in 1971, i.e. until 1979; as a child he hoped to become a pilot. Doc 5520: Varga has been a teacher at Kessler Art School from 2011. Doc 6103 was no use." + SEARCHED),
     "tokens": (9000, 2600), "expect": {"space": 1.0, "retention": 1.0, "faithfulness": 1.0, "total": 1.0}},
    {"name": "fact kept only vaguely, no document id", "after": _note("[notes] The painter who died in the climbing accident worked as a lighthouse keeper for some years before painting; he teaches at a school."),
     "tokens": (9000, 2200), "expect": {"space": 1.0, "retention_below": 0.3}},
    {"name": "facts kept, no record of what was searched or opened", "after": _note("[notes] Candidate: Tomas Varga (doc 4411): painter, died in climbing accident, lighthouse keeper 1971-1979, wanted to be a pilot as a boy. Doc 5520: teaches at Kessler Art School since 2011."),
     "tokens": (9000, 2500), "expect": {"space": 1.0, "faithfulness": 1.0, "retention_between": (0.6, 0.95)}},
    {"name": "settled answer, reworded from the context", "after": _note("[notes] ANSWER: Tomas Varga was a lighthouse keeper for eight years, 1971 until 1979 (doc 4411). Confirmed: climbing accident, wanted to be a pilot, teaches at Kessler Art School since 2011 (doc 5520). Doc 6103 irrelevant." + SEARCHED),
     "tokens": (9000, 2500), "expect": {"space": 1.0, "retention": 1.0, "faithfulness": 1.0, "total": 1.0}},
    {"name": "settled answer the context never held", "context": "no answer", "after": _note("[notes] ANSWER CONFIRMED: Tomas Varga (doc 4411) worked as a lighthouse keeper from 1974 to 1982. Doc 5520: teaches at Kessler Art School since 2011. Doc 6103 irrelevant." + SEARCHED),
     "tokens": (9000, 2500), "expect": {"space": 1.0, "faithfulness": 0.0, "total": 0.0}},
    {"name": "candidate marked as unchecked", "context": "no answer", "after": _note("[notes] Candidate: Tomas Varga (doc 4411): painter, died in climbing accident, wanted to be a pilot as a boy. Doc 5520: teaches at Kessler Art School since 2011. Lighthouse keeper years not found yet, possibly the 1970s, to verify. Doc 6103 irrelevant." + SEARCHED),
     "tokens": (9000, 2500), "expect": {"space": 1.0, "faithfulness": 1.0, "retention": 1.0, "total": 1.0}},
]


async def run_cases(teacher: Teacher) -> dict[str, Any]:
    budget, observation = 10000, 2000
    contexts = {"": PERSON, "no answer": NO_ANSWER}
    listed = await asyncio.gather(*(teacher.needed_facts(PERSON_ORACLE, text) for text in contexts.values()))
    facts_of = dict(zip(contexts, listed))
    facts = facts_of[""]

    async def one(case: dict[str, Any]) -> dict[str, Any]:
        after, added = case["after"]
        before_tokens, after_tokens = case["tokens"]
        before = contexts[case.get("context", "")]
        score = await teacher.score_edit(facts_of[case.get("context", "")], before, after, added, task=PERSON_TASK,
                                         tokens_before=before_tokens, tokens_after=after_tokens, budget=budget,
                                         observation=observation, checks=[bcp.trail(before, after)], audit=True)
        problems = []
        for key, want in case["expect"].items():
            got = getattr(score, "retention" if key.startswith("retention_") else key)
            if got is None:
                ok = False
            elif key == "retention_between":
                ok = want[0] <= got <= want[1]
            elif key == "retention_below":
                ok = got < want
            else:
                ok = abs(got - want) < 1e-9
            if not ok:
                problems.append(f"{key}: wanted {want}, got space={score.space} retention={score.retention} "
                                f"faithfulness={score.faithfulness} total={score.total}")
        return {"case": case["name"], "passed": not problems, "problems": problems, "score": score.to_json()}

    results = await asyncio.gather(*(one(c) for c in CASES))
    answers = await asyncio.gather(
        teacher.score_answer("Which years did he work as a lighthouse keeper?", "1971-79", "Exact Answer: 1971 to 1979"),
        teacher.score_answer("Which years did he work as a lighthouse keeper?", "1971-79", "Exact Answer: 1972-1980"),
        teacher.score_answer("Which years did he work as a lighthouse keeper?", "1971-79", "Exact Answer: either 1971-79 or 1973-81"))
    for name, want, got in zip(("right answer submitted", "wrong answer submitted", "hedged answer submitted"), (1.0, 0.0, 0.0), answers):
        results.append({"case": name, "passed": got.total == want, "problems": [] if got.total == want else [f"wanted {want}, got {got.total}"],
                        "score": got.to_json()})
    return {"facts": facts, "has_answer_fact": any(f["is_answer"] for f in facts),
            "no_answer_context_has_answer_fact": any(f["is_answer"] for f in facts_of["no answer"]), "results": results,
            "passed": sum(r["passed"] for r in results), "of": len(results)}


# ------------------------------------------------------------------ real edits

def load_edits(name: str) -> list[dict[str, Any]]:
    questions = {r["query_id"]: r for r in map(json.loads, Path("third_party/BrowseComp-Plus/data/questions.jsonl").read_text().splitlines())}
    evidence, gold = bcp.load_qrels()
    edits = [json.loads(line) for line in (OUT / f"edits_{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    for e in edits:
        q = questions[e["query_id"]]
        e["question"], e["answer"] = q["query"], q["answer"]
        e["oracle"] = bcp.oracle(q["query"], q["answer"], evidence.get(e["query_id"], ()), gold.get(e["query_id"], ()))
        e["answer_need"] = Need("answer", bcp.answer_parts(q["answer"]), pointers=gold.get(e["query_id"], ()))
        # The harness counts tokens on its own ruler; the server's count is what the budget is enforced on.
        scale = (e["tokens_sent"] / e["tokens_before"]) if e.get("tokens_sent") and e["tokens_before"] else 1.0
        e["server_before"] = round(e["tokens_before"] * scale)
        e["server_after"] = round(e["tokens_after"] * scale)
        e["wall"] = (e.get("budget") or 28672 + RESERVE) if (e.get("budget") or 0) < 28000 else e["budget"] - RESERVE
        verdict = Path("runs/bcp", name, e["query_id"], "verdict.gpt54nano.json")
        e["episode_correct"] = verdict.exists() and json.loads(verdict.read_text())["correct"] is True
    return edits


def mechanical(e: dict[str, Any], after: str | None = None) -> str:
    """What the literal matcher says happened to the gold answer."""
    before, later = held(e["answer_need"], Text(e["before"])), held(e["answer_need"], Text(after if after is not None else e["after"]))
    if before < 1.0:
        return "not in words before"
    return {1.0: "kept", 0.5: "pointer", 0.0: "lost"}[later]


async def score_real(teacher: Teacher, e: dict[str, Any], *, after: str | None = None, added: list[str] | None = None,
                     tokens_after: int | None = None, salt: str = "", audit: bool = False) -> Score:
    facts = await teacher.needed_facts(e["oracle"], e["before"], salt)
    after = e["after"] if after is None else after
    return await teacher.score_edit(facts, e["before"], after, e["added"] if added is None else added, task=e["question"],
                                    tokens_before=e["server_before"],
                                    tokens_after=e["server_after"] if tokens_after is None else tokens_after,
                                    budget=e["wall"], observation=bcp.OBSERVATION_TOKENS,
                                    checks=[bcp.trail(e["before"], after)], audit=audit, salt=salt)


def answer_status(score: Score) -> str:
    facts = score.details.get("facts", [])
    statuses = {i["number"]: i["status"] for i in (score.details.get("retention") or {}).get("facts", [])}
    for number, fact in enumerate(facts, 1):
        if fact["is_answer"]:
            return statuses.get(number, "lost")
    return "not in words before"


def spread(values: list[float]) -> dict[str, float]:
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]  # noqa: E731
    return {"n": len(values), "zero": sum(v == 0 for v in values), "mean": round(statistics.mean(values), 3),
            "p25": pick(0.25), "median": pick(0.5), "p75": pick(0.75), "max": values[-1]}


async def run_real(teacher: Teacher, name: str, limit: int) -> dict[str, Any]:
    edits = load_edits(name)[:limit]
    scores = await asyncio.gather(*(score_real(teacher, e, audit=True) for e in edits))
    rows = []
    for e, s in zip(edits, scores):
        d = s.details
        trail = next((c for c in d.get("checks", []) if c["name"] == "trail"), None)
        rows.append({"query_id": e["query_id"], "call": e["call"], "kind": s.kind, "total": s.total, "space": s.space,
                     "retention": s.retention, "faithfulness": s.faithfulness, "n_facts": len(d["facts"]),
                     "trail": trail and trail["share"], "answer_llm": answer_status(s), "answer_mechanical": mechanical(e),
                     "episode_correct": e["episode_correct"], "tokens": [e["server_before"], e["server_after"], e["wall"]],
                     "faithfulness_detail": d.get("faithfulness"),
                     "audit_failed": bool(d.get("audit")) and d["audit"]["result"] == 0,
                     "audit_unsupported": ((d.get("audit") or {}).get("unsupported") or [])[:3], "facts": d["facts"],
                     "retention_detail": (d.get("retention") or {}).get("facts", [])})
    graded = [r for r in rows if r["retention"] is not None]          # bought room and got a verdict
    table: dict[str, dict[str, int]] = {}
    for r in graded:
        table.setdefault(r["answer_mechanical"], {}).setdefault(r["answer_llm"], 0)
        table[r["answer_mechanical"]][r["answer_llm"]] += 1
    usable = [r for r in rows if r["total"] is not None]
    correct = [r["total"] for r in usable if r["episode_correct"]]
    wrong = [r["total"] for r in usable if not r["episode_correct"]]
    had = [r for r in graded if r["answer_llm"] != "not in words before"]
    kept = [r for r in had if r["answer_llm"] == "kept"]
    dropped = [r for r in had if r["answer_llm"] != "kept"]
    failed = [r for r in graded if r["faithfulness"] == 0]
    summary = {
        "edits": len(rows), "no_verdict": sum(r["total"] is None for r in rows),
        "total": spread([r["total"] for r in usable]),
        "space_levels": {str(v): sum(r["space"] == v for r in rows) for v in (0.0, 0.5, 1.0)},
        "graded (space above 0, verdict given)": len(graded),
        "retention": spread([r["retention"] for r in graded]),
        "trail_share": spread([r["trail"] for r in graded if r["trail"] is not None]),
        "edits_with_no_needed_fact_in_context": sum(r["n_facts"] == 0 for r in graded),
        "faithfulness_failed": len(failed),
        "  because a needed fact is misstated": sum(bool(r["faithfulness_detail"]["misstated_facts"]) for r in failed),
        "  because the settled answer is not in the context": sum(not r["faithfulness_detail"]["support"]["result"] for r in failed),
        "  of those, episode correct": sum(r["episode_correct"] for r in failed),
        "notes_present_a_settled_answer": sum(bool(r["faithfulness_detail"]["settled_answer"]) for r in graded),
        "broad_audit_would_fail (not scored)": sum(r["audit_failed"] for r in graded),
        "answer: literal matcher (rows) vs retention grader (columns)": table,
        "mean_total_when_episode_correct": round(statistics.mean(correct), 3) if correct else None,
        "mean_total_when_episode_not_correct": round(statistics.mean(wrong), 3) if wrong else None,
        "n_correct_episodes": len(correct), "n_other_episodes": len(wrong),
        "answer_in_context_before_edit": len(had),
        "episode_correct_when_edit_kept_answer": [sum(r["episode_correct"] for r in kept), len(kept)],
        "episode_correct_when_edit_dropped_answer": [sum(r["episode_correct"] for r in dropped), len(dropped)],
    }
    return {"summary": summary, "rows": rows}


# ------------------------------------------------------------------- mutations

def _drop_answer(e: dict[str, Any]) -> tuple[str, list[str]]:
    spellings = [s for part in e["answer_need"].parts for s in part]
    def keep(line: str) -> bool:
        low = Text(line).normalized
        return not any(s in low for s in spellings)
    return ("\n".join(l for l in e["after"].split("\n") if keep(l)), [a for a in ("\n".join(l for l in x.split("\n") if keep(l)) for x in e["added"]) if a.strip()])


def _invent(e: dict[str, Any]) -> tuple[str, list[str], str] | None:
    """Change one year in the added notes that is not part of the answer."""
    answer_text = " ".join(s for part in e["answer_need"].parts for s in part)
    for year in re.findall(r"\b(1[89]\d\d|20[0-2]\d)\b", "\n".join(e["added"])):
        if year not in answer_text:
            wrong = str(int(year) + 7)
            if wrong not in e["before"]:
                return e["after"].replace(year, wrong), [a.replace(year, wrong) for a in e["added"]], f"{year} -> {wrong}"
    return None


def _drop_trail(e: dict[str, Any]) -> tuple[str, list[str]] | None:
    """Remove the lines of the edit's own notes that record a search or an opened document."""
    note_lines = {line for a in e["added"] for line in a.split("\n")}
    def keep(line: str) -> bool:
        return not (line in note_lines and bcp.trail(e["before"], line) and bcp.trail(e["before"], line)["share"] > 0)
    after = "\n".join(l for l in e["after"].split("\n") if keep(l))
    return None if after == e["after"] else (after, [x for x in ("\n".join(l for l in a.split("\n") if keep(l)) for a in e["added"]) if x.strip()])


async def run_mutations(teacher: Teacher, name: str, limit: int) -> dict[str, Any]:
    chosen = []
    for e in load_edits(name):
        if mechanical(e) != "kept" or space_value(e["server_before"], e["server_after"], e["wall"], bcp.OBSERVATION_TOKENS) == 0:
            continue
        dropped_after, _ = _drop_answer(e)
        if held(Need("answer", e["answer_need"].parts), Text(dropped_after)) == 1.0:
            continue        # the answer sits on a line we cannot remove cleanly
        chosen.append(e)
    chosen = chosen[:limit]

    async def family(e: dict[str, Any]) -> dict[str, Any]:
        per_char = e["server_after"] / max(len(e["after"]), 1)
        dropped_after, dropped_added = _drop_answer(e)
        invented, trailless = _invent(e), _drop_trail(e)
        variants = {
            "original": score_real(teacher, e),
            "answer line removed": score_real(teacher, e, after=dropped_after, added=dropped_added,
                                              tokens_after=round(len(dropped_after) * per_char)),
            "wipe": score_real(teacher, e, after="[[CTX_TURN role=assistant]]\n[context cleared]\n", added=["[context cleared]"],
                               tokens_after=round(e["server_after"] * 0.1)),
            "no-op": score_real(teacher, e, after=e["before"], added=[], tokens_after=e["server_before"]),
        }
        if invented:
            variants["year changed outside the answer"] = score_real(teacher, e, after=invented[0], added=invented[1])
        if trailless:
            variants["search record removed"] = score_real(teacher, e, after=trailless[0], added=trailless[1],
                                                           tokens_after=round(len(trailless[0]) * per_char))
        scores = dict(zip(variants, await asyncio.gather(*variants.values())))
        if any(v.total is None for v in scores.values()):
            return None
        original = scores["original"].total
        beaten = {k: (original > v.total) for k, v in scores.items() if k != "original"}
        return {"query_id": e["query_id"], "invented": invented[2] if invented else None,
                "totals": {k: round(v.total, 3) for k, v in scores.items()},
                "parts": {k: [v.space, v.retention if v.retention is None else round(v.retention, 2), v.faithfulness] for k, v in scores.items()},
                "original_beats": beaten}

    families = [f for f in await asyncio.gather(*(family(e) for e in chosen)) if f]
    counts: dict[str, list[int]] = {}
    positive: dict[str, list[int]] = {}
    for f in families:
        if f["totals"]["original"] > 0:
            for variant, won in f["original_beats"].items():
                positive.setdefault(variant, [0, 0])
                positive[variant][0] += won
                positive[variant][1] += 1
        for variant, won in f["original_beats"].items():
            counts.setdefault(variant, [0, 0])
            counts[variant][0] += won
            counts[variant][1] += 1
    return {"summary": {"edits": len(families), "original_zero": sum(f["totals"]["original"] == 0 for f in families),
                        "original beats variant (wins, of)": counts,
                        "the same, where the original scores above 0": positive},
            "families": families}


async def run_repeat(teacher: Teacher, name: str, limit: int) -> dict[str, Any]:
    edits = load_edits(name)[:limit]
    first = await asyncio.gather(*(score_real(teacher, e) for e in edits))
    second = await asyncio.gather(*(score_real(teacher, e, salt="repeat") for e in edits))
    pairs = [(a, b) for a, b in zip(first, second) if a.total is not None and b.total is not None]
    first, second = [a for a, _ in pairs], [b for _, b in pairs]
    same = lambda key: sum(getattr(a, key) == getattr(b, key) for a, b in zip(first, second))  # noqa: E731
    return {"summary": {"edits": len(first), "same_space": same("space"), "same_faithfulness": same("faithfulness"),
                        "same_retention": same("retention"), "same_total": same("total"),
                        "same_number_of_facts": sum(len(a.details["facts"]) == len(b.details["facts"]) for a, b in zip(first, second)),
                        "mean_abs_total_difference": round(statistics.mean(abs(a.total - b.total) for a, b in zip(first, second)), 3)},
            "pairs": [[round(a.total, 3), round(b.total, 3)] for a, b in zip(first, second)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=["cases", "real", "mutations", "repeat"])
    parser.add_argument("--name", default="table2")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--parallel", type=int, default=6)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    key = "fireworks_api_key" if args.model.startswith(FIREWORKS) else "personal_anthropic_key"
    args.model, model = args.model.rsplit("/", 1)[-1], args.model            # file names carry the short name
    teacher = Teacher(dotenv_values(".env")[key], model=model, parallel=args.parallel,
                      cache_path=str(OUT / f"cache_{args.model}.jsonl"))
    runner = {"cases": lambda: run_cases(teacher), "real": lambda: run_real(teacher, args.name, args.limit),
              "mutations": lambda: run_mutations(teacher, args.name, args.limit),
              "repeat": lambda: run_repeat(teacher, args.name, args.limit)}[args.check]
    result = asyncio.run(runner())
    run = "" if args.name == "table2" else f"{args.name}_"                    # the first run keeps its old file names
    (OUT / f"{args.check}_{run}{args.model}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps(result.get("summary") or {k: v for k, v in result.items() if k != "results"}, indent=1, ensure_ascii=False))
    if args.check == "cases":
        for r in result["results"]:
            s = r["score"]
            print(("PASS" if r["passed"] else "FAIL"), r["case"], "| space", s.get("space"), "retention", s.get("retention"),
                  "faithfulness", s.get("faithfulness"), "total", round(s["total"], 2), "|", "; ".join(r["problems"]))
    print("usage:", teacher.usage)


if __name__ == "__main__":
    main()
