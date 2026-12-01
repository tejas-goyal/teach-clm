"""Group pilot: the teacher's scores in the setup training will use.

Takes real group points (runs/teacher/points_<name>.jsonl, from
`uv run modal run infra/teacher_check.py::contexts`): requests whose last message is the harness's
urgent reminder to compact. Half of the chosen ones hold something the task needs, half do not.
Samples 8 replies from the served 9B for each, turns each reply into what it would do (an edit is
really run, on a copy, in a Modal sandbox), and scores every reply with the teacher. Nothing is
trained.

    uv run python scripts/teacher_pilot.py --groups 40

Writes runs/teacher/pilot_<name>_<model>.json: every reply with its kind and score parts, and a
summary (how many groups have replies with different scores, mean score by kind of reply).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from teachclm.tasks import browsecomp
from teachclm.teacher import bcp
from teachclm.teacher.replies import score_replies
from teachclm.teacher.score import DEEPSEEK, FIREWORKS, Teacher

OUT = Path("runs/teacher")
GROUP = 8
RULE = "v4"             # the reward rule scored by default (see teachclm/teacher/replies.py); --rule v3 for the earlier one


def sample(messages: list[dict[str, Any]], api_base: str, n: int, model: str = "qwen35-9b") -> list[dict[str, Any]]:
    """`n` replies to the same request, sent the way the harness sends it."""
    import litellm
    from clm_harness.utils.tool_schemas import BASH_TOOL

    reply = litellm.completion(model=f"openai/{model}", messages=messages, tools=[BASH_TOOL], max_tokens=4096,
                               api_base=api_base, temperature=0.7, top_p=0.95, n=n, timeout=1800,
                               extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    return [choice.message.model_dump() for choice in reply.choices]


async def group(context: dict[str, Any], question: dict[str, Any], oracle: str, teacher: Teacher, api_base: str,
                tool_env: dict[str, str], audit: bool = False, served: str = "qwen35-9b",
                prototype: bool = False) -> dict[str, Any]:
    replies = await asyncio.to_thread(sample, context["messages"], api_base, GROUP, served)
    scored = await score_replies(context, question, oracle, replies, teacher, tool_env, audit=audit, prototype=prototype,
                                 rule="v3" if prototype else RULE)
    return {"query_id": context["query_id"], "call": context["call"], "state": context["kind"], "needed": context["needed"],
            "prompt_tokens": context["prompt_tokens"], **scored}


def differ(g: dict[str, Any]) -> bool:
    """The group can teach something: its usable replies do not all get the same score."""
    return len({round(r["total"], 6) for r in g["replies"] if r["total"] is not None}) > 1


def summarize(groups: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cuts = [("all", lambda g: True), ("something needed in the context", lambda g: g["needed"]),
            ("nothing needed in the context", lambda g: not g["needed"])]
    cuts += [(f"state: {state}", lambda g, state=state: g["state"] == state) for state in sorted({g["state"] for g in groups})]
    for name, wanted in cuts:
        chosen = [g for g in groups if wanted(g)]
        replies = [r for g in chosen for r in g["replies"] if r["total"] is not None]
        kinds: dict[str, list[float]] = {}
        for r in replies:
            kinds.setdefault(r["kind"], []).append(r["total"])
        edits = [r for r in replies if r["kind"] == "applied edit"]
        out[name] = {
            "groups": len(chosen), "replies": len(replies),
            "groups_where_scores_differ": sum(differ(g) for g in chosen),
            "groups_with_an_applied_edit": sum(any(r["kind"] == "applied edit" for r in g["replies"]) for g in chosen),
            "groups_with_two_or_more_distinct_positive_scores": sum(
                len({round(r["total"], 6) for r in g["replies"] if r["total"]}) > 1 for g in chosen),
            "mean_score": round(statistics.mean(r["total"] for r in replies), 3) if replies else None,
            "by_kind (count, mean score)": {k: [len(v), round(statistics.mean(v), 3)] for k, v in sorted(kinds.items(), key=lambda kv: -len(kv[1]))},
            "applied_edits": len(edits),
            "applied_edits_scoring_zero": sum(r["total"] == 0 for r in edits),
            "  zero on space": sum(r["space"] == 0 for r in edits),
            "  zero on retention": sum(r["space"] != 0 and r["retention"] == 0 for r in edits),
            "  zero on faithfulness": sum(r["space"] != 0 and r["faithfulness"] == 0 for r in edits),
            "no_verdict": sum(r["total"] is None for g in chosen for r in g["replies"]),
        }
    return out


async def main_async(args: argparse.Namespace) -> None:
    import modal

    contexts = [json.loads(line) for line in (OUT / f"points_{args.name}.jsonl").read_text(encoding="utf-8").splitlines()]
    half = args.groups // 2                 # one point per episode in the file, so no question repeats
    chosen = [c for c in contexts if c["needed"]][:args.groups - half] + [c for c in contexts if not c["needed"]][:half]
    questions = {r["query_id"]: r for r in map(json.loads, browsecomp.QUESTIONS.read_text().splitlines())}
    evidence, gold = bcp.load_qrels()
    env = dotenv_values(".env")
    os.environ["OPENAI_API_KEY"] = env["TEACHCLM_API_KEY"]
    adapter = args.adapter.replace("/", "-")                     # a trained adapter, from infra/serve_lora.py
    api_base = modal.Function.from_name("teachclm-vllm-lora" if adapter else "teachclm-vllm", "serve").get_web_url() + "/v1"
    tool_env = {"BCP_URL": modal.Cls.from_name("teachclm-bcp-retriever", "Retriever")().web.get_web_url(),
                "BCP_TOOL_KEY": env["BCP_TOOL_KEY"]}
    short = args.model.rsplit("/", 1)[-1]                       # file names carry the short model name
    teacher = Teacher(env["fireworks_api_key" if args.model.startswith(FIREWORKS) else "personal_anthropic_key"],
                      model=args.model, parallel=args.teacher_parallel, cache_path=str(OUT / f"cache_{short}.jsonl"))
    limit = asyncio.Semaphore(args.parallel)

    async def one(context: dict[str, Any]) -> dict[str, Any] | None:
        q = questions[context["query_id"]]
        oracle = bcp.oracle(q["query"], q["answer"], evidence.get(q["query_id"], ()), gold.get(q["query_id"], ()))
        async with limit:
            try:
                result = await group(context, q, oracle, teacher, api_base, tool_env, audit=args.audit,
                                     served=adapter or "qwen35-9b", prototype=args.prototype)
            except Exception as exc:  # noqa: BLE001
                print(f"FAILED group {context['query_id']}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                return None
        print(f"group {context['query_id']} ({context['kind']}, {'needed' if context['needed'] else 'nothing needed'}): "
              + ", ".join(f"{r['kind']}={r['total'] if r['total'] is None else round(r['total'], 2)}" for r in result["replies"]), flush=True)
        return result

    groups = [g for g in await asyncio.gather(*(one(c) for c in chosen)) if g]
    summary = summarize(groups)
    (OUT / f"pilot_{args.name}_{adapter + '_' if adapter else ''}{'proto_' if args.prototype else ''}{short}.json").write_text(json.dumps({"summary": summary, "groups": groups}, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1))
    print("teacher usage:", teacher.usage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="table2")
    parser.add_argument("--groups", type=int, default=40)
    parser.add_argument("--audit", action="store_true", help="also list every misstatement in the notes (not scored)")
    parser.add_argument("--parallel", type=int, default=5)
    parser.add_argument("--teacher-parallel", type=int, default=12)
    parser.add_argument("--prototype", action="store_true", help="also record what the candidate reward rules need")
    parser.add_argument("--adapter", default="", help="sample from this trained adapter (<run>/<step>) instead of the base model")
    parser.add_argument("--model", default=DEEPSEEK)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
