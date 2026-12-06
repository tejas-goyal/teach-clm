"""Arm T rollout on MEM1: one sampled reply from a near-full snapshot, rewarded per edit.

Used by teachclm.rl.stepwise_skyrl (TEACHCLM_ROLLOUT=teachclm.rl.edit_rollout:edit_rollout). The
dataset row carries a snapshot (teachclm.rl.snapshots): the exact messages an LM call of a CLM
episode saw, the protected prefix and the answers recorded so far. The rollout rebuilds that
state (fresh sandbox + ContextEnv with the eval settings), samples ONE reply from the current
policy, runs it exactly as the agent loop would (ContextEnv.step: write the context file, run the
command, apply any edit), and scores it:

    applied edit (the context changed)  ->  reward function (default: edit_formula, Tejas's design)
    anything else (search, answer, no tool call, cut off, rejected edit)  ->  0

One row per sample; SkyRL's GRPO compares the group's samples of the same snapshot. The reward
function is chosen with TEACHCLM_EDIT_REWARD ("formula", or "module:function" taking
(before, after, task, answered, tokens_before, tokens_after) -> (score, info dict)).
No search runs during arm T: a `search` reply is not an edit, and the retriever URL is unset so
it fails fast.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import json
import os
from typing import Any, Callable

from clm_harness.context_env.edit_gate import resolve_allow_edit_growth
from clm_harness.context_env.env import ContextEnv
from clm_harness.context_env.paths import Paths
from clm_harness.context_utils.context_string import render_editable
from clm_harness.utils.tool_schemas import BASH_TOOL

from teachclm.agent.lm import as_lm_client
from teachclm.agent.loop import episode_settings, extract_tool_call
from teachclm.agent.policies import OBS_CFG, make_policy
from teachclm.agent.sandbox import LocalSandbox
from teachclm.reward.edit_formula import edit_score
from teachclm.rl.qwen_chat import encode_prompt, parse_completion
from teachclm.rl.stepwise import EpisodeResult, StepRecord
from teachclm.tasks.mem1_qa import Mem1Task, em


def _formula(before, after, task, answered, tokens_before, tokens_after) -> tuple[float, dict]:
    s = edit_score(before, after, task, answered, tokens_before=tokens_before, tokens_after=tokens_after)
    return s.score, {"space": s.space, "retention": s.retention, "faithful": s.faithful}


def reward_fn() -> Callable[..., tuple[float, dict]]:
    name = os.environ.get("TEACHCLM_EDIT_REWARD", "formula")
    if name == "formula":
        return _formula
    module, _, attr = name.partition(":")
    return getattr(importlib.import_module(module), attr)


def _cfg() -> dict:
    return json.loads(os.environ.get("TEACHCLM_EPISODE_CFG", "{}") or "{}")


async def edit_sample(snap: dict, lm, *, settings: dict, reward: Callable | None = None,
                      compact_notice: bool | None = None) -> dict[str, Any]:
    """Rebuild a snapshot, sample one reply with `lm` (teachclm.agent.lm.LMClient), run and score it."""
    task = Mem1Task.from_dict(snap["task"])
    messages = copy.deepcopy(snap["messages"])
    protect = int(snap["protect"])
    answered = {int(k): v for k, v in (snap.get("answered") or {}).items()}
    pol = make_policy("clm", settings["budget_tokens"], settings["reserve_tokens"], settings["prompt_addendum"])
    pol.budget.protect_prefix = protect
    sb = LocalSandbox(env={"TEACHCLM_RETRIEVER_URL": "http://127.0.0.1:9", "TEACHCLM_N": str(task.n)})
    sb.answers_path.write_text(json.dumps({str(k): v for k, v in answered.items()}))
    ctx = ContextEnv(paths=Paths(sb.paths_namespace()), budget=pol.budget, protect=protect, persistent_bash=True,
                     command_timeout=min(int(settings["command_timeout"]), 30),
                     observation_max_chars=settings["observation_max_chars"], obs_cfg=OBS_CFG,
                     allow_edit_growth=resolve_allow_edit_growth(settings["edit_gate"]),
                     context_budget_tokens=settings["budget_tokens"])
    out: dict[str, Any] = {"reward": 0.0, "is_edit": False, "action": "none", "info": {}}
    try:
        await ctx.setup_dirs(sb)
        enable_thinking = settings["enable_thinking"]
        if compact_notice is None:
            compact_notice = os.environ.get("TEACHCLM_ARMT_COMPACT_NOTICE", "0") == "1"
        last = str(messages[-1].get("content") or "") if messages else ""
        if compact_notice and not last.startswith("CONTEXT BUDGET NUDGE (URGENT)"):
            # the harness's own urgent nudge (BudgetController.persistent_nudge_message), so the
            # sampled reply is an edit attempt and the reward grades how it edits
            tc = pol.budget.count(messages)
            messages.append({"role": "user", "content": pol.budget.persistent_nudge_message(tc, ratio=0.8)})
            out["notice"] = True
        prompt_ids = encode_prompt(messages, tools=[BASH_TOOL], tokenizer=lm.tokenizer, enable_thinking=enable_thinking)
        out["prompt_ids"] = list(prompt_ids)
        gen = await lm.generate(prompt_ids, max_tokens=settings["max_tokens_per_turn"])
        if gen is None:
            out["action"] = "prompt_too_long"
            return out
        out.update(gen=gen)
        msg, fmt_err = parse_completion(gen.text, tools=[BASH_TOOL], thinking=enable_thinking)
        msg["content"] = msg.get("content") or ""
        if gen.stop_reason == "length":
            msg.pop("tool_calls", None)
            fmt_err = True
        action = extract_tool_call(msg)
        out["action"] = "format_error" if fmt_err and action["type"] == "no_tool_call" else action["type"]
        if action["type"] not in ("command", "done"):
            return out
        before_text = render_editable(messages, protect=protect)
        command = action.get("command") or ""
        obs = await ctx.step(command, messages, environment=sb, pending=msg)
        if not obs.ctx_changed:
            first = command.strip().split(maxsplit=1)[0] if command.strip() else ""
            out["action"] = first if first in ("search", "answer") else (
                "submit" if action["type"] == "done" else "other_command")
            if first == "answer" and os.environ.get("TEACHCLM_ARMT_ANSWER_REWARD", "zero") == "em":
                # Tejas's rule for a reply that answers: 1 if right, else 0 (here: this sub-question,
                # by exact match, and only if it was not already answered correctly)
                new = {int(k): v for k, v in json.loads(sb.answers_path.read_text() or "{}").items()}                     if sb.answers_path.exists() else {}
                gained = [k for k, v in new.items() if answered.get(k) != v
                          and em(v, task.subquestions[k - 1].aliases) and not em(answered.get(k), task.subquestions[k - 1].aliases)]
                out["reward"] = 1.0 if gained else 0.0
                out["info"] = {"answer_correct": bool(gained)}
            return out
        out["action"] = "edit"
        after_text = render_editable(messages, protect=protect)
        tokens_after = len(encode_prompt(messages, tools=[BASH_TOOL], tokenizer=lm.tokenizer,
                                         enable_thinking=enable_thinking))
        out["before"], out["after"] = before_text, after_text
        out["is_edit"] = True
        try:
            res = (reward or reward_fn())(before_text, after_text, task, answered, len(prompt_ids), tokens_after)
            if inspect.isawaitable(res):  # LLM teacher: async calls
                res = await res
            score, info = res
        except Exception as exc:  # noqa: BLE001 - a teacher failure must not become a "bad edit" signal
            out.update(exclude=True, info={"reward_error": f"{type(exc).__name__}: {exc}"[:300]})
            return out
        out.update(reward=float(score), info={**info, "tokens_before": len(prompt_ids), "tokens_after": tokens_after})
        return out
    finally:
        sb.cleanup()
        try:
            ctx.host_mirror.unlink(missing_ok=True)
        except OSError:
            pass


async def edit_rollout(prompt: list[dict], extras: dict, llm) -> EpisodeResult:
    snap = json.loads(extras["snapshot_json"])
    task = Mem1Task.from_dict(snap["task"])
    settings = episode_settings({"context_budget_tokens": 8192, **_cfg()}, task.n)
    res = await edit_sample(snap, as_lm_client(llm), settings=settings)
    gen = res.get("gen")
    steps = []
    if gen is not None and gen.token_ids:
        steps = [StepRecord(list(res["prompt_ids"]), list(gen.token_ids),
                            list(gen.logprobs or [0.0] * len(gen.token_ids)), edit_only=res["is_edit"])]
    return EpisodeResult(
        steps=steps, score=res["reward"], success=False, reward=res["reward"],
        no_tool_call=res["action"] == "no_tool_call", format_failure=res["action"] == "format_error",
        stop_reason=gen.stop_reason if gen is not None else "error",
        info={"snapshot": snap.get("id"), "action": res["action"], "is_edit": res["is_edit"],
              "exclude": bool(res.get("exclude")), **res["info"]},
    )
