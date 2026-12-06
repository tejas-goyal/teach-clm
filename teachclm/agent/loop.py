"""The agent loop (M3): one episode of a policy on a task, in token space.

Follows the paper's ClmAgent.run (clm_harness/clm_agent/harness.py @4831982) turn for turn:
finalize notice near the end -> budget check (nudge / roll back / final turn / stop) -> LM call
-> parse the single bash tool call -> ContextEnv.step (write the context mirror, run the
command, apply any edit the model made to the mirror) -> append the turn -> stop on a
successful submit. A pure context edit (applied, no output, exit 0) is a free turn that does
not use a task step. What differs from ClmAgent, and why:

- The model is called in token space: we render the prompt (teachclm.rl.qwen_chat), send token
  ids, and parse the reply ourselves, so evals and RL share one code path and FLOPs are exact.
  Token counts for the budget are calibrated from our exact prompt length.
- Each episode runs in a LocalSandbox (a private directory) instead of a Harbor container.
- Harness-side policies (Full / Truncate / Summarize) are hooks before each call.
- ClmAgent's module imports litellm and Harbor, so its two small helpers (`_extract_tool_call`,
  `ctx_turn_is_free`) are copied here rather than imported.
"""

from __future__ import annotations

import json
import os
import time
import copy
from typing import Any, Callable, Optional

from clm_harness.context_env.edit_gate import resolve_allow_edit_growth
from clm_harness.context_env.env import ContextEnv
from clm_harness.context_env.paths import Paths
from clm_harness.context_utils.context_string import render_editable
from clm_harness.utils.finish_policy import SUBMIT_MARKER, is_submit_command
from clm_harness.utils import tokens as clm_tokens
from clm_harness.utils.tool_schemas import BASH_TOOL

from teachclm.agent.lm import LMClient
from teachclm.agent.policies import CLM_EDIT_GATE, INSTANCE_TEMPLATE, OBS_CFG, Policy, make_policy
from teachclm.agent.sandbox import LocalSandbox
from teachclm.metrics.edits import EditRecord
from teachclm.metrics.flops import CallRecord, episode_flops
from teachclm.rl.qwen_chat import encode_prompt, parse_completion
from teachclm.tasks.base import Task
from teachclm.tasks.qa_tools import read_answers
from teachclm.trajectory import Episode, LMCall

FINALIZE_NUDGE_TURNS = 3
NO_TOOL_CALL_NOTE = ("(No tool call in your last turn. When ready, issue your next `bash` command to "
                     "continue the task.)")


def ctx_turn_is_free(*, ctx_changed: bool, return_code: int, task_output_empty: bool) -> bool:
    """Copied from clm_harness.clm_agent.harness: only a pure compaction is free."""
    return bool(ctx_changed and task_output_empty and return_code == 0)


def extract_tool_call(msg: dict) -> dict[str, Any]:
    """Copied from clm_harness.clm_agent.harness._extract_tool_call (keeps only the first call)."""
    tool_calls = msg.get("tool_calls")
    if not tool_calls:
        return {"type": "no_tool_call", "tool_call_id": None}
    tc = tool_calls[0]
    msg["tool_calls"] = [tc]
    fn = tc.get("function", {})
    tool_call_id = tc.get("id")
    if fn.get("name", "") == "context_status":
        return {"type": "context_status", "tool_call_id": tool_call_id}
    if fn.get("name", "") != "bash":
        return {"type": "no_tool_call", "tool_call_id": tool_call_id}
    args_raw = fn.get("arguments", "{}")
    if isinstance(args_raw, str):
        try:
            args = json.loads(args_raw)
        except json.JSONDecodeError:
            return {"type": "no_tool_call", "tool_call_id": tool_call_id}
    else:
        args = args_raw
    if not isinstance(args, dict):
        return {"type": "no_tool_call", "tool_call_id": tool_call_id}
    command = str(args.get("command") or "").strip()
    if is_submit_command(command):
        return {"type": "done", "command": command, "tool_call_id": tool_call_id}
    return {"type": "command", "command": command, "tool_call_id": tool_call_id}


def finalize_notice(step: int, max_steps: int, n_lm_calls: int, lm_call_cap: int) -> Optional[dict]:
    """ClmAgent._finalize_nudge with its defaults (3 turns, counted on steps or LM calls)."""
    left = max_steps - step
    if lm_call_cap:
        left = min(left, max(lm_call_cap - n_lm_calls, 0))
    if left > FINALIZE_NUDGE_TURNS:
        return None
    head = ("FINAL TURN: this is your LAST action before the session ends." if left <= 1
            else f"Only {left} turns remain before this session ends.")
    tail = ("Stop exploring now: make sure you have produced your final submission exactly as the task "
            "requires (e.g. written the required output/answer/program to the location and format it "
            "specifies), then issue the submit command.")
    return {"role": "user", "content": f"[SYSTEM NOTICE] {head} {tail}"}


def _summarize_lm(lm: LMClient, enable_thinking: bool, max_tokens: int = 1024):
    """Plain LM call for the Summarize baseline: (text, prompt_tokens, completion_tokens)."""

    async def call(messages):
        ids = encode_prompt(messages, tools=None, tokenizer=lm.tokenizer, enable_thinking=enable_thinking)
        gen = await lm.generate(ids, max_tokens=max_tokens)
        if gen is None:
            return "", len(ids), 0
        if gen.stop_reason == "length":  # a cut-off summary is not used (billed all the same)
            return "", len(ids), gen.n_tokens
        msg, _ = parse_completion(gen.text, tools=None, thinking=enable_thinking)
        return msg.get("content") or "", len(ids), gen.n_tokens

    return call


async def run_episode(
    task: Task,
    policy: str | Policy,
    *,
    lm: LMClient,
    retriever_url: str,
    budget_tokens: int,
    max_steps: int = 40,
    max_tokens_per_turn: int = 2048,
    enable_thinking: bool = False,
    reserve_tokens: int = 2048,
    command_timeout: int = 120,
    observation_max_chars: int = 10000,
    flops_model_key: Optional[str] = "9b",
    edit_gate: str = CLM_EDIT_GATE,
    keep_tokens: bool = False,
    sandbox: Optional[LocalSandbox] = None,
    snapshot_hook: Optional[Callable[[dict], None]] = None,
    prompt_addendum: str = "",
) -> Episode:
    """One episode. `snapshot_hook`, if given, is called before every LM call with the exact state the
    call sees (a copy of the messages, the protected prefix length, the controller's token count,
    the answers recorded so far): arm T starts its single-edit samples from these
    (teachclm.rl.snapshots)."""
    t_start = time.time()
    pol = policy if isinstance(policy, Policy) else make_policy(policy, budget_tokens, reserve_tokens, prompt_addendum)
    budget = pol.budget
    summarize_lm = _summarize_lm(lm, enable_thinking)
    sb = sandbox or LocalSandbox(env={"TEACHCLM_RETRIEVER_URL": retriever_url, "TEACHCLM_N": str(task.n)})
    ctx = ContextEnv(paths=Paths(sb.paths_namespace()), budget=budget, protect=2, persistent_bash=True,
                     command_timeout=command_timeout, observation_max_chars=observation_max_chars, obs_cfg=OBS_CFG,
                     allow_edit_growth=resolve_allow_edit_growth(edit_gate),
                     context_budget_tokens=budget_tokens if pol.uses_ctx_file else 0)
    ep = Episode(task_id=task.id, policy=pol.name, n=task.n)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": pol.system_prompt()},
        {"role": "user", "content": INSTANCE_TEMPLATE.replace("{{task}}", task.instruction().strip())},
    ]
    protect = 2
    rolled_back_cmds: list[str] = []
    ledger_index: Optional[int] = None
    lm_call_cap = 2 * max_steps + 24
    max_total_iters = 2 * max_steps + 8 + (min(budget.max_num_retry_on_limit, max_steps))
    step = total_iters = n_lm_calls = free_turns = 0
    stop_reason = "max_steps"
    try:
        await ctx.setup_dirs(sb)
        while step < max_steps and total_iters < max_total_iters:
            total_iters += 1
            fin = finalize_notice(step, max_steps, n_lm_calls, lm_call_cap)
            if fin is not None:
                messages.append(fin)

            prep = await pol.before_call(messages, summarize_lm=summarize_lm)
            if prep.messages is not messages:
                messages[:] = prep.messages
            ep.aux_prefill_tokens += prep.aux_prefill
            ep.aux_gen_tokens += prep.aux_gen
            ep.n_aux_calls += prep.aux_calls

            dec = budget.evaluate(messages)
            messages.extend(dec.messages)
            if dec.action == "rollback":
                dropped, after = budget.rollback_to_margin(messages, protect=protect)
                for m in dropped:
                    for tc in m.get("tool_calls") or []:
                        try:
                            cmd = json.loads(tc["function"]["arguments"]).get("command", "")
                        except Exception:  # noqa: BLE001
                            cmd = ""
                        cmd = " ".join(cmd.split())[:70]
                        if cmd and cmd not in rolled_back_cmds:
                            rolled_back_cmds.append(cmd)
                del rolled_back_cmds[:-5]
                content = budget.rollback_message(len(dropped), after, rolled_back_cmds)
                if ledger_index is None:
                    ledger_index = protect
                    messages.insert(protect, {"role": "user", "content": content})
                    protect += 1
                    budget.protect_prefix = protect
                    ctx.protect = protect
                else:
                    messages[ledger_index]["content"] = content
            if dec.action == "stop":
                stop_reason = "context_budget"
                break
            if lm_call_cap and n_lm_calls >= lm_call_cap:
                stop_reason = "lm_call_cap"
                break

            prompt_ids = encode_prompt(messages, tools=[BASH_TOOL], tokenizer=lm.tokenizer,
                                       enable_thinking=enable_thinking)
            if snapshot_hook is not None and pol.uses_ctx_file:
                snapshot_hook({"messages": copy.deepcopy(messages), "protect": protect, "turn": n_lm_calls + 1,
                               "step": step, "token_count": dec.token_count, "prompt_tokens": len(prompt_ids),
                               "answered": {str(k): v for k, v in read_answers(sb.answers_path).items()}})
            gen = await lm.generate(prompt_ids, max_tokens=max_tokens_per_turn)
            n_lm_calls += 1
            if gen is None:
                stop_reason = "context_window"
                break
            budget.calibrate({"usage": {"prompt_tokens": len(prompt_ids)}}, messages)
            msg, fmt_err = parse_completion(gen.text, tools=[BASH_TOOL], thinking=enable_thinking)
            msg["content"] = msg.get("content") or ""
            if gen.stop_reason == "length":
                # Cut off at the token limit: never run a half-written command (e.g. half a heredoc
                # rewriting the context file). The turn counts as a format failure.
                msg.pop("tool_calls", None)
                fmt_err = True
            action = extract_tool_call(msg)
            call = LMCall(turn=n_lm_calls, prompt_ids=list(prompt_ids), n_completion=gen.n_tokens,
                          action="format_error" if fmt_err and action["type"] == "no_tool_call" else action["type"],
                          command=action.get("command"), context_tokens=dec.token_count,
                          stop_reason=gen.stop_reason)
            if keep_tokens:
                call.completion_ids, call.logprobs = gen.token_ids, gen.logprobs
            ep.calls.append(call)

            if action["type"] == "no_tool_call":
                msg.pop("tool_calls", None)
                messages.append(msg)
                messages.append({"role": "user", "content": NO_TOOL_CALL_NOTE})
                step += 1
                continue
            if action["type"] == "context_status":
                messages.append(msg)
                messages.append({"role": "tool", "content": ctx.status_line(messages, dec.token_count),
                                 "tool_call_id": action.get("tool_call_id") or ""})
                step += 1
                continue

            command = action.get("command") or ""
            if pol.uses_ctx_file:
                before_text = render_editable(messages, protect=ctx.protect)
                answered_before = read_answers(sb.answers_path)
                obs = await ctx.step(command, messages, environment=sb, pending=msg)
                result, ctx_changed = obs.result, bool(obs.ctx_changed)
                tool_content = sb.to_fake(obs.render())
                if ctx_changed:
                    ep.edits.append(EditRecord(task.id, n_lm_calls, before_text,
                                               render_editable(messages, protect=ctx.protect),
                                               answered=answered_before, meta={"command": command[:2000]}).__dict__)
            else:  # baselines have no context file: run the command in the persistent shell, and
                # cap an oversized newest output exactly as ContextEnv does for CLM (no size readout)
                result = await ctx.execute(command, sb)
                ctx_changed = False
                block = ctx.append_submit_warning(command, ctx.format_tool_result(result))
                if pol.manages_history:  # old turns will be dropped/summarized: cap against what stays
                    pin = 3 if len(messages) > 2 and str(messages[2].get("content", "")).startswith(
                        "[Summary of earlier work") else 2
                    kept = messages[:pin]
                else:
                    kept = messages
                tool_content = sb.to_fake(budget.cap_newest_output(kept + [msg], block))
            call.ctx_changed = ctx_changed
            call.return_code = result.return_code
            messages.append(msg)
            messages.append({"role": "tool", "tool_call_id": action.get("tool_call_id") or "", "content": tool_content})

            if (action["type"] == "done" and result.return_code == 0 and SUBMIT_MARKER in (tool_content or "")):
                stop_reason = "submitted"
                break
            output_empty = not (result.stdout or "").strip() and not (result.stderr or "").strip()
            if ctx_turn_is_free(ctx_changed=ctx_changed, return_code=result.return_code,
                                task_output_empty=output_empty):
                call.edit_only = True
                free_turns += 1
            else:
                step += 1
        else:
            stop_reason = "max_steps" if step >= max_steps else "max_iters"
    finally:
        try:
            ep.answers = read_answers(sb.answers_path)
        finally:
            if sandbox is None:
                sb.cleanup()
            try:
                ctx.host_mirror.unlink(missing_ok=True)
            except OSError:
                pass

    ep.grade = task.grade(ep.answers)
    ep.stop_reason = stop_reason
    ep.counters = {"steps": step, "iters": total_iters, "free_turns": free_turns,
                   "n_ctx_syncs": ctx.n_ctx_syncs, "n_ctx_syncs_real": ctx.n_ctx_syncs_real,
                   "n_ctx_rejected": ctx.n_ctx_rejected, "n_nudges": budget.n_nudges,
                   "n_retry_on_limit": budget.n_retry_on_limit, "n_turns_rolled_back": budget.n_turns_rolled_back,
                   "n_length_stops": sum(c.stop_reason == "length" for c in ep.calls),
                   "token_count_method": clm_tokens.count_tokens(messages[:1])[1]}
    if ep.calls:
        ep.flops = episode_flops([CallRecord(c.prompt_ids, c.n_completion) for c in ep.calls],
                                 model_key=flops_model_key, n_body=None if flops_model_key else 1.0,
                                 aux_prefill_tokens=ep.aux_prefill_tokens, aux_gen_tokens=ep.aux_gen_tokens,
                                 n_aux_calls=ep.n_aux_calls)
    ep.wall_s = time.time() - t_start
    return ep


def max_steps_for(n: int, base: int = 40) -> int:
    """Task steps for an n-question task: each question needs ~1-2 searches + 1 answer command."""
    return max(base, 4 * n + 8)


def base_agent_config() -> dict:
    """The `agent:` block of configs/base.yaml (the shared settings of arm A and arm T)."""
    from pathlib import Path

    import yaml

    for path in (Path(__file__).resolve().parents[2] / "configs" / "base.yaml", Path("/root/configs/base.yaml")):
        if path.exists():
            agent = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("agent") or {}
            return {k: v for k, v in agent.items() if v != "TBD"}
    return {}


def episode_settings(cfg: dict, n: int) -> dict:
    """Agent settings: configs/base.yaml's agent block, overridden by the run config."""
    c = {**base_agent_config(), **cfg}
    return {
        "budget_tokens": int(c["context_budget_tokens"]),
        "reserve_tokens": int(c.get("reserve_tokens", c.get("context_budget_reserve_tokens", 2048))),
        "max_steps": max_steps_for(n, int(c.get("max_steps", 40))),
        "max_tokens_per_turn": int(c.get("max_tokens_per_turn", 2048)),
        "enable_thinking": bool(c.get("enable_thinking", False)),
        "observation_max_chars": int(c.get("observation_max_chars", 10000)),
        "command_timeout": int(c.get("command_timeout", 120)),
        "edit_gate": str(c.get("edit_gate", CLM_EDIT_GATE)),
        "flops_model_key": c.get("flops_model_key", "9b"),
        "prompt_addendum": str(c.get("prompt_addendum") or ""),
    }


async def eval_episode(task: Task, policy: str, *, lm, retriever_url: str, cfg: dict) -> dict:
    """Episode function for infra/run_eval.py. Each row carries the settings it ran with."""
    settings = episode_settings(cfg, task.n)
    ep = await run_episode(task, policy, lm=lm, retriever_url=retriever_url, **settings)
    from teachclm.agent.policies import describe

    row = ep.result()
    row["config"] = {**settings, "temperature": cfg.get("temperature"), "top_p": cfg.get("top_p"),
                     "git_sha": cfg.get("git_sha"), "model": cfg.get("model", "Qwen/Qwen3.5-9B"),
                     "model_revision": cfg.get("model_revision"), "served_model": cfg.get("served_model"),
                     "policy_settings": describe(make_policy(policy, settings["budget_tokens"],
                                                             settings["reserve_tokens"],
                                                             settings["prompt_addendum"]))}
    return row
