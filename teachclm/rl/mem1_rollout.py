"""Arm A rollout on MEM1 QA: one CLM episode of the current policy, as training rows.

Used by teachclm.rl.stepwise_skyrl (TEACHCLM_ROLLOUT=teachclm.rl.mem1_rollout:clm_rollout). The
episode runs on the same loop as the evals (teachclm.agent.loop.run_episode), with SkyRL's engine
as the model, so every LM call becomes one training row with its exact prompt ids, generated ids and
logprobs, and CLM's edit-only flag for the efficiency bonus.

Settings come from env TEACHCLM_EPISODE_CFG (JSON, same keys as an eval config, see
teachclm.agent.loop.episode_settings); the task itself rides in the dataset row (`task_json`).
TEACHCLM_SUCCESS_THRESHOLD (default 1.0 = all sub-questions right) gates CLM's efficiency term.
"""

from __future__ import annotations

import json
import os

from teachclm.agent.lm import as_lm_client
from teachclm.agent.loop import episode_settings, run_episode
from teachclm.rl.stepwise import EpisodeResult, StepRecord
from teachclm.tasks.mem1_qa import Mem1Task


def _cfg() -> dict:
    return json.loads(os.environ.get("TEACHCLM_EPISODE_CFG", "{}") or "{}")


async def clm_rollout(prompt: list[dict], extras: dict, llm) -> EpisodeResult:
    task = Mem1Task.from_dict(json.loads(extras["task_json"]))
    cfg = _cfg()
    settings = episode_settings({"context_budget_tokens": 8192, **cfg}, task.n)
    ep = await run_episode(task, "clm", lm=as_lm_client(llm), retriever_url=os.environ["TEACHCLM_RETRIEVER_URL"],
                           keep_tokens=True, **settings)
    steps = [StepRecord(list(c.prompt_ids), list(c.completion_ids), list(c.logprobs or [0.0] * len(c.completion_ids)),
                        edit_only=c.edit_only)
             for c in ep.calls if c.completion_ids]
    threshold = float(os.environ.get("TEACHCLM_SUCCESS_THRESHOLD", "1.0"))
    return EpisodeResult(
        steps=steps,
        score=ep.score,
        success=ep.score >= threshold,
        flops=float(ep.flops.get("cache_aware_flops") or 0.0),
        no_tool_call=ep.no_tool_call,
        format_failure=ep.format_failure,
        stop_reason=ep.calls[-1].stop_reason if ep.calls else "error",
        info={"task_id": task.id, "stop": ep.stop_reason, "n_edits": sum(c.ctx_changed for c in ep.calls),
              "counters": ep.counters},
    )
