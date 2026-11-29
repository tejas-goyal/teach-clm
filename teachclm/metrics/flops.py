"""Inference FLOPs per episode, computed with the CLM paper's own formula.

We hand the paper's `clm_harness.flops_metrics.compute_trajectory_flops` a minimal ATIF-CTX
trajectory in which every LM call carries its exact `prompt_token_ids`. That selects its
"server_token_ids" path: KV-cache reuse is modelled by prefix matching at vLLM's 16-token
block level, so an append-only turn only pays for its new tokens, while an edit that rewrites
earlier context re-prefills everything after the edit point. The headline number
(`cache_aware_flops`) is linear projections + O(L^2) attention, as in the paper.

Summary calls made by a harness (the Summarize baseline) are not agent steps; pass their
token counts as `aux_prefill_tokens` / `aux_gen_tokens` so they are billed too.

    calls = [CallRecord(prompt_token_ids=ids, completion_tokens=n) for each LM call]
    episode_flops(calls, model_key="9b")["cache_aware_flops"]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from clm_harness.agent_trajectory_format.models import Agent, Metrics, Segment, Step, Trajectory
from clm_harness.flops_metrics import compute_trajectory_flops


@dataclass
class CallRecord:
    """What FLOPs accounting needs from one LM call."""

    prompt_token_ids: list[int]
    completion_tokens: int


def _extends(prev: Sequence[int], cur: Sequence[int]) -> bool:
    return len(cur) >= len(prev) and list(cur[: len(prev)]) == list(prev)


def to_atif(calls: Sequence[CallRecord], agent_name: str = "teachclm") -> Trajectory:
    """Build the minimal ATIF-CTX trajectory: one agent step per call, and a new segment
    wherever a prompt does not extend the previous one (a context edit or compaction)."""
    segments: list[Segment] = []
    prev: list[int] | None = None
    for step_id, call in enumerate(calls, start=1):
        if prev is None or not _extends(prev, call.prompt_token_ids):
            segments.append(Segment(
                segment_id=len(segments) + 1,
                parent_segment_id=len(segments) or None,
                input_context=[],
            ))
        segments[-1].steps.append(Step(
            step_id=step_id,
            source="agent",
            metrics=Metrics(
                prompt_token_ids=list(call.prompt_token_ids),
                completion_tokens=int(call.completion_tokens),
            ),
        ))
        prev = list(call.prompt_token_ids)
    return Trajectory(agent=Agent(name=agent_name), segments=segments)


def episode_flops(
    calls: Sequence[CallRecord],
    *,
    model_key: str | None = "9b",
    n_body: float | None = None,
    aux_prefill_tokens: int = 0,
    aux_gen_tokens: int = 0,
    n_aux_calls: int = 0,
) -> dict[str, Any]:
    """FLOPs and token counts for one episode (the dict `compute_trajectory_flops` returns).

    Headline: `out["cache_aware_flops"]`. For a model without CLM constants, pass
    `model_key=None, n_body=<non-embedding params>` (linear term only).
    """
    if not calls:
        raise ValueError("episode_flops needs at least one LM call")
    if any(not c.prompt_token_ids for c in calls):
        raise ValueError("every call needs prompt_token_ids (exact prefix accounting)")
    out = compute_trajectory_flops(
        to_atif(calls),
        model_key=model_key,
        n_body=n_body,
        aux_prefill_tokens=aux_prefill_tokens,
        aux_gen_tokens=aux_gen_tokens,
        n_aux_calls=n_aux_calls,
    )
    assert out["prefill_source"] == "server_token_ids", out["prefill_source"]
    return out


def call_record_from_messages(
    messages: list[dict[str, Any]],
    completion_tokens: int,
    encode: Callable[[list[dict[str, Any]]], list[int]],
) -> CallRecord:
    """CallRecord from the exact message list sent, using `encode` to render it to the
    model's prompt token ids (e.g. `teachclm.rl.qwen_chat.encode_prompt`)."""
    return CallRecord(prompt_token_ids=encode(messages), completion_tokens=completion_tokens)
