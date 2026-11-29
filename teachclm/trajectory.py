"""Records shared by the agent loop, evals, FLOPs, the teacher and RL.

One `LMCall` per model call (exact prompt token ids, generated tokens, what the turn did),
one `Episode` per task attempt. `Episode.result()` is the JSON row an eval writes;
`Episode.calls` carries what RL and FLOPs accounting need.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class LMCall:
    turn: int                              # 1-based LM-call index in the episode
    prompt_ids: list[int]                  # exact prompt token ids sent
    n_completion: int                      # tokens generated
    action: str                            # command | done | no_tool_call | context_status | format_error
    command: Optional[str] = None
    completion_ids: Optional[list[int]] = None   # exact generated ids (RL engine only)
    logprobs: Optional[list[float]] = None
    edit_only: bool = False                # CLM's free turn: applied context edit, no output, exit 0
    ctx_changed: bool = False              # the context file edit was applied this turn
    return_code: Optional[int] = None
    context_tokens: int = 0                # context size (CLM's calibrated count) when the call was made
    stop_reason: str = "stop"


@dataclass
class Episode:
    task_id: str
    policy: str
    n: int
    calls: list[LMCall] = field(default_factory=list)
    answers: dict[int, str] = field(default_factory=dict)
    grade: dict[str, Any] = field(default_factory=dict)
    stop_reason: str = ""
    edits: list[dict[str, Any]] = field(default_factory=list)  # EditRecord dicts (before/after text)
    aux_prefill_tokens: int = 0            # summary calls (Summarize baseline)
    aux_gen_tokens: int = 0
    n_aux_calls: int = 0
    flops: dict[str, Any] = field(default_factory=dict)
    counters: dict[str, Any] = field(default_factory=dict)
    wall_s: float = 0.0

    @property
    def score(self) -> float:
        return float(self.grade.get("score", 0.0))

    @property
    def success(self) -> bool:
        return bool(self.grade.get("success", False))

    @property
    def no_tool_call(self) -> bool:
        return not any(c.action in ("command", "done") for c in self.calls)

    @property
    def format_failure(self) -> bool:
        return any(c.action == "format_error" for c in self.calls)

    def result(self, keep_edits: bool = True) -> dict[str, Any]:
        """JSON row for evals (no token ids)."""
        return {
            "task_id": self.task_id, "policy": self.policy, "n": self.n,
            "score": self.score, "success": self.success, "n_correct": self.grade.get("n_correct"),
            "f1": self.grade.get("f1"), "answers": {str(k): v for k, v in self.answers.items()},
            "stop_reason": self.stop_reason, "wall_s": round(self.wall_s, 1),
            "n_calls": len(self.calls),
            "n_edits": sum(c.ctx_changed for c in self.calls),
            "n_edit_only": sum(c.edit_only for c in self.calls),
            "prompt_tokens": sum(len(c.prompt_ids) for c in self.calls),
            "completion_tokens": sum(c.n_completion for c in self.calls),
            "max_context_tokens": max((len(c.prompt_ids) for c in self.calls), default=0),
            "cache_aware_flops": self.flops.get("cache_aware_flops"),
            "naive_flops": self.flops.get("naive_flops"),
            "aux": {"prefill": self.aux_prefill_tokens, "gen": self.aux_gen_tokens, "calls": self.n_aux_calls},
            "counters": self.counters,
            "actions": [c.action for c in self.calls],
            "edits": self.edits if keep_edits else [],
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
