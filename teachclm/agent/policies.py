"""Context-management policies: CLM (the model edits its context file) and the harness-side
baselines Full, Truncate and Summarize.

Every policy runs the same loop (teachclm.agent.loop), the same bash tool, the same task text
and the same per-episode budget. They differ in three things:
- system prompt: CLM uses the paper's prompt unmodified; baselines use the same prompt with the
  "## Managing your context" section removed (they cannot edit their context);
- what happens near the budget: CLM gets the paper's budget controller with the settings of its
  search-QA config (clm_harness/configs/bcp.yaml: nudges at 25/50/75%, an urgent nudge every turn
  above 90%, roll back the newest turns and demand a compaction up to 6 times, edits must shrink
  the context); the rollback margin is scaled from 2048 to 1024 tokens for our 8K budget.
  Baselines manage the context themselves before each call;
- whether the context-size readout is shown (CLM only, as in the paper).

Full keeps everything; when the context passes the budget it gets the paper's fallback (one
final turn, then the episode ends). Truncate drops the oldest whole turns to fit. Summarize
replaces older turns with an LLM summary past 90% of the budget (the paper's main baseline is a
summarization harness; its exact prompt is not released, see teachclm.agent.baselines).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from typing import Any, Callable

import yaml
from clm_harness.utils.budget import BudgetController
from clm_harness.utils.finish_policy import FinishPolicy

from teachclm.agent.baselines import SUMMARY_HEADER, summarize, truncate

_PROMPTS = yaml.safe_load(files("clm_harness.clm_agent").joinpath("prompts.yaml").read_text(encoding="utf-8"))
CLM_SYSTEM_TEMPLATE: str = _PROMPTS["system_template"]
OBS_CFG: dict[str, Any] = _PROMPTS["observation"]
INSTANCE_TEMPLATE: str = yaml.safe_load(
    files("clm_harness.task_templates").joinpath("open_problems.yaml").read_text(encoding="utf-8")
)["instance_template"]

# The paper's BrowseComp-Plus settings (clm_harness/configs/bcp.yaml), margin scaled to an 8K budget
CLM_NUDGE_RATIOS = [0.25, 0.5, 0.75]
CLM_PERSISTENT_NUDGE_RATIO = 0.9
CLM_MAX_RETRY_ON_LIMIT = 6
CLM_RETRY_MARGIN = 1024          # bcp.yaml: 2048 at a 28672-token budget
CLM_EDIT_GATE = "shrink"         # bcp.yaml env CLM_EDIT_GATE
CLM_COMPACTION_HINT = (
    "Compact {ctx_file} by locating stale regions with code (match a turn by its "
    "[[CTX_TURN i ...]] header or a block by short start/end anchors) and replacing "
    "them with summaries — do not retype the text you remove. Compact settled spans; "
    "keep anything you have not finished using."
)
CTX_FILE = "/tmp/.live_ctx/LIVE_CTX_MAIN.txt"


def _system(template: str, budget_tokens: int, strict_target: int) -> str:
    budget_str = f"{strict_target or budget_tokens} tokens" if budget_tokens else "your model's full context window"
    return (template.replace("{{context_budget}}", budget_str)
            .replace("{{finish_instructions}}", FinishPolicy("submit").prompt_fragment()))


def with_addendum(template: str, addendum: str) -> str:
    """Extra context-management advice (e.g. Sahil's "compact early" prompt) appended to the end of the
    "## Managing your context" section, just before the finish instructions."""
    if not addendum:
        return template
    i = template.index("{{finish_instructions}}")
    indent = template[template.rindex("\n", 0, i) + 1: i]  # the template's own indentation, if any
    block = "\n".join((indent + line) if line.strip() else "" for line in addendum.strip().splitlines())
    return template[:i] + block.lstrip() + "\n\n" + indent + template[i:]


BASELINE_GOAL = ("**Goal: maximize task success** — keep going until the task is done or you run out of "
                 "budget (no penalty for extra turns). Your context budget is {{context_budget}}.\n\n")


def baseline_template() -> str:
    """CLM's system prompt with the "## Managing your context" section (the context-file protocol)
    replaced by its goal sentence and the budget, which apply to every policy."""
    start = CLM_SYSTEM_TEMPLATE.index("## Managing your context")
    end = CLM_SYSTEM_TEMPLATE.index("{{finish_instructions}}")
    return CLM_SYSTEM_TEMPLATE[:start] + BASELINE_GOAL + CLM_SYSTEM_TEMPLATE[end:]


@dataclass
class Prepared:
    messages: list[dict[str, Any]]
    aux_prefill: int = 0
    aux_gen: int = 0
    aux_calls: int = 0


class Policy:
    name = "base"
    uses_ctx_file = False
    manages_history = False  # drops/summarizes old turns itself before each call

    def __init__(self, budget_tokens: int, reserve_tokens: int = 2048, prompt_addendum: str = ""):
        self.budget_tokens = budget_tokens
        self.reserve_tokens = reserve_tokens
        self.prompt_addendum = (prompt_addendum or "").strip()
        if self.prompt_addendum and not self.uses_ctx_file:
            raise ValueError(f"prompt_addendum is for the CLM policy only, not {self.name}")
        self.budget = self.make_budget()

    def make_budget(self) -> BudgetController:
        # Paper's classic fallback: past the budget, one final turn, then stop. No nudges.
        return BudgetController(self.budget_tokens, reserve_tokens=self.reserve_tokens, nudge_ratios=[],
                                persistent_nudge_ratio=None, max_num_retry_on_limit=0)

    def system_prompt(self) -> str:
        return _system(baseline_template(), self.budget_tokens, self.budget.strict_target)

    async def before_call(self, messages, *, summarize_lm: Callable | None = None) -> Prepared:
        return Prepared(messages)


class Full(Policy):
    name = "full"


class Truncate(Policy):
    name = "truncate"
    manages_history = True

    async def before_call(self, messages, *, summarize_lm=None) -> Prepared:
        if self.budget.count(messages) <= self.budget.strict_target:
            return Prepared(messages)
        return Prepared(truncate(messages, self.budget.strict_target, self.budget.count))


class Summarize(Policy):
    name = "summarize"
    manages_history = True

    async def before_call(self, messages, *, summarize_lm=None) -> Prepared:
        if summarize_lm is None:
            raise ValueError("Summarize needs summarize_lm")
        res = await summarize(messages, self.budget.strict_target, self.budget.count, summarize_lm, ratio=0.9,
                              keep_recent=2)
        out = res.messages
        if self.budget.count(out) > self.budget.strict_target:  # summary + recent turns still too big
            has_summary = len(out) > 2 and str(out[2].get("content", "")).startswith(SUMMARY_HEADER)
            out = truncate(out, self.budget.strict_target, self.budget.count, pinned=3 if has_summary else 2)
        return Prepared(out, res.aux_prefill_tokens, res.aux_gen_tokens, 1 if res.aux_prefill_tokens else 0)


class Clm(Policy):
    """The paper's CLM agent: context mirrored to a file the model edits."""

    name = "clm"
    uses_ctx_file = True

    def make_budget(self) -> BudgetController:
        return BudgetController(self.budget_tokens, reserve_tokens=self.reserve_tokens,
                                nudge_ratios=CLM_NUDGE_RATIOS, persistent_nudge_ratio=CLM_PERSISTENT_NUDGE_RATIO,
                                persistent_nudge_obs_mult=2.0, max_num_retry_on_limit=CLM_MAX_RETRY_ON_LIMIT,
                                retry_edit_margin_tokens=CLM_RETRY_MARGIN, protect_prefix=2,
                                compaction_hint=CLM_COMPACTION_HINT.format(ctx_file=CTX_FILE))

    def system_prompt(self) -> str:
        return _system(with_addendum(CLM_SYSTEM_TEMPLATE, self.prompt_addendum), self.budget_tokens,
                       self.budget.strict_target)


POLICIES = {p.name: p for p in (Full, Truncate, Summarize, Clm)}


def describe(pol: Policy) -> dict[str, Any]:
    """Everything that defines a policy's behaviour, for logging with each result."""
    import hashlib

    b = pol.budget
    d = {
        "policy": pol.name,
        "system_prompt_sha256": hashlib.sha256(pol.system_prompt().encode()).hexdigest()[:16],
        "budget_tokens": b.budget, "strict_target": b.strict_target, "reserve_tokens": b.reserve,
        "nudge_ratios": list(b.nudge_ratios), "persistent_nudge_ratio": b.persistent_nudge_ratio,
        "max_num_retry_on_limit": b.max_num_retry_on_limit, "retry_edit_margin_tokens": b.retry_edit_margin,
    }
    if pol.prompt_addendum:
        d["prompt_addendum_sha256"] = hashlib.sha256(pol.prompt_addendum.encode()).hexdigest()[:16]
    if isinstance(pol, Summarize):
        d.update(summary_ratio=0.9, summary_keep_recent=2, summary_max_tokens=1024)
    return d


def make_policy(name: str, budget_tokens: int, reserve_tokens: int = 2048, prompt_addendum: str = "") -> Policy:
    return POLICIES[name](budget_tokens, reserve_tokens, prompt_addendum)
