"""Toy agent for the M8 rewritten-context test: does step-wise training work when a later
prompt is NOT an extension of the earlier prompt + response?

Three LM calls per episode:
  1. the task as given;
  2. a *rewritten* context: turn 1 is deleted and replaced by a short note, as a CLM edit would
     (flagged edit_only, so the CLM efficiency bonus is exercised);
  3. turn 2's context plus one appended user message (an ordinary append).
Score: half for answering 42 in turn 2, half for answering "done" in turn 3. Small models get
some of these right and some wrong, so GRPO groups have reward variance.
"""

from __future__ import annotations

from teachclm.metrics.flops import CallRecord, episode_flops
from teachclm.rl.qwen_chat import encode_prompt
from teachclm.rl.stepwise import EpisodeResult, StepRecord

SYSTEM = {"role": "system", "content": "You are a concise assistant. Answer in as few words as possible."}


async def toy_rollout(prompt: list[dict], extras: dict, llm) -> EpisodeResult:
    tok = llm.tokenizer
    steps: list[StepRecord] = []

    async def call(messages, edit_only=False):
        ids = encode_prompt(messages, tools=None, tokenizer=tok)
        out = await llm.generate(ids)
        if out is None:
            return None
        resp, lps, stop = out
        steps.append(StepRecord(ids, resp, lps, edit_only=edit_only))
        return tok.decode(resp, skip_special_tokens=True).strip()

    task = prompt[-1]["content"]
    if await call([SYSTEM, {"role": "user", "content": task}]) is None:
        return EpisodeResult(steps=steps, score=0.0, success=False, stop_reason="length")

    rewritten = [SYSTEM, {"role": "user", "content": "[Earlier turns were deleted from your context.] "
                                                      "Reply with only the number forty-two in digits."}]
    text2 = await call(rewritten, edit_only=True)
    if text2 is None:
        return EpisodeResult(steps=steps, score=0.0, success=False, stop_reason="length")

    text3 = await call(rewritten + [{"role": "assistant", "content": text2},
                                    {"role": "user", "content": "Now reply with only the word done."}])
    score = 0.5 * ("42" in text2) + 0.5 * (text3 is not None and "done" in text3.lower())
    flops = episode_flops([CallRecord(s.prompt_ids, len(s.response_ids)) for s in steps],
                          model_key=None, n_body=1.0)["cache_aware_flops"]  # relative cost is enough
    return EpisodeResult(steps=steps, score=score, success=score >= 1.0, flops=flops,
                         info={"turn2": text2, "turn3": text3})
