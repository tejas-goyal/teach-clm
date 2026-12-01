"""GRPO on single context edits, inside SkyRL: one group is 8 replies to one saved context.

Runs in SkyRL's own environment (no teachclm imports), started by infra/skyrl_train.py:

    python -m skyrl_clm.main generator.pool_path=/tmp/pool.jsonl generator.reward_url=http://127.0.0.1:8765 ...

Each training prompt is a group point: the full message list of one model call from a saved
episode, taken where the harness's urgent reminder to compact is showing. For every prompt the
generator renders the token ids exactly as the harness's server does (bash tool, thinking on),
samples `n_samples_per_prompt` replies from the current policy, sends them to the reward service
(the teacher's score of each reply, see infra/reward.py), and returns one training row per reply.
SkyRL then computes the GRPO advantage inside each group of replies.

A reply the grader gave no verdict on is left out of the loss, and its reward is set to the mean
of the group's other replies so that it does not move the group's baseline. If the reward service
fails for a group, the whole group is left out.
"""

import asyncio
import json
import re
import shutil
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ray

from skyrl.backends.skyrl_train.inference_servers.utils import resolve_policy_model_name
from skyrl.train.config import GeneratorConfig, SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.generators.base import GeneratorInput, GeneratorInterface, GeneratorOutput
from skyrl.train.generators.utils import build_vllm_cache_salt
from skyrl.train.utils import validate_cfg
from skyrl.train.utils.utils import initialize_ray

BASH_TOOL = {  # clm_harness.utils.tool_schemas.BASH_TOOL
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Execute a bash command in a persistent shell. The working directory "
            "and environment variables are preserved between calls."
        ),
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The bash command to execute."}},
            "required": ["command"],
        },
    },
}
_TOOL_CALL = re.compile(r"<tool_call>\s*<function=bash>\s*<parameter=command>\n(.*?)\n</parameter>\s*</function>\s*</tool_call>", re.S)
_END = ("<|im_end|>", "<|endoftext|>")


def parse_reply(text: str) -> dict[str, Any]:
    """The raw text the model generated after `<think>\\n`, as the assistant message the harness
    would have received: reasoning, content, and the bash tool call if there is one."""
    for marker in _END:
        text = text.split(marker)[0]
    reasoning, closed, rest = text.partition("</think>")
    if not closed:                                   # ran out of tokens while thinking
        return {"role": "assistant", "content": "", "reasoning_content": text.strip()}
    call = _TOOL_CALL.search(rest)
    message: dict[str, Any] = {"role": "assistant", "reasoning_content": reasoning.strip(),
                               "content": (rest[:call.start()] if call else rest).strip()}
    if call:
        message["tool_calls"] = [{"id": "call_0", "type": "function",
                                  "function": {"name": "bash", "arguments": json.dumps({"command": call.group(1)})}}]
    return message


def render(tokenizer: Any, messages: list[dict[str, Any]]) -> list[int]:
    """The prompt's token ids, as the server renders the same request (checked in
    infra/skyrl_engine_check.py): tool-call arguments as mappings, the bash tool, thinking on."""
    messages = json.loads(json.dumps([{k: v for k, v in m.items() if v is not None} for m in messages]))
    for m in messages:
        for call in m.get("tool_calls") or []:
            if isinstance(call["function"].get("arguments"), str):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
    return list(tokenizer.apply_chat_template(messages, tools=[BASH_TOOL], add_generation_prompt=True, tokenize=True,
                                              return_dict=False, enable_thinking=True))


# No `from __future__ import annotations` in this file: SkyRL builds nested configs from the
# dataclass fields' types, and postponed annotations would turn them into strings.
@dataclass
class ClmGeneratorConfig(GeneratorConfig):
    pool_path: str = ""          # jsonl, one group point per line: uid, messages, prompt_tokens, ...
    reward_url: str = ""         # the reward relay: POST {uid, replies} to <reward_url>/score
    log_dir: str = ""            # one jsonl line per group and step is written here
    adapter_dir: str = ""        # copies of the LoRA adapter, as the engine loads it
    adapter_every: int = 0       # keep the adapter after every this many steps (0: none)
    spread_floor: float = 0.05   # the grader's noise; used only for the logged counts


@dataclass
class ClmConfig(SkyRLTrainConfig):
    generator: ClmGeneratorConfig = field(default_factory=ClmGeneratorConfig)


class PoolDataset:
    """The group points' ids; the generator reads the contexts themselves from the pool file."""

    def __init__(self, pool_path: str):
        with open(pool_path, encoding="utf-8") as f:
            self.uids = [json.loads(line)["uid"] for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.uids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"prompt": self.uids[index], "env_class": None, "env_extras": {}, "uid": self.uids[index]}

    def collate_fn(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return items


class EditGroupGenerator(GeneratorInterface):
    def __init__(self, cfg: Any, inference_engine_client: Any, tokenizer: Any, policy_model_name: str, sync_path: str):
        self.cfg = cfg.generator
        self.client = inference_engine_client
        self.tokenizer = tokenizer
        self.model = policy_model_name
        self.sync_path = Path(sync_path)
        with open(self.cfg.pool_path, encoding="utf-8") as f:
            self.pool = {row["uid"]: row for row in map(json.loads, (line for line in f if line.strip()))}
        self.threads = ThreadPoolExecutor(64)
        self.log = Path(self.cfg.log_dir) / "groups.jsonl" if self.cfg.log_dir else None
        if self.log:
            self.log.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- one group

    def _ask_reward(self, uid: str, replies: list[dict[str, Any]]) -> dict[str, Any]:
        body = json.dumps({"uid": uid, "replies": replies}).encode()
        request = urllib.request.Request(self.cfg.reward_url.rstrip("/") + "/score", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=3600) as response:
            return json.load(response)

    async def _group(self, uid: str, n: int, sampling: dict[str, Any], step: int) -> list[dict[str, Any]]:
        context = self.pool[uid]
        prompt_ids = render(self.tokenizer, context["messages"])
        started = time.time()
        engine_input = {"prompt_token_ids": [prompt_ids] * n, "sampling_params": sampling, "session_ids": [uid] * n}
        if getattr(self.cfg, "use_cache_salt", False):
            engine_input["cache_salt"] = build_vllm_cache_salt(self.client.weight_version, self.model)
        output = await self.client.generate(engine_input, model=self.model)
        sampled = time.time() - started
        replies = [{**parse_reply(self.tokenizer.decode(ids, skip_special_tokens=False)), "reply_tokens": len(ids)}
                   for ids in output["response_ids"]]
        error, scored = None, None
        try:
            scored = await asyncio.get_running_loop().run_in_executor(self.threads, self._ask_reward, uid, replies)
            if scored.get("error"):
                error, scored = scored["error"], None
        except Exception as exc:  # noqa: BLE001 - the group is left out, the step goes on
            error = f"{type(exc).__name__}: {exc}"[:300]
        totals = [r["total"] for r in scored["replies"]] if scored else [None] * n
        usable = [t for t in totals if t is not None]
        fill = statistics.mean(usable) if usable else 0.0
        rows = []
        for i in range(n):
            response_ids = list(output["response_ids"][i])
            logprobs = list((output.get("response_logprobs") or [None] * n)[i] or [])
            keep = totals[i] is not None and bool(response_ids) and len(logprobs) == len(response_ids)
            if not response_ids:                       # the trainer needs at least one response token
                response_ids, logprobs = [self.tokenizer.eos_token_id], [0.0]
            if len(logprobs) != len(response_ids):
                logprobs = [0.0] * len(response_ids)
            rows.append({"prompt_ids": prompt_ids, "response_ids": response_ids, "logprobs": logprobs,
                         "reward": float(totals[i]) if totals[i] is not None else float(fill),
                         "mask": [1 if keep else 0] * len(response_ids), "stop": output["stop_reasons"][i], "kept": keep})
        if self.log:
            record = {"step": step, "uid": uid, "prompt_tokens": len(prompt_ids), "sampling_seconds": round(sampled, 1),
                      "total_seconds": round(time.time() - started, 1), "error": error,
                      "last_token_is_end_of_turn": [bool(r["response_ids"]) and r["response_ids"][-1] == self.tokenizer.eos_token_id for r in rows],
                      "response_tokens": [len(r["response_ids"]) for r in rows], "stop": [r["stop"] for r in rows],
                      "replies": scored["replies"] if scored else None, "n_facts": scored.get("n_facts") if scored else None,
                      "usage": scored.get("usage") if scored else None}
            with self.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return rows

    # ------------------------------------------------------------- one step

    def _keep_adapter(self, step: int) -> None:
        """At the start of step `step` the sync folder holds the adapter after step `step - 1`."""
        done = step - 1
        every = self.cfg.adapter_every
        if not self.cfg.adapter_dir or every <= 0 or done < 0 or done % every or not self.sync_path.exists():
            return
        target = Path(self.cfg.adapter_dir) / f"step_{done:04d}"
        if not target.exists():
            shutil.copytree(self.sync_path, target)

    async def generate(self, input_batch: GeneratorInput) -> GeneratorOutput:
        uids = input_batch["prompts"]
        step = input_batch["batch_metadata"].global_step
        sampling = dict(input_batch.get("sampling_params") or {})
        self._keep_adapter(step)
        groups: list[tuple[str, int]] = []           # (uid, replies), in order; equal uids are consecutive
        for uid in uids:
            if groups and groups[-1][0] == uid:
                groups[-1] = (uid, groups[-1][1] + 1)
            else:
                groups.append((uid, 1))
        results = await asyncio.gather(*(self._group(uid, n, sampling, step) for uid, n in groups))
        rows = [row for group in results for row in group]

        spreads = [max(r["reward"] for r in g) - min(r["reward"] for r in g) for g in results if any(r["kept"] for r in g)]
        rewards = [r["reward"] for r in rows if r["kept"]]
        metrics = {
            "clm/groups": len(results),
            "clm/groups_left_out": sum(not any(r["kept"] for r in g) for g in results),
            "clm/groups_with_spread_above_floor": sum(s > self.cfg.spread_floor for s in spreads),
            "clm/mean_spread": statistics.mean(spreads) if spreads else 0.0,
            "clm/mean_reward": statistics.mean(rewards) if rewards else 0.0,
            "clm/share_reward_zero": sum(r == 0 for r in rewards) / max(len(rewards), 1),
            "clm/replies_left_out": sum(not r["kept"] for r in rows),
            "clm/mean_response_tokens": statistics.mean(len(r["response_ids"]) for r in rows),
            "clm/mean_prompt_tokens": statistics.mean(len(r["prompt_ids"]) for r in rows),
            "clm/share_stopped_on_length": sum(r["stop"] == "length" for r in rows) / len(rows),
        }
        return {
            "prompt_token_ids": [r["prompt_ids"] for r in rows],
            "response_ids": [r["response_ids"] for r in rows],
            "rewards": [r["reward"] for r in rows],
            "loss_masks": [r["mask"] for r in rows],
            "stop_reasons": [r["stop"] for r in rows],
            "rollout_metrics": metrics,
            "rollout_logprobs": [r["logprobs"] for r in rows],
            "trajectory_ids": input_batch.get("trajectory_ids"),
        }


class ClmExp(BasePPOExp):
    def get_generator(self, cfg: Any, tokenizer: Any, inference_engine_client: Any) -> GeneratorInterface:
        return EditGroupGenerator(cfg, inference_engine_client, tokenizer, resolve_policy_model_name(cfg),
                                  cfg.trainer.policy.model.lora.lora_sync_path)

    def get_train_dataset(self) -> PoolDataset:
        dataset = PoolDataset(self.cfg.generator.pool_path)
        assert len(dataset) >= self.cfg.trainer.train_batch_size, (len(dataset), self.cfg.trainer.train_batch_size)
        return dataset

    def get_eval_dataset(self) -> None:
        return None


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg: Any) -> None:
    ClmExp(cfg).run()


def main() -> None:
    cfg = ClmConfig.from_cli_overrides(sys.argv[1:])
    validate_cfg(cfg)
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()
