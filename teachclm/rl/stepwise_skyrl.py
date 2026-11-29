"""Arm A on SkyRL: custom step-wise generator + trainer with CLM's per-step efficiency bonus.

Runs inside the SkyRL image (infra/train_arm_a.py), launched like SkyRL's own entrypoint:

    TEACHCLM_ROLLOUT=teachclm.rl.toy:toy_rollout TEACHCLM_W_EFF=0.25 \\
        python -m teachclm.rl.stepwise_skyrl <SkyRL config overrides...>

`TEACHCLM_ROLLOUT` names the rollout function (see teachclm.rl.stepwise): the toy agent for the
rewritten-context test now, the real agent loop once it exists.

Settings this relies on (SkyRL @ 8adc1e5): generator.step_wise_trajectories=true,
generator.merge_stepwise_output=false (the default), trainer.algorithm.advantage_estimator=grpo.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import sys
import traceback
from typing import Any, Optional

import ray
import torch
from skyrl.backends.skyrl_train.inference_servers.base import InferenceEngineInput
from skyrl.backends.skyrl_train.inference_servers.utils import resolve_policy_model_name
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.generators.base import GeneratorInput, GeneratorInterface, GeneratorOutput
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import initialize_ray, validate_cfg

from teachclm.rl.stepwise import EpisodeResult, build_stepwise_output


def load_rollout(path: str):
    module, _, attr = path.partition(":")
    return getattr(importlib.import_module(module), attr)


class EngineLLM:
    """Samples from the current policy through SkyRL's inference engine, in token space."""

    def __init__(self, client, model_name: str, tokenizer, sampling_params: Optional[dict], max_input_length: int):
        self.client = client
        self.model_name = model_name
        self.tokenizer = tokenizer
        self.sampling_params = sampling_params
        self.max_input_length = max_input_length

    async def generate(self, prompt_ids: list[int]) -> Optional[tuple[list[int], list[float], str]]:
        if len(prompt_ids) > self.max_input_length:
            return None
        out = await self.client.generate(
            InferenceEngineInput(prompt_token_ids=[list(prompt_ids)], sampling_params=self.sampling_params),
            model=self.model_name,
        )
        ids = list(out["response_ids"][0])
        lps = out.get("response_logprobs")
        lps = list(lps[0]) if lps and lps[0] is not None else [0.0] * len(ids)
        return ids, lps[: len(ids)] + [0.0] * (len(ids) - len(lps)), out["stop_reasons"][0]


class ClmStepwiseGenerator(GeneratorInterface):
    def __init__(self, generator_cfg, tokenizer, inference_engine_client, policy_model_name, rollout_path, w_eff):
        self.generator_cfg = generator_cfg
        self.tokenizer = tokenizer
        self.client = inference_engine_client
        self.policy_model_name = policy_model_name
        self.rollout = load_rollout(rollout_path)
        self.w_eff = w_eff

    async def _one(self, prompt, extras, llm) -> EpisodeResult:
        try:
            return await self.rollout(prompt, extras or {}, llm)
        except Exception:  # one broken episode must not kill the training step
            traceback.print_exc()
            return EpisodeResult(steps=[], score=0.0, success=False, stop_reason="error")

    async def generate(self, input_batch: GeneratorInput) -> GeneratorOutput:
        llm = EngineLLM(self.client, self.policy_model_name, self.tokenizer,
                        input_batch.get("sampling_params"), self.generator_cfg.max_input_length)
        extras = input_batch.get("env_extras") or [{}] * len(input_batch["prompts"])
        episodes = await asyncio.gather(*[
            self._one(p, e, llm) for p, e in zip(input_batch["prompts"], extras)
        ])
        return build_stepwise_output(episodes, input_batch["trajectory_ids"], w_eff=self.w_eff)


class ClmTrainer(RayPPOTrainer):
    """GRPO broadcast advantage (SkyRL) + w_eff * a_eff on edit-only steps (CLM)."""

    def convert_to_training_input(self, generator_output: GeneratorOutput, uids):
        training_input = super().convert_to_training_input(generator_output, uids)
        training_input.metadata["step_bonus"] = list(generator_output.get("step_bonus") or [])
        return training_input

    def compute_advantages_and_returns(self, data):
        data = super().compute_advantages_and_returns(data)
        bonus = data.metadata.pop("step_bonus", None)
        if bonus:
            n = len(bonus)
            adv = data["advantages"]
            b = torch.tensor(bonus, dtype=adv.dtype, device=adv.device)
            mask = data["response_mask"][:n].to(adv.dtype).to(adv.device)
            adv[:n] += b[:, None] * mask
            self.all_metrics["clm/avg_step_bonus"] = float(b.mean())
            self.all_metrics["clm/frac_steps_with_bonus"] = float((b != 0).float().mean())
            print(f"CLM_STEP_BONUS n={n} nonzero={int((b != 0).sum())} mean={float(b.mean()):.4f}", flush=True)
        return data


class ClmPPOExp(BasePPOExp):
    def __init__(self, cfg, rollout_path: str, w_eff: float):
        super().__init__(cfg)
        self.rollout_path = rollout_path
        self.w_eff = w_eff

    def get_generator(self, cfg, tokenizer, inference_engine_client) -> GeneratorInterface:
        return ClmStepwiseGenerator(cfg.generator, tokenizer, inference_engine_client,
                                    resolve_policy_model_name(cfg), self.rollout_path, self.w_eff)

    def get_trainer(self, *args, **kwargs):
        return ClmTrainer(*args, **kwargs)


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg: SkyRLTrainConfig, rollout_path: str, w_eff: float):
    ClmPPOExp(cfg, rollout_path, w_eff).run()


def main() -> None:
    rollout_path = os.environ["TEACHCLM_ROLLOUT"]
    w_eff = float(os.environ.get("TEACHCLM_W_EFF", "0.25"))
    cfg = SkyRLTrainConfig.from_cli_overrides(sys.argv[1:])
    assert cfg.generator.step_wise_trajectories, "arm A needs generator.step_wise_trajectories=true"
    assert not cfg.generator.merge_stepwise_output, "merging would drop the per-step bonus"
    validate_cfg(cfg)
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg, rollout_path, w_eff))


if __name__ == "__main__":
    main()
