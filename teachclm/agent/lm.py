"""Token-level LM clients: one interface for evals (vLLM server) and RL (SkyRL's engine).

The agent loop renders prompts itself (teachclm.rl.qwen_chat.encode_prompt), so every call has
exact prompt token ids, and parses the generated text itself (qwen_chat.parse_completion).
That keeps evals and RL on the same code path and makes FLOPs exact.

    gen = await client.generate(prompt_ids, max_tokens=1024)
    gen.text, gen.token_ids, gen.logprobs, gen.n_tokens, gen.stop_reason

Clients:
- VllmCompletions: the Modal vLLM server's /v1/completions with a token-id prompt (evals)
- teachclm.rl.stepwise_skyrl.EngineLLM: SkyRL's inference engine (RL rollouts); `as_lm_client`
  below adapts it to this interface.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional, Protocol


@dataclass
class Generation:
    text: str
    n_tokens: int
    stop_reason: str                       # "stop", "length", ...
    token_ids: Optional[list[int]] = None  # exact ids (RL engine); None from the HTTP server
    logprobs: Optional[list[float]] = None


class LMClient(Protocol):
    tokenizer: Any

    async def generate(self, prompt_ids: list[int], *, max_tokens: int,
                       stop: Optional[list[str]] = None) -> Optional[Generation]:
        """None means the prompt is too long for the model; the episode should end."""


class VllmCompletions:
    """Our Modal vLLM server (infra/serve_vllm.py), called with token-id prompts."""

    def __init__(self, base_url: str, api_key: str | None = None, model: str = "qwen35-9b", *,
                 tokenizer=None, temperature: float = 0.7, top_p: float = 0.95,
                 max_model_len: int = 65536, retries: int = 6, timeout: int = 1800, concurrency: int = 64):
        from teachclm.rl.qwen_chat import load_tokenizer

        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ["TEACHCLM_API_KEY"]
        self.model = model
        self.tokenizer = tokenizer or load_tokenizer()
        self.temperature, self.top_p = temperature, top_p
        self.max_model_len = max_model_len
        self.retries, self.timeout = retries, timeout
        self.concurrency = concurrency
        self._sem: Optional[asyncio.Semaphore] = None
        self._sem_loop = None

    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:  # one per event loop
            self._sem, self._sem_loop = asyncio.Semaphore(self.concurrency), loop
        return self._sem

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.base_url + "/v1/completions", json.dumps(body).encode(),
                                     {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)

    async def generate(self, prompt_ids: list[int], *, max_tokens: int,
                       stop: Optional[list[str]] = None) -> Optional[Generation]:
        max_tokens = min(max_tokens, self.max_model_len - len(prompt_ids))
        if max_tokens <= 0:
            return None  # the prompt alone fills the model's window
        body = {"model": self.model, "prompt": list(prompt_ids), "max_tokens": max_tokens,
                "temperature": self.temperature, "top_p": self.top_p, "skip_special_tokens": False}
        if stop:
            body["stop"] = stop
        async with self._semaphore():
            for attempt in range(self.retries):
                try:
                    out = await asyncio.to_thread(self._post, body)
                    break
                except urllib.error.HTTPError as e:
                    detail = e.read().decode("utf-8", errors="replace") if e.fp else ""
                    if e.code == 400 and "context" in detail.lower() and "length" in detail.lower():
                        return None  # prompt too long for the model
                    if 400 <= e.code < 500 and e.code not in (408, 429):
                        raise RuntimeError(f"vLLM HTTP {e.code}: {detail[:300]}") from e
                    if attempt == self.retries - 1:
                        raise
                except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException,
                        json.JSONDecodeError):
                    if attempt == self.retries - 1:
                        raise
                await asyncio.sleep(min(60, 2 ** attempt))
        choice = out["choices"][0]
        n = (out.get("usage") or {}).get("completion_tokens")
        if n is None:
            n = len(self.tokenizer(choice["text"], add_special_tokens=False)["input_ids"])
        return Generation(text=choice["text"], n_tokens=int(n),
                          stop_reason=choice.get("finish_reason") or "stop")


def as_lm_client(engine_llm) -> "LMClient":
    """Adapt teachclm.rl.stepwise_skyrl.EngineLLM (ids -> ids, logprobs, stop) to LMClient."""

    class _Adapter:
        tokenizer = engine_llm.tokenizer

        async def generate(self, prompt_ids, *, max_tokens, stop=None):
            out = await engine_llm.generate(prompt_ids)
            if out is None:
                return None
            ids, lps, stop_reason = out
            text = engine_llm.tokenizer.decode(ids, skip_special_tokens=False)
            return Generation(text=text, n_tokens=len(ids), stop_reason=stop_reason,
                              token_ids=list(ids), logprobs=list(lps))

    return _Adapter()
