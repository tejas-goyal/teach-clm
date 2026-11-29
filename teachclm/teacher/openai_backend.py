"""The same teacher (teachclm.teacher.score) behind an OpenAI-compatible endpoint, e.g. DeepSeek on SAIL.

Only the transport differs from `score.Teacher`: the instructions, the shared material, the
question and the JSON schema of every grader call are built exactly as there, and the answer is
cached by the same request key. Structured output uses `response_format: json_schema`.

    teacher = OpenAITeacher()   # TEACHER_BASE_URL / TEACHER_API_KEY / TEACHER_MODEL from the env

`reasoning_effort` defaults to "low", matching the Claude teacher's `effort: low`. Concurrent calls
for the same request share one in-flight call (the 8 replies of a group ask for the same facts).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import urllib.error
import urllib.request
from typing import Any

from teachclm.teacher.score import COMMON_SYSTEM, Teacher


class OpenAITeacher(Teacher):
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None,
                 parallel: int = 64, reasoning_effort: str | None = None, timeout: float = 300.0,
                 retries: int = 4):
        # deliberately not calling Teacher.__init__ (it builds an Anthropic client)
        self.base_url = (base_url or os.environ["TEACHER_BASE_URL"]).rstrip("/")
        self.api_key = api_key or os.environ["TEACHER_API_KEY"]
        self.model = model or os.environ.get("TEACHER_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.reasoning_effort = reasoning_effort or os.environ.get("TEACHER_REASONING_EFFORT", "low")
        self.limit = asyncio.Semaphore(parallel)
        self.timeout, self.retries = timeout, retries
        self.cache_path = None
        self.cache: dict[str, Any] = {}
        self._inflight: dict[str, asyncio.Future] = {}
        self.usage = {"calls": 0, "input": 0, "cache_read": 0, "cache_write": 0, "output": 0, "refusals": 0,
                      "errors": 0}

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(self.base_url + "/chat/completions", json.dumps(payload).encode(),
                                     {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)

    async def _ask(self, instructions: str, shared: str | None, question: str, schema: dict[str, Any],
                   salt: str = "") -> dict[str, Any] | None:
        key = hashlib.sha256(json.dumps([self.model, instructions, shared, question, salt]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if key in self._inflight:
            return await self._inflight[key]
        fut = asyncio.get_running_loop().create_future()
        self._inflight[key] = fut
        try:
            answer = await self._call(instructions, shared, question, schema)
            if answer is not None:
                self.cache[key] = answer
            fut.set_result(answer)
            return answer
        except Exception as exc:
            fut.set_exception(exc)
            fut.exception()  # mark retrieved
            raise
        finally:
            self._inflight.pop(key, None)

    async def _call(self, instructions, shared, question, schema) -> dict[str, Any] | None:
        text = (f"{shared}\n\n" if shared else "") + f"<instructions>\n{instructions}\n</instructions>\n\n{question}"
        payload = {"model": self.model, "max_tokens": 4000, "temperature": 0,
                   "reasoning_effort": self.reasoning_effort,
                   "messages": [{"role": "system", "content": COMMON_SYSTEM}, {"role": "user", "content": text}],
                   "response_format": {"type": "json_schema",
                                       "json_schema": {"name": "grade", "schema": schema, "strict": True}}}
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                async with self.limit:
                    reply = await asyncio.to_thread(self._post, payload)
                usage = reply.get("usage") or {}
                self.usage["calls"] += 1
                self.usage["input"] += usage.get("prompt_tokens") or 0
                self.usage["output"] += usage.get("completion_tokens") or 0
                choice = reply["choices"][0]
                content = (choice.get("message") or {}).get("content") or ""
                if choice.get("finish_reason") == "content_filter" or not content.strip():
                    self.usage["refusals"] += 1
                    return None
                return json.loads(content)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, ConnectionError) as exc:
                last = exc
                self.usage["errors"] += 1
                if isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code != 429:
                    break
                await asyncio.sleep(min(2 ** attempt, 20))
        raise RuntimeError(f"teacher call failed: {type(last).__name__}: {last}")
