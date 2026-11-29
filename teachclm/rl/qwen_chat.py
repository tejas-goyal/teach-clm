"""Qwen3.5 chat rendering and tool-call parsing, done locally in token space.

RL needs the exact prompt token ids and the generated ids, so instead of letting the vLLM
server apply the chat template and parse tool calls (chat completions), we:
  1. render the message list + tools with the model's own chat template (`render`/`encode_prompt`),
  2. generate from those ids,
  3. parse the generated text back into an OpenAI-style assistant message (`parse_completion`),
     the same way vLLM's `qwen3_coder` tool parser and `qwen3` reasoning parser do.
`tests/test_qwen_chat.py` checks this against the live server (same prompt tokens, same tool calls).

The bash tool is CLM's own schema (`clm_harness.utils.tool_schemas.BASH_TOOL`), so prompts match
the paper's agent.
"""

from __future__ import annotations

import copy
import json
import re
import uuid
from functools import lru_cache
from typing import Any

from clm_harness.utils.tool_schemas import BASH_TOOL

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"  # same as infra/serve_vllm.py
END = "<|im_end|>"

Message = dict[str, Any]


@lru_cache(maxsize=4)
def load_tokenizer(model: str = MODEL, revision: str | None = REVISION):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, revision=revision)


def to_template_messages(messages: list[Message]) -> list[Message]:
    """OpenAI messages carry tool-call arguments as JSON strings; the Qwen template needs dicts."""
    out = copy.deepcopy(messages)
    for m in out:
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    fn["arguments"] = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    fn["arguments"] = {"command": args}
    return out


def render(
    messages: list[Message],
    tools: list[dict] | None = (BASH_TOOL,),
    *,
    tokenizer=None,
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
) -> str:
    """The prompt text exactly as the model sees it."""
    tok = tokenizer or load_tokenizer()
    kwargs: dict[str, Any] = dict(tokenize=False, enable_thinking=enable_thinking)
    if continue_final_message:
        kwargs.update(add_generation_prompt=False, continue_final_message=True)
    else:
        kwargs.update(add_generation_prompt=add_generation_prompt)
    return tok.apply_chat_template(
        to_template_messages(messages), tools=list(tools) if tools else None, **kwargs
    )


def encode_prompt(messages: list[Message], tools: list[dict] | None = (BASH_TOOL,), *, tokenizer=None,
                  enable_thinking: bool = False, continue_final_message: bool = False) -> list[int]:
    """Prompt token ids for a message list (what the RL engine generates from)."""
    tok = tokenizer or load_tokenizer()
    text = render(messages, tools, tokenizer=tok, enable_thinking=enable_thinking,
                  continue_final_message=continue_final_message)
    return tok(text, add_special_tokens=False)["input_ids"]


_TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.DOTALL)
_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.DOTALL)


def _param_value(raw: str, schema: dict | None) -> Any:
    # The template writes each value between newlines; strip exactly those.
    value = raw[1:] if raw.startswith("\n") else raw
    value = value[:-1] if value.endswith("\n") else value
    kind = (schema or {}).get("type", "string")
    if kind == "string":
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _schemas(tools: list[dict] | None) -> dict[str, dict]:
    out = {}
    for t in tools or []:
        fn = t.get("function", {})
        out[fn.get("name")] = fn.get("parameters", {}).get("properties", {})
    return out


def parse_completion(
    text: str,
    tools: list[dict] | None = (BASH_TOOL,),
    *,
    thinking: bool = False,
) -> tuple[Message, bool]:
    """Generated text -> (OpenAI-style assistant message, format_error).

    `thinking=True` when the prompt was rendered with enable_thinking (the generation
    prompt then ends with "<think>\\n", so the text starts with reasoning and "</think>").
    `format_error` is True when a <tool_call> block is present but cannot be parsed.
    """
    text = text.split(END, 1)[0]
    reasoning = None
    if thinking and "</think>" in text:
        reasoning, text = text.split("</think>", 1)
        reasoning = reasoning.removeprefix("<think>").strip()
    elif "</think>" in text and text.lstrip().startswith("<think>"):
        text = text.split("</think>", 1)[1]

    schemas = _schemas(tools)
    calls, format_error = [], False
    first = text.find("<tool_call>")
    content = (text if first < 0 else text[:first]).strip()
    for block in _TOOL_CALL.findall(text if first >= 0 else ""):
        fn = _FUNCTION.search(block)
        if not fn:
            format_error = True
            continue
        name, body = fn.group(1), fn.group(2)
        props = schemas.get(name, {})
        args = {k: _param_value(v, props.get(k)) for k, v in _PARAM.findall(body)}
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    message: Message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = calls
    return message, format_error
