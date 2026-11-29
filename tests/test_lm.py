import asyncio
import json
import os

import pytest

from teachclm.agent.lm import Generation, as_lm_client

LIVE = os.environ.get("TEACHCLM_LIVE") == "1"


def test_engine_adapter():
    from teachclm.rl.qwen_chat import load_tokenizer

    tok = load_tokenizer()

    class FakeEngine:
        tokenizer = tok

        async def generate(self, ids):
            resp = tok("hello<|im_end|>", add_special_tokens=False)["input_ids"]
            return resp, [-0.1] * len(resp), "stop"

    gen = asyncio.run(as_lm_client(FakeEngine()).generate([1, 2, 3], max_tokens=8))
    assert isinstance(gen, Generation) and gen.text.startswith("hello") and gen.n_tokens == len(gen.token_ids)


@pytest.mark.skipif(not LIVE, reason="set TEACHCLM_LIVE=1 to call the deployed vLLM server")
def test_live_vllm_completions_tool_call():
    import modal
    from dotenv import load_dotenv

    from teachclm.agent.lm import VllmCompletions
    from teachclm.rl.qwen_chat import encode_prompt, parse_completion

    load_dotenv()
    url = modal.Function.from_name("teachclm-vllm", "serve").get_web_url()
    client = VllmCompletions(url, temperature=0.0)
    msgs = [{"role": "system", "content": "You are a helpful agent."},
            {"role": "user", "content": "Use the bash tool to print the current date."}]
    gen = asyncio.run(client.generate(encode_prompt(msgs), max_tokens=256))
    msg, err = parse_completion(gen.text)
    assert not err and msg.get("tool_calls"), gen.text
    assert "date" in json.loads(msg["tool_calls"][0]["function"]["arguments"])["command"]
    assert gen.n_tokens > 0
    assert asyncio.run(client.generate([1] * 70000, max_tokens=10)) is None  # too long -> None
