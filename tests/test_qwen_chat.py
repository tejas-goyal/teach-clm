import json
import os

import pytest

from teachclm.rl.qwen_chat import BASH_TOOL, encode_prompt, load_tokenizer, parse_completion, render

LIVE = os.environ.get("TEACHCLM_LIVE") == "1"


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def convo(command="ls -la\necho done"):
    return [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "TASK"},
        {"role": "assistant", "content": "let me look",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "bash", "arguments": json.dumps({"command": command})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "OUT"},
    ]


def test_rendered_assistant_turn_parses_back(tok):
    text = render(convo(), tokenizer=tok)
    # the assistant turn as the template wrote it, i.e. what a model would have generated
    turn = text.split("<|im_start|>assistant\n", 1)[1].split("<|im_end|>", 1)[0] + "<|im_end|>"
    msg, err = parse_completion(turn)
    assert not err
    assert msg["content"] == "let me look"
    (call,) = msg["tool_calls"]
    assert call["function"]["name"] == "bash"
    assert json.loads(call["function"]["arguments"]) == {"command": "ls -la\necho done"}


def test_encode_matches_render(tok):
    ids = encode_prompt(convo(), tokenizer=tok)
    assert tok.decode(ids) == render(convo(), tokenizer=tok)
    assert render(convo(), tokenizer=tok).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_parse_variants():
    msg, err = parse_completion("just an answer<|im_end|>")
    assert msg == {"role": "assistant", "content": "just an answer"} and not err

    thinking = "plan it</think>\n\ndoing it\n<tool_call>\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>"
    msg, err = parse_completion(thinking, thinking=True)
    assert msg["reasoning_content"] == "plan it" and msg["content"] == "doing it" and not err
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"command": "pwd"}

    msg, err = parse_completion("<tool_call>\n<parameter=command>\nls\n</parameter>\n</tool_call>")
    assert err and "tool_calls" not in msg

    # truncated generation (hit max_tokens): still recover the command
    msg, err = parse_completion("<tool_call>\n<function=bash>\n<parameter=command>\ncat file")
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"command": "cat file"}


@pytest.mark.skipif(not LIVE, reason="set TEACHCLM_LIVE=1 to test against the deployed vLLM server")
def test_matches_live_server(tok):
    """Our rendering = the server's (same prompt token count) and our parser = vLLM's qwen3_coder."""
    import urllib.request

    import modal
    from dotenv import load_dotenv

    load_dotenv()
    url = modal.Function.from_name("teachclm-vllm", "serve").get_web_url()
    headers = {"Authorization": f"Bearer {os.environ['TEACHCLM_API_KEY']}", "Content-Type": "application/json"}

    def post(path, body):
        req = urllib.request.Request(url + path, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=1800) as r:
            return json.load(r)

    messages = [{"role": "system", "content": "You are a helpful agent."},
                {"role": "user", "content": "Use the bash tool to list the files in /tmp, including hidden ones."}]
    sampling = {"temperature": 0, "max_tokens": 512, "seed": 0}
    chat = post("/v1/chat/completions", {"model": "qwen35-9b", "messages": messages, "tools": [BASH_TOOL],
                                         "chat_template_kwargs": {"enable_thinking": False}, **sampling})
    prompt = render(messages, tokenizer=tok)
    comp = post("/v1/completions", {"model": "qwen35-9b", "prompt": prompt, **sampling})

    assert chat["usage"]["prompt_tokens"] == len(encode_prompt(messages, tokenizer=tok))
    server_calls = chat["choices"][0]["message"].get("tool_calls") or []
    ours, err = parse_completion(comp["choices"][0]["text"])
    assert not err and server_calls, (comp["choices"][0]["text"], chat["choices"][0]["message"])
    assert [c["function"]["name"] for c in ours["tool_calls"]] == [c["function"]["name"] for c in server_calls]
    assert [json.loads(c["function"]["arguments"]) for c in ours["tool_calls"]] == \
           [json.loads(c["function"]["arguments"]) for c in server_calls]
