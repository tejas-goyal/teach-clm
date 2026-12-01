"""Does Qwen3.5-9B behave the same in SkyRL's rollout engine as behind our model server?

RL rollouts will come from SkyRL's own vLLM engine (vLLM 0.30.0, started by
`skyrl.train.entrypoints.serve`), while our evals use the deployed `teachclm-vllm` server
(vLLM 0.33.0). This sends the same recorded requests to both and compares them:

    uv run modal run infra/skyrl_engine_check.py --runs runs/m3/sweep --out /tmp/engine_check.json

For each request (the messages of one LM call from a saved run, plus the harness's bash tool):
- at temperature 0, a chat completion from both servers: the prompt's token ids as each server
  rendered them, whether there is a parsed bash tool call, whether the reasoning is separated;
- the same prompt rendered by the Hugging Face tokenizer inside SkyRL's environment, which is how
  SkyRL's generator builds prompts, and a raw completion from SkyRL's server on those ids (the
  generator's token-in path).

The ids come from the completion itself (`return_token_ids`), not from the servers' /tokenize
route: /tokenize leaves out the reasoning of earlier turns that the completion path keeps.

The engine is inference-only here: one GPU to itself, context window capped at 65536 as on our
server. `--hold-minutes N` keeps it up behind a public tunnel afterwards, for running episodes
against it.
"""

import json
import os

import modal

SKYRL_REPO = "https://github.com/NovaSky-AI/SkyRL.git"
SKYRL_COMMIT = "8adc1e53465e2766ac8e8f5ec652e633d17e2279"  # tag skyrl-v0.4.0
BASE_IMAGE = (
    "novaskyai/skyrl-train-ray-2.57.0-py3.12-cu13.0"
    "@sha256:609b7df001fa41a657d1d6a3607cb78af9290208d2f3397e4c7ce7182ec1d622"
)
REPO_DIR = "/root/SkyRL"
PY = f"{REPO_DIR}/.venv/bin/python"

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"   # as infra/serve_vllm.py
SERVED_NAME = "qwen35-9b"
MAX_MODEL_LEN = 65536
MINUTES = 60

# The same layers as infra/skyrl_smoke.py, so the built image is shared.
image = (
    modal.Image.from_registry(BASE_IMAGE)
    .run_commands(
        f"git clone {SKYRL_REPO} {REPO_DIR} && cd {REPO_DIR} && git checkout {SKYRL_COMMIT}",
        f"cd {REPO_DIR} && uv sync --frozen --extra fsdp --python 3.12",
    )
    .env({"HF_HOME": "/root/.cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

app = modal.App("teachclm-skyrl-engine-check")
hf_cache = modal.Volume.from_name("teachclm-skyrl-hf-cache", create_if_missing=True)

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

ENGINE_OVERRIDES = [
    f"trainer.policy.model.path={MODEL}",
    "trainer.placement.colocate_all=false",
    "generator.inference_engine.backend=vllm",
    "generator.inference_engine.run_engines_locally=true",
    "generator.inference_engine.num_engines=1",
    "generator.inference_engine.tensor_parallel_size=1",
    "generator.inference_engine.language_model_only=true",
    "generator.inference_engine.gpu_memory_utilization=0.85",
    f"generator.inference_engine.served_model_name={SERVED_NAME}",
    f"generator.inference_engine.engine_init_kwargs.revision={REVISION}",
    f"generator.inference_engine.engine_init_kwargs.max_model_len={MAX_MODEL_LEN}",
    # The parsers our server runs with; SkyRL's generator does not use them (it gets raw text).
    "generator.inference_engine.engine_init_kwargs.enable_auto_tool_choice=true",
    "generator.inference_engine.engine_init_kwargs.tool_call_parser=qwen3_coder",
    "generator.inference_engine.engine_init_kwargs.reasoning_parser=qwen3",
    "trainer.logger=console",
    "trainer.log_path=/tmp/skyrl-logs",
]

# Renders the requests with the Hugging Face tokenizer in SkyRL's environment, as its generator does.
HF_RENDER = r"""
import json, sys
from transformers import AutoTokenizer
import transformers
model, revision, src, dst = sys.argv[1:5]
tok = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=True)
out = {"transformers": transformers.__version__, "ids": [], "errors": []}
for req in json.load(open(src)):
    messages = json.loads(json.dumps(req["messages"]))
    for m in messages:                      # templates take tool-call arguments as a mapping
        for call in m.get("tool_calls") or []:
            if isinstance(call["function"].get("arguments"), str):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
    try:
        ids = tok.apply_chat_template(messages, tools=req["tools"], add_generation_prompt=True,
                                      tokenize=True, return_dict=False, enable_thinking=True)
        out["ids"].append(list(ids)); out["errors"].append(None)
    except Exception as exc:
        out["ids"].append(None); out["errors"].append(f"{type(exc).__name__}: {exc}"[:300])
json.dump(out, open(dst, "w"))
"""


def _post(url: str, body: dict, key: str | None = None, timeout: int = 900) -> dict:
    import urllib.error
    import urllib.request

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        return {"error": f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:400]}"}
    except Exception as exc:  # noqa: BLE001 - report, do not stop the comparison
        return {"error": f"{type(exc).__name__}: {exc}"[:400]}


def _first_difference(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _shape(reply: dict) -> dict:
    """What a chat completion looks like structurally."""
    if "error" in reply:
        return {"error": reply["error"]}
    message = reply["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    command = None
    if calls:
        try:
            command = json.loads(calls[0]["function"]["arguments"]).get("command")
        except Exception:  # noqa: BLE001
            command = None
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return {
        "prompt_tokens": reply["usage"]["prompt_tokens"],
        "completion_tokens": reply["usage"]["completion_tokens"],
        "finish_reason": reply["choices"][0]["finish_reason"],
        "n_tool_calls": len(calls),
        "tool_name": calls[0]["function"]["name"] if calls else None,
        "has_command": isinstance(command, str),
        "reasoning_field": "reasoning_content" if message.get("reasoning_content") else
                           "reasoning" if message.get("reasoning") else None,
        "reasoning_chars": len(reasoning),
        "content_chars": len(message.get("content") or ""),
        "think_tag_in_content": "</think>" in (message.get("content") or ""),
        "command": command,
        "reasoning": reasoning,
    }


@app.function(
    image=image,
    gpu="L40S",
    timeout=120 * MINUTES,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("teachclm-api-key")],
    max_containers=1,
)
def check(requests: list[dict], deployed_url: str, hold_minutes: int = 0):
    """Yields the comparison, then (with `hold_minutes`) the tunnel address, and keeps the engine up."""
    import re
    import subprocess
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    key = os.environ["TEACHCLM_API_KEY"]
    os.chdir(REPO_DIR)
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True, check=True)

    # ---- the Hugging Face rendering, in SkyRL's environment (no GPU needed)
    with open("/tmp/requests.json", "w") as f:
        json.dump(requests, f)
    with open("/tmp/hf_render.py", "w") as f:
        f.write(HF_RENDER)
    subprocess.run([PY, "/tmp/hf_render.py", MODEL, REVISION, "/tmp/requests.json", "/tmp/hf.json"], check=True)
    with open("/tmp/hf.json") as f:
        hf = json.load(f)

    # ---- SkyRL's engine
    cmd = [PY, "-m", "skyrl.train.entrypoints.serve", *ENGINE_OVERRIDES]
    print("RUN:", " ".join(cmd), flush=True)
    env = {**os.environ, "SKYRL_DUMP_INFRA_LOG_TO_STDOUT": "1"}
    env.pop("TEACHCLM_API_KEY")
    engine = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    found: dict[str, str] = {}

    def pump() -> None:
        for line in engine.stdout:
            print(line, end="", flush=True)
            for name in ("proxy_url", "server_urls"):   # e.g. server_urls=['http://172.20.0.98:8000']
                match = re.search(name + r"\W+(https?://[^'\"\]\s,]+)", line)
                if match and name not in found:
                    found[name] = match.group(1).rstrip("/")

    threading.Thread(target=pump, daemon=True).start()
    t0 = time.time()
    while "server_urls" not in found:
        if engine.poll() is not None:
            raise RuntimeError(f"the engine exited with code {engine.returncode} before serving")
        if time.time() - t0 > 40 * MINUTES:
            engine.terminate()
            raise RuntimeError("the engine did not come up in 40 minutes")
        time.sleep(5)
    local = found["server_urls"]
    print(f"ENGINE UP after {time.time() - t0:.0f}s: server {local}, proxy {found.get('proxy_url')}", flush=True)

    # The deployed server scales to zero; Modal answers 303/5xx while its container starts.
    probe = {"model": SERVED_NAME, "messages": [{"role": "user", "content": "hi"}]}
    while "error" in (answer := _post(f"{deployed_url}/tokenize", probe, key, timeout=200)):
        if time.time() - t0 > 60 * MINUTES:
            engine.terminate()
            raise RuntimeError(f"the deployed server did not answer: {answer['error']}")
        print("waiting for the deployed server:", answer["error"][:80], flush=True)
        time.sleep(10)

    try:
        def one(i: int) -> dict:
            req = requests[i]
            row: dict = {"source": req["source"], "n_messages": len(req["messages"])}
            # The request the harness sends, at temperature 0, asking for the prompt's token ids too.
            chat = {"model": SERVED_NAME, "messages": req["messages"], "tools": req["tools"],
                    "temperature": 0, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": True},
                    "return_token_ids": True}
            ours = _post(f"{deployed_url}/v1/chat/completions", chat, key)
            theirs = _post(f"{local}/v1/chat/completions", {**chat, "logprobs": True})
            row["chat_deployed"], row["chat_skyrl"] = _shape(ours), _shape(theirs)
            if "error" not in theirs:      # training needs every sampled token, reasoning included, with its log-probability
                choice = theirs["choices"][0]
                sampled = choice.get("token_ids") or []
                text = _post(f"{local}/detokenize", {"model": SERVED_NAME, "tokens": sampled}).get("prompt") or ""
                row["chat_reply_ids"] = {
                    "n_ids": len(sampled), "completion_tokens": theirs["usage"]["completion_tokens"],
                    "n_logprobs": len((choice.get("logprobs") or {}).get("content") or []),
                    "ids_hold_reasoning": bool(row["chat_skyrl"]["reasoning"]) and row["chat_skyrl"]["reasoning"].strip()[:40] in text,
                    "ids_close_think": "</think>" in text, "ids_hold_tool_call": "<tool_call>" in text}
            a, b, ids = ours.get("prompt_token_ids"), theirs.get("prompt_token_ids"), hf["ids"][i]
            row["hf_error"] = hf["errors"][i]
            row["n_deployed"], row["n_skyrl_server"], row["n_hf"] = (len(x) if x else None for x in (a, b, ids))
            row["ids_equal"] = a == b if a and b else None
            row["hf_equals_deployed"] = ids == a if a and ids else None
            for name, other in (("first_diff", b), ("hf_first_diff", ids)):
                at = _first_difference(a, other) if a and other else None
                row[name] = at
                if at is not None:   # decode a window around the difference, so it can be read
                    lo = max(0, at - 12)
                    row[name + "_text"] = [
                        _post(f"{local}/detokenize", {"model": SERVED_NAME, "tokens": x[lo:at + 12]}).get("prompt")
                        for x in (a, other)]
            if ids:   # the generator's path: token ids in, raw text out
                raw = _post(f"{local}/v1/completions", {
                    "model": SERVED_NAME, "prompt": ids, "temperature": 0, "max_tokens": 4096,
                    "skip_special_tokens": False, "return_token_ids": True, "logprobs": 1})
                if "error" in raw:
                    row["raw"] = {"error": raw["error"]}
                else:
                    text = raw["choices"][0]["text"]
                    call = re.search(r"<tool_call>\s*<function=bash>\s*<parameter=command>\n(.*?)\n</parameter>"
                                     r"\s*</function>\s*</tool_call>", text, re.S)
                    row["raw"] = {
                        "prompt_tokens": raw["usage"]["prompt_tokens"],
                        "completion_tokens": raw["usage"]["completion_tokens"],
                        "finish_reason": raw["choices"][0]["finish_reason"],
                        "closes_think": "</think>" in text,
                        "has_tool_call": call is not None,
                        "command_equals_chat": bool(call) and call.group(1) == row["chat_skyrl"].get("command"),
                        "n_ids": len(raw["choices"][0].get("token_ids") or []),
                        "n_logprobs": len((raw["choices"][0].get("logprobs") or {}).get("token_logprobs") or []),
                        "text": text,
                    }
            return row

        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(one, range(len(requests))))

        versions = subprocess.run(
            [PY, "-c", "import vllm, transformers; print(vllm.__version__, transformers.__version__)"],
            capture_output=True, text=True).stdout.split()
        result = {"rows": rows, "skyrl_vllm": versions[0] if versions else None,
                  "skyrl_transformers": hf["transformers"], "engine_startup_s": round(time.time() - t0)}

        yield result
        if hold_minutes > 0:
            port = int(local.rsplit(":", 1)[1])
            with modal.forward(port) as tunnel:
                yield {"tunnel": f"{tunnel.url}/v1"}
                end = time.time() + hold_minutes * MINUTES
                while time.time() < end and engine.poll() is None:
                    time.sleep(10)
    finally:
        engine.terminate()
        try:
            engine.wait(timeout=60)
        except subprocess.TimeoutExpired:
            engine.kill()


def _on_the_wire(message: dict) -> dict:
    """A recorded message as the harness's client sends it: fields that are None are left out."""
    return {k: v for k, v in message.items() if v is not None}


def bcp_requests(run: str, episodes: int = 6, per_episode: int = 2) -> list[dict]:
    """Late LM calls (long contexts, earlier reasoning in them) from a saved BrowseComp-Plus run."""
    from pathlib import Path

    requests = []
    for folder in sorted(Path(run).glob("*/agent/context_snapshots"))[:episodes]:
        snapshots = [json.loads(p.read_text()) for p in sorted(folder.glob("turn-*.json"))]
        snapshots = [s if isinstance(s, list) else s.get("messages", []) for s in snapshots][:-1]
        for i in sorted({len(snapshots) // 2, len(snapshots) - 1})[:per_episode]:
            requests.append({"source": f"bcp {folder.parent.parent.name} call {i}",
                             "messages": [_on_the_wire(m) for m in snapshots[i]], "tools": [BASH_TOOL]})
    return requests


def recorded_requests(runs: str, per_run: int = 5) -> list[dict]:
    """A spread of LM calls (first, early, middle, late) from one run of each task family."""
    from pathlib import Path

    requests = []
    for family in ("kv-store-R1000", "needle-retention-K4-C24", "sudoku-sketchpad-t30", "log-triage-L1600"):
        folder = Path(runs) / f"{family}-seed42" / "agent" / "context_snapshots"
        snapshots = [json.loads(p.read_text()) for p in sorted(folder.glob("turn-*.json"))]
        snapshots = [s for s in snapshots if not s.get("final")]
        picks = sorted({round(i * (len(snapshots) - 1) / (per_run - 1)) for i in range(per_run)})
        for i in picks:
            messages = snapshots[i]["messages"]
            requests.append({
                "source": f"{family}-seed42 call {snapshots[i]['step']}",
                "messages": [_on_the_wire(m) for m in messages],
                "tools": [BASH_TOOL],
            })
    return requests


@app.local_entrypoint()
def main(runs: str = "runs/m3/sweep", out: str = "engine_check.json", hold_minutes: int = 0, bcp: str = ""):
    requests = bcp_requests(bcp) if bcp else recorded_requests(runs)
    deployed = modal.Function.from_name("teachclm-vllm", "serve").get_web_url()
    print(f"{len(requests)} recorded requests; deployed server {deployed}")
    for item in check.remote_gen(requests, deployed, hold_minutes):
        if "tunnel" in item:    # stop this command to take the engine down early
            print(f"TUNNEL {item['tunnel']}  model openai/{SERVED_NAME}, no key, for {hold_minutes} min", flush=True)
        else:
            _report(item, out)


def _report(result: dict, out: str) -> None:
    with open(out, "w") as f:
        json.dump(result, f, indent=1)

    rows = result["rows"]
    print(f"SkyRL engine: vLLM {result['skyrl_vllm']}, transformers {result['skyrl_transformers']}")
    for r in rows:
        d, s = r["chat_deployed"], r["chat_skyrl"]
        print(f"{r['source']:42s} tokens deployed/skyrl/hf {r['n_deployed']}/{r['n_skyrl_server']}/{r['n_hf']}"
              f"  ids equal {r['ids_equal']} hf {r.get('hf_equals_deployed')}"
              f"  tool call {d.get('tool_name')}/{s.get('tool_name')}"
              f"  reasoning {d.get('reasoning_field')}/{s.get('reasoning_field')}"
              f"  raw think/tool/same command {r.get('raw', {}).get('closes_think')}/{r.get('raw', {}).get('has_tool_call')}"
              f"/{r.get('raw', {}).get('command_equals_chat')}")
    for r in rows:
        c, raw = r.get("chat_reply_ids") or {}, r.get("raw") or {}
        print(f"{r['source']:42s} reply ids chat {c.get('n_ids')}/{c.get('completion_tokens')} tokens, logprobs {c.get('n_logprobs')},"
              f" reasoning in ids {c.get('ids_hold_reasoning')}, </think> {c.get('ids_close_think')}, tool call {c.get('ids_hold_tool_call')}"
              f" | raw path ids {raw.get('n_ids')}/{raw.get('completion_tokens')}, logprobs {raw.get('n_logprobs')}")
    same_ids = sum(bool(r["ids_equal"]) for r in rows)
    same_hf = sum(bool(r.get("hf_equals_deployed")) for r in rows)
    print(f"prompt ids identical, deployed vs SkyRL server: {same_ids}/{len(rows)}")
    print(f"prompt ids identical, deployed vs Hugging Face tokenizer: {same_hf}/{len(rows)}")
    print(f"written: {out}", flush=True)
