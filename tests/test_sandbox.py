"""The Modal sandbox against Harbor's Docker container, and its snapshot/restore.

These start real Modal sandboxes, so they only run with TEACHCLM_MODAL=1:

    TEACHCLM_MODAL=1 uv run pytest tests/test_sandbox.py
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from teachclm.agent.sandbox import ModalSandbox

pytestmark = pytest.mark.skipif(os.environ.get("TEACHCLM_MODAL") != "1",
                                reason="set TEACHCLM_MODAL=1 to run tests that start Modal sandboxes")

BATTERY = json.loads((Path(__file__).parent / "fixtures" / "harbor_battery.json").read_text())
TASK_ENV = {"CONTEXTBENCH_STREAM_COUNT": "26", "CONTEXTBENCH_STREAM_SHA256": "x",
            "CONTEXTBENCH_STREAM_PATH": "/app/stream/chunks.jsonl"}


def lines_in_any_order(text):
    return sorted((text or "").splitlines())


# The differences sandbox.py documents, and how each probe is compared despite them.
KNOWN = {
    # stdout and stderr written at the same moment: Docker's order is random
    "echo out; echo err >&2; echo out2": lines_in_any_order,
    "python3 -c \"import sys; print('py-out'); print('py-err', file=sys.stderr)\"": lines_in_any_order,
    # Modal keeps one hidden file of its own in /tmp
    "ls -A /tmp | sort | tr '\\n' ' '; echo; ls -A | sort | tr '\\n' ' '":
        lambda text: (text or "").replace(".__modal_marker ", ""),
    # the uploaded file's owner: the host's user under Docker, root here
    "cat /tmp/probe_ctx/file.txt | od -c | tail -3; stat -c '%U %a' /tmp/probe_ctx/file.txt":
        lambda text: (text or "").replace("UNKNOWN 644", "root 644"),
}


async def answer(sandbox, probe):
    try:
        result = await sandbox.exec(command=probe["command"], timeout_sec=probe["timeout"])
    except Exception as exc:  # noqa: BLE001 - the kind of failure is what is compared
        return {"raised": f"{type(exc).__name__}: {exc}"}
    return {"stdout": result.stdout, "stderr": result.stderr, "return_code": result.return_code}


def test_sandbox_answers_the_battery_as_harbors_docker_container_did(tmp_path):
    async def run():
        async with await ModalSandbox.create(BATTERY["image_digest"], "/app", TASK_ENV) as sandbox:
            await sandbox.exec("mkdir -p /app/stream", timeout_sec=30)      # the task's stream folder
            answers = [await answer(sandbox, probe) for probe in BATTERY["probes"][:-1]]
            local = tmp_path / "up.txt"
            local.write_text(BATTERY["files"]["uploaded"], encoding="utf-8")
            await sandbox.exec("mkdir -p /tmp/probe_ctx", timeout_sec=30)
            await sandbox.upload_file(str(local), "/tmp/probe_ctx/file.txt")
            answers.append(await answer(sandbox, BATTERY["probes"][-1]))
            await sandbox.exec("printf 'edited \\342\\234\\223\\nby a command' > /tmp/probe_ctx/file.txt", timeout_sec=30)
            await sandbox.download_file("/tmp/probe_ctx/file.txt", str(tmp_path / "down.txt"))
            with pytest.raises(Exception):
                await sandbox.download_file("/tmp/probe_ctx/missing.txt", str(tmp_path / "missing.txt"))
            return answers

    answers = asyncio.run(run())
    mismatches = []
    for probe, ours in zip(BATTERY["probes"], answers):
        same_kind = ("raised" in probe) == ("raised" in ours)
        if "raised" in probe:
            same = same_kind and probe["raised"] == ours["raised"]
        else:
            normal = KNOWN.get(probe["command"], lambda text: text)
            same = (same_kind and probe["return_code"] == ours["return_code"] and ours["stderr"] is None
                    and normal(probe["stdout"]) == normal(ours["stdout"]))
        if not same:
            mismatches.append({"command": probe["command"],
                               "docker": {k: probe.get(k) for k in ("stdout", "return_code", "raised")},
                               "ours": ours})
    assert mismatches == []
    assert (tmp_path / "down.txt").read_text(encoding="utf-8") == BATTERY["files"]["downloaded"]


def test_restore_puts_back_exactly_what_snapshot_saved():
    listing = ("cd / && find tmp root app -mindepth 1 ! -name .__modal_marker -printf '%p %y %m %T@\\n' | sort; "
               "find tmp root app -type f ! -name .__modal_marker -exec sha256sum {} + | sort")

    async def run():
        async with await ModalSandbox.create(BATTERY["image_digest"], "/app", {}) as sandbox:
            await sandbox.exec("mkdir -p /tmp/.live_ctx /tmp/ctx_offload && echo context > /tmp/.live_ctx/LIVE_CTX_MAIN.txt "
                               "&& echo saved > /tmp/ctx_offload/kv-0000.txt && echo note > /root/notes.txt "
                               "&& echo work > /app/result.txt && chmod 600 /app/result.txt", timeout_sec=30)
            before = (await sandbox.exec(listing, timeout_sec=30)).stdout
            saved = await sandbox.snapshot()
            await sandbox.exec("echo wiped > /tmp/.live_ctx/LIVE_CTX_MAIN.txt; rm -rf /tmp/ctx_offload /root/notes.txt; "
                               "echo junk > /tmp/junk; mkdir -p /app/new/deep && echo junk > /app/new/deep/f; "
                               "chmod 644 /app/result.txt", timeout_sec=30)
            changed = (await sandbox.exec(listing, timeout_sec=30)).stdout
            await sandbox.restore(saved)
            after = (await sandbox.exec(listing, timeout_sec=30)).stdout
            marker = (await sandbox.exec("test -e /tmp/.__modal_marker; echo $?", timeout_sec=30)).stdout
            still_works = (await sandbox.exec("cat /tmp/ctx_offload/kv-0000.txt", timeout_sec=30)).stdout
            return before, changed, after, marker, still_works

    before, changed, after, marker, still_works = asyncio.run(run())
    assert changed != before
    assert after == before
    assert marker == "0\n" and still_works == "saved\n"
