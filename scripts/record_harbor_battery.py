"""Record how Harbor's Docker environment answers a set of probe commands.

The answers go to tests/fixtures/harbor_battery.json, and the sandbox we run episodes in is tested
against them (tests/test_sandbox.py). Re-record only when Harbor or the task image changes. Needs
Docker running:

    PYTHONPATH=. uv run harbor trial start -p third_party/ContextBench/tasks/kv-store-R130-seed42 \
        -e docker -a scripts.record_harbor_battery:Battery --trial-name battery --trials-dir /tmp/battery
    cp /tmp/battery/battery/agent/harbor_battery.json tests/fixtures/

`Battery` is a Harbor agent that asks its environment the same three things ClmAgent asks (run a
command, upload a file, download a file), so the recording goes through the same code path.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from harbor.agents.base import BaseAgent

# (command, timeout in seconds). Each is answered in a fresh `exec`, in this order.
PROBES: list[tuple[str, int]] = [
    # who and where
    ("pwd", 30), ("whoami; id -u; id -g", 30), ("echo $0", 30), ("echo $HOME", 30), ("echo $PATH", 30),
    ("echo ${SHLVL:-unset} ${LANG:-unset} ${TERM:-unset} ${OLDPWD:-unset}", 30),
    ("env | cut -d= -f1 | grep -v -x -e HOSTNAME -e _ | sort | tr '\\n' ' '", 30),
    ("echo ${PYTHONHASHSEED:-unset} ${PYTHONPATH:-unset} ${PYTHONUNBUFFERED:-unset}", 30),
    ("date +%Z; umask", 30),
    # the shell
    ("[[ a == a ]] && echo bash-test-ok; echo ${BASH_VERSION%%.*}", 30),
    ("shopt -q login_shell && echo login || echo non-login; case $- in *i*) echo interactive;; *) echo batch;; esac", 30),
    ("set -o pipefail; false | true; echo $?", 30),
    ("echo -e 'a\\tb'; printf '%s\\n' x y | od -c | head -2", 30),
    ("test -t 0; echo stdin-tty=$?; test -t 1; echo stdout-tty=$?; test -t 2; echo stderr-tty=$?", 30),
    ("cat; echo after-cat", 30),
    # output and exit codes
    ("echo out; echo err >&2; echo out2", 30), ("python3 -c \"import sys; print('py-out'); print('py-err', file=sys.stderr)\"", 30),
    ("exit 3", 30), ("false", 30), ("no-such-command-xyz", 30), ("kill -9 $$", 30),
    ("printf 'no newline'", 30), ("printf '\\n\\n trailing space \\n\\n'", 30), ("true", 30),
    ("printf 'h\\303\\251llo \\342\\234\\223\\n'; printf '\\377\\376 bad utf8\\n'", 30),
    ("python3 -c \"print('x' * 300000)\" | wc -c; python3 -c \"print('y' * 300000)\" | tail -c 20", 30),
    ("python3 -c \"print('z' * 300000)\"", 60),
    # python
    ("python3 --version; which python3; python3 -c 'import sys; print(sys.stdout.encoding, sys.flags.hash_randomization)'", 30),
    ("python3 -c 'import litellm' 2>&1 | tail -1; python3 -c 'import tiktoken' 2>&1 | tail -1", 30),
    ("for t in bash sh grep sed awk find tar od wc head tail sort cut tr cat curl git jq; do command -v $t >/dev/null && echo $t || echo no-$t; done | tr '\\n' ' '", 30),
    ("grep --version | head -1; sed --version | head -1", 30),
    # state between commands
    ("export PROBE_VAR=1; cd /tmp; echo set", 30), ("echo ${PROBE_VAR:-unset}; pwd", 30),
    ("echo persisted > /tmp/probe_file; mkdir -p /tmp/probe_dir/sub; ls -ld /tmp /tmp/probe_file | awk '{print $1, $3, $4}'", 30),
    ("cat /tmp/probe_file; ls /tmp/probe_dir", 30),
    ("(sleep 1; echo late > /tmp/probe_late) > /dev/null 2>&1 & echo started", 30),
    ("sleep 2; cat /tmp/probe_late", 30),
    ("ls -A /tmp | sort | tr '\\n' ' '; echo; ls -A | sort | tr '\\n' ' '", 30),
    # a command that outlives its timeout
    ("sleep 20; echo too-late", 3),
    ("echo still-usable", 30),
]

UPLOADED = "first line\nhéllo ✓\n\nlast line without newline"


class Battery(BaseAgent):
    @staticmethod
    def name() -> str:
        return "battery"

    def version(self) -> str | None:
        return "1"

    async def setup(self, environment) -> None:
        pass

    async def run(self, instruction, environment, context) -> None:
        async def run(command: str, timeout: int) -> dict:
            try:
                result = await environment.exec(command=command, timeout_sec=timeout)
            except Exception as exc:  # noqa: BLE001 - the kind of failure is what we record
                return {"command": command, "timeout": timeout, "raised": f"{type(exc).__name__}: {exc}"}
            return {"command": command, "timeout": timeout, "stdout": result.stdout,
                    "stderr": result.stderr, "return_code": result.return_code}

        answers = [await run(command, timeout) for command, timeout in PROBES]

        # Files, the way ContextEnv moves the context file.
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "up.txt"
            local.write_text(UPLOADED, encoding="utf-8")
            await environment.exec(command="mkdir -p /tmp/probe_ctx", timeout_sec=30)
            await environment.upload_file(str(local), "/tmp/probe_ctx/file.txt")
            answers.append(await run("cat /tmp/probe_ctx/file.txt | od -c | tail -3; stat -c '%U %a' /tmp/probe_ctx/file.txt", 30))
            await environment.exec(command="printf 'edited \\342\\234\\223\\nby a command' > /tmp/probe_ctx/file.txt", timeout_sec=30)
            back = Path(tmp) / "down.txt"
            await environment.download_file("/tmp/probe_ctx/file.txt", str(back))
            files = {"uploaded": UPLOADED, "downloaded": back.read_text(encoding="utf-8")}
            try:
                await environment.download_file("/tmp/probe_ctx/missing.txt", str(Path(tmp) / "missing.txt"))
                files["missing"] = "no error"
            except Exception as exc:  # noqa: BLE001
                files["missing"] = type(exc).__name__

        image = await run("cat /etc/os-release | grep -E '^(PRETTY_NAME)='; python3 -c 'import platform; print(platform.python_version())'", 30)
        Path(self.logs_dir, "harbor_battery.json").write_text(json.dumps(
            {"image": image["stdout"], "probes": answers, "files": files}, indent=1, ensure_ascii=False) + "\n")
