"""The container an episode's commands run in.

Upstream ClmAgent asks its environment for three things: run a command, upload a file, download a
file. Under Harbor that environment is a Docker container. `ModalSandbox` gives the same three on a
Modal Sandbox built from the task's image, so the harness, its logs and the gold answers stay
outside anything the model's commands can read.

Commands run the way Harbor's Docker environment runs them (`docker compose exec`): `bash -c
<command>` as root in the task's working directory, with stdin closed, stderr folded into stdout,
and the image's environment plus the task's. tests/fixtures/harbor_battery.json holds what Harbor's
container answered to a set of probe commands; tests/test_sandbox.py checks the sandbox against it.

Known differences from the Docker container, none of which the battery can remove:
- When a command writes to stdout and stderr at the same moment, Docker delivers the two in
  random order. Here they arrive in the order they were written.
- Docker copies the context file in as the host's user; here it belongs to root.
- /tmp holds one hidden file of Modal's own (.__modal_marker).
- The filesystem is not Docker's, so `ls -l` reports other directory sizes, link counts and block
  totals (and, as anywhere, other times).
- The hostname, and the CPU architecture when Docker runs on an ARM laptop.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import modal
from harbor.environments.base import ExecResult

APP_NAME = "teachclm-sandbox"

# Variables Modal adds to a Sandbox that a Docker container from the same image does not have
# (found by comparing the two; the battery test fails if Modal starts adding another). Left in,
# PYTHONHASHSEED and PYTHONPATH would change what the model's own Python prints and can import,
# and TERM would stop bash from reporting the "dumb" terminal it reports under Docker.
_MODAL_ONLY = re.compile(
    r"^(MODAL_.*|.*_NUM_THREADS|PIP_.*|UV_.*|PYTHONHASHSEED|PYTHONPATH|PYTHONUNBUFFERED|"
    r"SOURCE_DATE_EPOCH|SSL_CERT_DIR|TERM|PWD|OLDPWD|SHLVL|_)$")

# `sh` only sets up the streams; the command itself runs as `bash -c <command>`, as under Harbor.
_RUN = 'exec bash -c "$1" 2>&1 </dev/null'

# What an episode's commands are expected to change, and so what snapshot() and restore() cover.
_STATE_DIRS = ("/tmp", "/root")
_KEEP = ".__modal_marker"  # Modal's own file in /tmp


class ModalSandbox:
    """One episode's container. Create with `await ModalSandbox.create(...)`, end with `close()`."""

    def __init__(self, sandbox: modal.Sandbox, workdir: str, task_env: dict[str, str], env: dict[str, str]):
        self._sandbox = sandbox
        self.workdir = workdir
        self._env = env
        self._snapshots = 0
        # ContextBench's stream loader reads the task's settings from here, as it does under Harbor.
        self.task_env_config = SimpleNamespace(env=dict(task_env), workdir=workdir)

    @classmethod
    async def create(cls, image: str = "python:3.12-slim", workdir: str = "/app",
                     env: dict[str, str] | None = None, timeout: int = 4 * 3600) -> "ModalSandbox":
        """Start a container from `image` (a registry tag or digest). `env` is the task's own
        environment; `timeout` is the container's maximum lifetime in seconds."""
        app = await modal.App.lookup.aio(APP_NAME, create_if_missing=True)
        sandbox = await modal.Sandbox.create.aio(
            app=app, image=modal.Image.from_registry(image), workdir=workdir, timeout=timeout)
        try:
            probe = await sandbox.exec.aio("bash", "-c", "env -0; printf 'HOSTNAME=%s' \"$(hostname)\"")
            raw = await probe.stdout.read.aio()
            await probe.wait.aio()
            image_env = dict(item.split("=", 1) for item in raw.split("\0") if "=" in item)
            kept = {k: v for k, v in image_env.items() if not _MODAL_ONLY.match(k)}
            return cls(sandbox, workdir, env or {}, {**kept, **(env or {})})
        except BaseException:
            await sandbox.terminate.aio()
            raise

    async def close(self) -> None:
        await self._sandbox.terminate.aio()

    async def __aenter__(self) -> "ModalSandbox":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    # --------------------------------------------------- what the agent calls

    async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None,
                   timeout_sec: int | None = None, user: str | int | None = None) -> ExecResult:
        """Run `command` as Harbor's Docker environment would. Output comes back in `stdout`
        (stderr included); a command that outlives `timeout_sec` raises, as it does there."""
        if user is not None:
            raise NotImplementedError("commands run as the image's user (root)")
        variables = [f"{k}={v}" for k, v in {**self._env, **(env or {})}.items()]
        process = await self._sandbox.exec.aio(
            "env", "-i", *variables, "sh", "-c", _RUN, "bash", command,
            workdir=cwd or self.workdir, timeout=timeout_sec + 30 if timeout_sec else None, text=False)

        async def finish() -> tuple[bytes, int]:
            return await process.stdout.read.aio(), await process.wait.aio()

        try:
            output, code = await asyncio.wait_for(finish(), timeout_sec or None)
        except asyncio.TimeoutError:
            raise RuntimeError(f"Command timed out after {timeout_sec} seconds") from None
        return ExecResult(stdout=output.decode(errors="replace") if output else None, stderr=None,
                          return_code=code or 0)

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        await self._sandbox.filesystem.copy_from_local.aio(str(source_path), target_path)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        await self._sandbox.filesystem.copy_to_local.aio(source_path, str(target_path))

    # ------------------------------------------------------------- branching

    async def _admin(self, script: str) -> None:
        process = await self._sandbox.exec.aio("bash", "-c", script)
        output = await process.stdout.read.aio() + await process.stderr.read.aio()
        if await process.wait.aio() != 0:
            raise RuntimeError(f"sandbox bookkeeping failed: {output[-500:]}")

    def _state_dirs(self) -> list[str]:
        return list(dict.fromkeys([*_STATE_DIRS, self.workdir]))

    async def snapshot(self) -> str:
        """Save the files an episode can have changed (/tmp, /root and the working directory).
        Returns a handle for `restore`. Changes elsewhere on the filesystem are not covered."""
        self._snapshots += 1
        archive = f"/var/teachclm/snapshot-{self._snapshots}.tar"
        dirs = " ".join(d.lstrip("/") for d in self._state_dirs())
        # posix format keeps sub-second modification times, which the default format drops
        await self._admin(f"mkdir -p /var/teachclm && tar -C / --format=posix --exclude={_KEEP} -cf {archive} {dirs}")
        return archive

    async def restore(self, archive: str) -> None:
        """Put the files back exactly as `snapshot` saved them, removing anything created since."""
        dirs = " ".join(self._state_dirs())
        await self._admin(f"find {dirs} -mindepth 1 ! -name {_KEEP} -delete && tar -C / -xf {archive}")
