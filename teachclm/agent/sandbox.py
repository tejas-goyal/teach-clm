"""Per-episode shell sandbox for CLM's ContextEnv (Linux; runs inside Modal containers).

CLM's ContextEnv only needs an object with async `exec(command, timeout_sec)`,
`upload_file(src, dst)` and `download_file(src, dst)`. Harbor gives each episode a Docker
container; here each episode gets a private directory instead, so many episodes run side by
side in one container. (teammate's teachclm Modal-Sandbox runner gives one container per episode;
that is stronger isolation at a higher start-up cost.)

Paths. CLM's prompt names fixed paths (/tmp/.live_ctx/LIVE_CTX_MAIN.txt, the persistent-shell
state dir /tmp/.bash_ctx_state). Everything the model and ContextEnv see uses those paths: give
ContextEnv the default `Paths` (`paths_namespace()`), and this sandbox maps them to the episode's
own directories in both directions - in commands before they run, in outputs after, and in the
context-file text on upload/download (so an edit that searches for a path it saw still matches).

Isolation (partial): episode roots live in a 0700 directory outside /tmp with their own HOME and
TMPDIR, so a stray `ls /tmp` or `rm -rf /tmp/*` does not reach sibling episodes. They share a
uid, so a determined command could still find them; per-episode containers would close that.
The retriever key is kept in a file outside the episode root, not in the model's environment.

The episode gets `search` and `answer` on its PATH (teachclm.tasks.qa_tools).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

CLM_CTX_DIR = "/tmp/.live_ctx"
CLM_STATE_DIR = "/tmp/.bash_ctx_state"
SHOWN_ROOT = "/tmp/episode"           # how the episode root appears to the model
MAX_OUTPUT_BYTES = 2_000_000          # per stream; ContextEnv truncates further for the model
BASE_DIR = Path(os.environ.get("TEACHCLM_SANDBOX_BASE", "/var/tmp/teachclm"))


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    return_code: int


def _package_root() -> str:
    import teachclm

    return str(Path(teachclm.__file__).resolve().parent.parent)


def _base_dir() -> Path:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    BASE_DIR.chmod(0o700)
    return BASE_DIR


async def _read_capped(stream: asyncio.StreamReader, cap: int, on_overflow) -> bytes:
    """Read a stream, keeping the first `cap` bytes; past that, call on_overflow() once and drain."""
    buf, over = bytearray(), False
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            return bytes(buf)
        if len(buf) < cap:
            buf += chunk[: cap - len(buf)]
        elif not over:
            over = True
            on_overflow()


class LocalSandbox:
    def __init__(self, root: str | Path | None = None, *, env: dict[str, str] | None = None,
                 tools: bool = True, api_key: str | None = None):
        self.root = Path(root or tempfile.mkdtemp(prefix="ep_", dir=_base_dir()))
        self.ctx_dir = self.root / "live_ctx"
        self.state_dir = self.root / "bash_state"
        self.workdir = self.root / "work"
        self.bin_dir = self.root / "bin"
        self.tmp_dir = self.root / "tmp"
        for d in (self.ctx_dir, self.state_dir, self.workdir, self.bin_dir, self.tmp_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.answers_path = self.root / "answers.json"
        # the key lives next to (not inside) the root, so `env` or `cat` in the episode don't show it
        self.key_path = self.root.with_name(self.root.name + ".key")
        key = api_key if api_key is not None else os.environ.get("TEACHCLM_API_KEY", "")
        self.key_path.write_text(key)
        self.key_path.chmod(0o600)
        self._map = [(CLM_CTX_DIR, str(self.ctx_dir)), (CLM_STATE_DIR, str(self.state_dir)),
                     (SHOWN_ROOT, str(self.root))]
        extra = dict(env or {})
        extra.pop("TEACHCLM_API_KEY", None)
        self.env = {
            "PATH": f"{self.bin_dir}:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(self.workdir),
            "TMPDIR": str(self.tmp_dir),
            "LANG": "C.UTF-8",
            "PYTHONPATH": _package_root(),
            "TEACHCLM_ANSWERS": str(self.answers_path),
            "TEACHCLM_KEY_FILE": str(self.key_path),
            **extra,
        }
        if tools:
            self._install_tools()

    # ------------------------------------------------------------------ setup
    def _install_tools(self) -> None:
        for name in ("search", "answer"):
            script = self.bin_dir / name
            script.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m teachclm.tasks.qa_tools {name} "$@"\n')
            script.chmod(0o755)

    @staticmethod
    def paths_namespace() -> SimpleNamespace:
        """For clm_harness Paths: the paper's fixed paths (this sandbox maps them per episode)."""
        return SimpleNamespace(_CTX_DIR=CLM_CTX_DIR, _CTX_FILE=f"{CLM_CTX_DIR}/LIVE_CTX_MAIN.txt",
                               _STATE_DIR=CLM_STATE_DIR)

    # --------------------------------------------------------------- path map
    def to_real(self, text: str) -> str:
        for fake, real in self._map:
            text = text.replace(fake, real)
        return text

    def to_fake(self, text: str) -> str:
        for fake, real in self._map:  # most specific first: ctx/state dirs live under the root
            text = text.replace(real, fake)
        return text

    # -------------------------------------------------------------------- API
    async def exec(self, command: str, timeout_sec: int | float = 120, **_) -> ExecResult:
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", self.to_real(command), cwd=str(self.workdir), env=self.env,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        notes: list[str] = []

        def kill(reason: str | None = None):
            if reason and reason not in notes:
                notes.append(reason)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)

        overflow = lambda: kill(f"[output exceeded {MAX_OUTPUT_BYTES} bytes; command killed]")
        readers = asyncio.gather(_read_capped(proc.stdout, MAX_OUTPUT_BYTES, overflow),
                                 _read_capped(proc.stderr, MAX_OUTPUT_BYTES, overflow))
        try:
            out, err = await asyncio.wait_for(asyncio.shield(readers), timeout=timeout_sec)
            rc = await proc.wait()
        except asyncio.TimeoutError:
            kill(f"[command timed out after {timeout_sec}s]")
            try:
                out, err = await asyncio.wait_for(readers, timeout=5)
            except asyncio.TimeoutError:  # a detached grandchild still holds the pipe
                out, err = b"", b""
            rc = 124
        finally:
            kill()  # no background children outlive the command
        dec = lambda b: self.to_fake((b or b"").decode("utf-8", errors="replace"))
        err_text = dec(err) + "".join("\n" + n for n in notes)
        return ExecResult(stdout=dec(out), stderr=err_text, return_code=rc if rc is not None else 1)

    async def upload_file(self, source_path: str, target_path: str) -> None:
        dst = Path(self.to_real(target_path))
        dst.parent.mkdir(parents=True, exist_ok=True)
        text = Path(source_path).read_text(encoding="utf-8", errors="replace")
        dst.write_text(self.to_real(text), encoding="utf-8")

    async def download_file(self, source_path: str, target_path: str) -> None:
        text = Path(self.to_real(source_path)).read_text(encoding="utf-8", errors="replace")
        Path(target_path).write_text(self.to_fake(text), encoding="utf-8")

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
        with contextlib.suppress(OSError):
            self.key_path.unlink()
