"""Per-episode shell sandbox for CLM's ContextEnv (Linux; runs inside Modal containers).

CLM's ContextEnv only needs an object with async `exec(command, timeout_sec)`,
`upload_file(src, dst)` and `download_file(src, dst)`. Harbor gives each episode a Docker
container; here each episode gets a private directory instead, so many episodes run side by
side in one container. (teammate's teachclm Modal-Sandbox runner gives one container per episode;
that is stronger isolation at a higher start-up cost.)

Paths. Each episode sees a private /tmp (holding CLM's /tmp/.live_ctx/LIVE_CTX_MAIN.txt and the
persistent-shell state /tmp/.bash_ctx_state, as in Harbor's container) and a private working
directory /app (Harbor's default). Both are directories of the episode root on the host; this
sandbox maps `/tmp` and `/app` (as whole path components) in commands before they run, in outputs
after, and in the context-file text on upload/download, so an edit that searches for a path it saw
still matches. ContextEnv gets the paper's paths (`paths_namespace()`).

Isolation (partial): episode roots live in a 0700 directory outside /tmp, so `ls /tmp` or
`rm -rf /tmp/*` only touches the episode's own /tmp. Episodes share a uid, so a determined command
could still reach siblings through other absolute paths; paths built up in code
(e.g. "/t" + "mp") are not mapped. Per-episode containers would close both.
The retriever key is kept in a file next to the episode root (not in the model's environment) and
is redacted from everything the model sees.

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

import re

CLM_CTX_DIR = "/tmp/.live_ctx"
CLM_STATE_DIR = "/tmp/.bash_ctx_state"
SHOWN_BIN = "/usr/local/teachclm/bin"  # where `search` and `answer` appear to live
SHOWN_ROOT = "/episode"                 # anything else under the episode root
_COMPONENT = r"(?<![\w.~/-]){}(?=/|[^\w.-]|$)"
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
            room = cap - len(buf)
            buf += chunk[:room]
            if len(chunk) > room and not over:
                over = True
                on_overflow()
        elif not over:
            over = True
            on_overflow()


class LocalSandbox:
    def __init__(self, root: str | Path | None = None, *, env: dict[str, str] | None = None,
                 tools: bool = True, api_key: str | None = None):
        self.root = Path(root or tempfile.mkdtemp(prefix="ep_", dir=_base_dir()))
        self.tmp_dir = self.root / "tmp"            # the episode's /tmp
        self.workdir = self.root / "app"            # the episode's /app (cwd, HOME)
        self.bin_dir = self.root / "bin"
        self.ctx_dir = self.tmp_dir / ".live_ctx"
        self.state_dir = self.tmp_dir / ".bash_ctx_state"
        for d in (self.ctx_dir, self.state_dir, self.workdir, self.bin_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.answers_path = self.root / "answers.json"
        # the key lives next to (not inside) the root, so `env` or `cat` in the episode don't show it
        self.key_path = self.root.with_name(self.root.name + ".key")
        key = api_key if api_key is not None else os.environ.get("TEACHCLM_API_KEY", "")
        fd = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(key)
        self._key = key
        self._mirror_texts: dict[str, tuple[str, str]] = {}  # real path -> (text written, text shown)
        # shown -> real; to_real matches shown paths as whole components, to_fake replaces real
        # prefixes (most specific first)
        self._map = [("/tmp", str(self.tmp_dir)), ("/app", str(self.workdir)), (SHOWN_BIN, str(self.bin_dir)),
                     (SHOWN_ROOT, str(self.root))]
        self._real_re = [(re.compile(_COMPONENT.format(re.escape(fake))), real) for fake, real in self._map]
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
        for pattern, real in self._real_re:
            text = pattern.sub(lambda _m, r=real: r, text)
        return text

    def to_fake(self, text: str) -> str:
        for fake, real in self._map:  # most specific first: ctx/state dirs live under the root
            text = text.replace(real, fake)
        if self._key:
            text = text.replace(self._key, "[REDACTED]")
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
        out = err = b""
        try:
            # wait for bash itself to exit. Not proc.wait(): asyncio's wait() also waits for the
            # pipes to close, which a background child (`cmd &`) keeps open.
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout_sec
            while proc.returncode is None and loop.time() < deadline:
                await asyncio.sleep(0.05)
            rc = proc.returncode
            if rc is None:
                kill(f"[command timed out after {timeout_sec}s]")
                for _ in range(100):
                    if proc.returncode is not None:
                        break
                    await asyncio.sleep(0.05)
                rc = 124
            try:  # background children may still hold the pipes: short grace, then kill them
                out, err = await asyncio.wait_for(asyncio.shield(readers), timeout=1.0)
            except asyncio.TimeoutError:
                kill()
                with contextlib.suppress(asyncio.TimeoutError):
                    out, err = await asyncio.wait_for(readers, timeout=5)
        finally:
            kill()  # no background children outlive the command
        dec = lambda b: self.to_fake((b or b"").decode("utf-8", errors="replace"))
        err_text = dec(err) + "".join("\n" + n for n in notes)
        return ExecResult(stdout=dec(out), stderr=err_text, return_code=rc if rc is not None else 1)

    async def upload_file(self, source_path: str, target_path: str) -> None:
        dst = Path(self.to_real(target_path))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shown = Path(source_path).read_text(encoding="utf-8", errors="replace")
        real = self.to_real(shown)
        dst.write_text(real, encoding="utf-8")
        self._mirror_texts[str(dst)] = (real, shown)

    async def download_file(self, source_path: str, target_path: str) -> None:
        src = self.to_real(source_path)
        text = Path(src).read_text(encoding="utf-8", errors="replace")
        written, shown = self._mirror_texts.get(src, (None, None))
        # path mapping is not perfectly invertible; an untouched file must read back unchanged,
        # or ContextEnv would see an edit nobody made
        Path(target_path).write_text(shown if text == written else self.to_fake(text), encoding="utf-8")

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
        with contextlib.suppress(OSError):
            self.key_path.unlink()
