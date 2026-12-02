# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Subprocess sandbox for graders that run model-written Python against tests.

Each run gets a private working directory, a minimal environment and CPU,
memory and file-size limits, and its whole process group is killed afterwards,
or when the grader's process dies (a death pipe, as in the ``code_execution``
worker). A random token is printed after the tests, and a run only passes if it
appears, so an exit with status 0 before the tests ran (``sys.exit(0)``) is an
``early_exit``, not a pass. The code can still read files and use the network:
run untrusted models only in an isolated container.
"""

from __future__ import annotations

import asyncio
import os
import re
import secrets
import signal
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import BinaryIO

from aiperf.common.constants import IS_WINDOWS

PASS, EARLY_EXIT, FAIL, TIMEOUT = "pass", "early_exit", "fail", "timeout"
# The sandbox killed the run itself (aclose), so there is no verdict.
ABORTED = "aborted"

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*([\w+-]*)\s*$")
_CODE_TAGS = frozenset({"", "python", "py", "python3"})
_STDERR_TAIL = 2048
_STDOUT_TAIL = 65536
_FILE_SIZE_LIMIT = 16 * 1024 * 1024

# Prepended to every script. Hard limits too, so the model's code cannot raise them
# (unless the grader runs as root, which cannot be prevented here). The watcher
# thread kills the process group once the grader's end of the death pipe closes,
# so a test run cannot outlive a record processor that dies without cleanup
# (RLIMIT_CPU does not bound a sleeping process).
_PREAMBLE = """\
import os as _aiperf_os, signal as _aiperf_signal, threading as _aiperf_threading
def _aiperf_watch(fd={death_fd}, os=_aiperf_os, signal=_aiperf_signal):
    try:
        while os.read(fd, 4096):
            pass
    except OSError:
        pass
    os.killpg(0, signal.SIGKILL)
_aiperf_threading.Thread(target=_aiperf_watch, daemon=True).start()
del _aiperf_os, _aiperf_signal, _aiperf_threading, _aiperf_watch
import resource as _aiperf_resource
for _aiperf_limit, _aiperf_value in (
    (_aiperf_resource.RLIMIT_CPU, {cpu}),
    (_aiperf_resource.RLIMIT_AS, {memory}),
    (_aiperf_resource.RLIMIT_FSIZE, {fsize}),
):
    try:
        _aiperf_resource.setrlimit(_aiperf_limit, (_aiperf_value, _aiperf_value))
    except (ValueError, OSError):
        pass
del _aiperf_resource, _aiperf_limit, _aiperf_value
"""


def extract_code_block(response_text: str) -> str | None:
    """Return the body of the last closed Python or untagged fenced block, if any."""
    blocks: list[str] = []
    tag: str | None = None
    opener = ""
    body: list[str] = []
    for line in response_text.splitlines():
        fence = _FENCE_RE.match(line)
        if tag is None:
            if fence:
                opener, tag, body = fence[1], fence[2].lower(), []
        elif (
            fence
            and not fence[2]
            and fence[1][0] == opener[0]
            and len(fence[1]) >= len(opener)
        ):
            if tag in _CODE_TAGS:
                blocks.append("\n".join(body))
            tag = None
        else:
            body.append(line)
    return blocks[-1] if blocks else None


def check_posix(grader: str) -> None:
    """Raise on Windows, which has no process groups or resource limits."""
    if IS_WINDOWS:
        raise RuntimeError(
            f"{grader} needs POSIX process groups and resource limits; run it on "
            "Linux, macOS or WSL"
        )


def _kill_group(pid: int) -> None:
    # start_new_session makes the child its own process group leader, so this
    # also reaches grandchildren that outlive it.
    with suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, signal.SIGKILL)


def _tail(f: BinaryIO, limit: int) -> str:
    # Reads the parent's own descriptor: the child can replace the path (say, with
    # a FIFO that would block an open()), but not the file this handle points at.
    f.seek(max(0, os.fstat(f.fileno()).st_size - limit))
    return f.read().decode("utf-8", "replace")


class PythonSandbox:
    """Runs Python scripts in limited, killable subprocesses, a bounded number at a time."""

    def __init__(
        self,
        *,
        timeout: float,
        memory_bytes: int,
        concurrency: int,
        prefix: str,
    ) -> None:
        self._timeout = timeout
        self._memory_bytes = memory_bytes
        self._prefix = prefix
        self._semaphore = asyncio.Semaphore(concurrency)
        self._running: set[int] = set()
        self._closed = False
        # Children inherit the read end; this process holds the write end until
        # aclose or exit, whichever comes first.
        self._death_r, self._death_w = os.pipe()
        os.set_inheritable(self._death_r, True)

    async def run(self, body: str) -> tuple[str, str]:
        """Run ``body`` (which runs the tests) and return ``(label, detail)``.

        The label is ``pass`` (exit 0 after the tests), ``early_exit``,
        ``fail``, ``timeout``, or ``aborted`` when ``aclose`` stopped it.

        Raises:
            OSError: the subprocess or its working directory cannot be created.
        """
        nonce = secrets.token_hex(16)
        # Leading newline: output without one must not glue onto the token.
        token_line = "\n" + nonce
        script = "".join(
            [
                _PREAMBLE.format(
                    death_fd=self._death_r,
                    cpu=int(self._timeout) + 1,
                    memory=self._memory_bytes,
                    fsize=_FILE_SIZE_LIMIT,
                ),
                body,
                f"print({token_line!r}, flush=True)\n",
            ]
        )
        async with self._semaphore:
            if self._closed:
                return ABORTED, "grader closed before the tests ran"
            with tempfile.TemporaryDirectory(prefix=self._prefix) as tmp:
                return await self._run_in(Path(tmp), script, nonce)

    async def _run_in(self, workdir: Path, script: str, nonce: str) -> tuple[str, str]:
        (workdir / "main.py").write_text(script, encoding="utf-8")
        with (
            tempfile.TemporaryFile(dir=workdir) as out,
            tempfile.TemporaryFile(dir=workdir) as err,
        ):
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                "main.py",
                cwd=workdir,
                env={"PATH": os.environ.get("PATH", ""), "HOME": str(workdir)},
                stdin=asyncio.subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
                pass_fds=(self._death_r,),
            )
            self._running.add(proc.pid)
            try:
                await asyncio.wait_for(proc.wait(), self._timeout)
            except TimeoutError:
                return TIMEOUT, f"killed after {self._timeout:g}s"
            finally:
                _kill_group(proc.pid)
                if proc.returncode is None:
                    await proc.wait()
                self._running.discard(proc.pid)
            if self._closed:
                return ABORTED, "grader closed while the tests ran"
            stderr = _tail(err, _STDERR_TAIL).strip()
            if proc.returncode == -signal.SIGXCPU:
                return TIMEOUT, "CPU time limit exceeded"
            if proc.returncode != 0:
                return FAIL, f"exit {proc.returncode}; stderr: {stderr}"
            if nonce in _tail(out, _STDOUT_TAIL).split():
                return PASS, "exit 0 after the tests"
            return EARLY_EXIT, "exit 0 before the tests completed"

    async def aclose(self) -> None:
        """Kill every running script and stop accepting new ones."""
        if self._closed:
            return
        self._closed = True
        for pid in list(self._running):
            _kill_group(pid)
        self._running.clear()
        for fd in (self._death_w, self._death_r):
            with suppress(OSError):
                os.close(fd)
