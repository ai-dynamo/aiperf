# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import contextlib
import errno
import io
import logging
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from pytest import param
from rich.logging import RichHandler

import aiperf.kubernetes.console  # noqa: F401  (installs the kube log handlers)
from aiperf.common.console import ClosedStreamRichHandler, NonExitingConsole
from aiperf.common.constants import IS_WINDOWS
from aiperf.exporters.exporter_manager import ExporterManager
from aiperf.plot.logging import setup_console_only_logging, setup_plot_logging
from tests.harness.root_logging import isolated_root_logging

_LINE = "results summary"
_STD_FDS = (0, 1, 2)


@pytest.fixture
def closed_pipe() -> Iterator[io.TextIOWrapper]:
    if IS_WINDOWS:
        pytest.skip("Windows reports a write to a closed pipe as EINVAL, not EPIPE")
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    stream = os.fdopen(write_fd, "w")
    yield stream
    with contextlib.suppress(OSError):
        stream.close()


@contextlib.contextmanager
def _dup2_targets(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Record every ``os.dup2`` target fd, still performing the real call."""
    targets: list[int] = []
    real_dup2 = os.dup2

    def spy(fd: int, fd2: int, inheritable: bool = True) -> int:
        targets.append(fd2)
        return real_dup2(fd, fd2, inheritable)

    with monkeypatch.context() as mp:
        mp.setattr(os, "dup2", spy)
        yield targets
    assert not set(targets) & set(_STD_FDS), (
        f"dup2 replaced a standard stream fd: {targets}"
    )


def _is_devnull(fd: int) -> bool:
    return os.path.samestat(os.fstat(fd), os.stat(os.devnull))


def test_closed_stream_raises_broken_pipe_and_nulls_only_its_own_fd(
    closed_pipe: io.TextIOWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    console = NonExitingConsole(file=closed_pipe, force_terminal=True)
    with _dup2_targets(monkeypatch) as targets, pytest.raises(BrokenPipeError):
        console.print(_LINE)
    assert console.quiet
    assert targets == [closed_pipe.fileno()]
    assert _is_devnull(closed_pipe.fileno())
    # The bytes stuck in the stream's buffer now flush to the null device, so
    # interpreter shutdown no longer hits the broken pipe again.
    closed_pipe.flush()


def test_temporary_null_fd_is_closed(
    closed_pipe: io.TextIOWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[int] = []
    closed: list[int] = []
    real_open, real_close = os.open, os.close

    def spy_open(path: str, flags: int, *args: int) -> int:
        fd = real_open(path, flags, *args)
        opened.append(fd)
        return fd

    def spy_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    console = NonExitingConsole(file=closed_pipe, force_terminal=True)
    with pytest.raises(BrokenPipeError):
        console.print(_LINE)
    monkeypatch.undo()

    assert len(opened) == 1
    assert closed == opened


def test_temporary_null_fd_is_closed_when_dup2_fails(
    closed_pipe: io.TextIOWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[int] = []
    closed: list[int] = []
    real_open, real_close = os.open, os.close

    def spy_open(path: str, flags: int, *args: int) -> int:
        fd = real_open(path, flags, *args)
        opened.append(fd)
        return fd

    def spy_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    def failing_dup2(fd: int, fd2: int, inheritable: bool = True) -> int:
        raise OSError(errno.EBADF, "Bad file descriptor")

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    monkeypatch.setattr(os, "dup2", failing_dup2)
    console = NonExitingConsole(file=closed_pipe, force_terminal=True)
    with pytest.raises(BrokenPipeError):
        console.print(_LINE)
    monkeypatch.undo()

    assert len(opened) == 1
    assert closed == opened


class _BrokenStreamWithoutFd(io.StringIO):
    def write(self, s: str) -> int:
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")


def test_unusable_fileno_still_raises_broken_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(os, "open", lambda path, *a: opened.append(path) or -1)
    console = NonExitingConsole(file=_BrokenStreamWithoutFd(), force_terminal=True)
    with _dup2_targets(monkeypatch) as targets, pytest.raises(BrokenPipeError):
        console.print(_LINE)
    assert console.quiet
    assert targets == []
    assert opened == []


@pytest.mark.parametrize(
    "setup",
    [
        param(lambda tmp_path: setup_console_only_logging(), id="console_only"),
        param(lambda tmp_path: setup_plot_logging(tmp_path), id="plot"),
    ],
)  # fmt: skip
def test_plot_log_handler_survives_closed_stdout(
    setup: Callable[[Path], None],
    tmp_path: Path,
    closed_pipe: io.TextIOWrapper,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with isolated_root_logging():
        setup(tmp_path)
        (handler,) = [h for h in logging.getLogger().handlers if hasattr(h, "console")]
        assert isinstance(handler, ClosedStreamRichHandler)
        assert isinstance(handler.console, NonExitingConsole)
        handler.console.file = closed_pipe
        base_handle_error: list[logging.LogRecord] = []
        monkeypatch.setattr(
            logging.Handler,
            "handleError",
            lambda self, record: base_handle_error.append(record),
        )

        with _dup2_targets(monkeypatch) as targets:
            logging.getLogger("aiperf.plot.test").warning(_LINE)
            logging.getLogger("aiperf.plot.test").warning(_LINE)

        assert base_handle_error == []
        assert targets == [closed_pipe.fileno()]


def test_exporter_live_console_raises_broken_pipe(
    closed_pipe: io.TextIOWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    console = ExporterManager._fixed_width_console(
        width=120, file=closed_pipe, force_terminal=True
    )
    assert isinstance(console, NonExitingConsole)
    with _dup2_targets(monkeypatch), pytest.raises(BrokenPipeError):
        console.print(_LINE)


def test_failed_write_is_not_retried_by_later_prints() -> None:
    stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii", newline="\n")
    console = NonExitingConsole(file=stream, force_terminal=False, width=80)

    with pytest.raises(UnicodeEncodeError):
        console.print("snowman ☃")
    console.print("plain")
    console.print("ascii")

    stream.flush()
    assert stream.buffer.getvalue() == b"plain\nascii\n"


class _FailingStream(io.StringIO):
    def write(self, s: str) -> int:
        raise OSError(errno.EIO, "Input/output error")


def test_unrelated_write_error_still_reaches_handle_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = ClosedStreamRichHandler(
        console=NonExitingConsole(file=_FailingStream(), force_terminal=True),
        show_time=False,
        show_path=False,
    )
    base_handle_error: list[logging.LogRecord] = []
    monkeypatch.setattr(
        logging.Handler,
        "handleError",
        lambda self, record: base_handle_error.append(record),
    )

    handler.emit(logging.makeLogRecord({"msg": _LINE, "levelno": logging.ERROR}))

    assert len(base_handle_error) == 1


@pytest.mark.parametrize(
    "logger_name, std_stream",
    [
        param("aiperf.kube", "stdout", id="kube_stdout"),
        param("aiperf.kube.stderr", "stderr", id="kube_stderr"),
    ],
)  # fmt: skip
def test_kube_log_handlers_survive_closed_stream(
    logger_name: str,
    std_stream: str,
    closed_pipe: io.TextIOWrapper,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (handler,) = [
        h for h in logging.getLogger(logger_name).handlers if isinstance(h, RichHandler)
    ]
    assert isinstance(handler, ClosedStreamRichHandler)
    assert isinstance(handler.console, NonExitingConsole)
    assert handler.console._file is None

    with monkeypatch.context() as mp:
        mp.setattr(handler.console, "_file", closed_pipe)
        mp.setattr(handler.console, "quiet", False)
        base_handle_error: list[logging.LogRecord] = []
        mp.setattr(
            logging.Handler,
            "handleError",
            lambda self, record: base_handle_error.append(record),
        )
        with _dup2_targets(mp) as targets:
            logging.getLogger(logger_name).warning(_LINE)

        assert base_handle_error == []
        assert targets == [closed_pipe.fileno()]

    # Undo restores the dynamic lookup instead of pinning the stream that was
    # current while the test ran, so later capsys/capfd swaps are followed.
    assert handler.console._file is None
    replacement = io.StringIO()
    mp_stream = pytest.MonkeyPatch()
    try:
        mp_stream.setattr(sys, std_stream, replacement)
        assert handler.console.file is replacement
    finally:
        mp_stream.undo()
    assert handler.console.file is getattr(sys, std_stream)


_PLOT_CHILD = """
    from aiperf.plot.logging import setup_console_only_logging
    import logging
    setup_console_only_logging()
    log = logging.getLogger("aiperf.plot.child")
"""

_KUBE_CHILD = """
    from aiperf.kubernetes.console import logger as log
"""


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX EPIPE semantics")
@pytest.mark.parametrize(
    "child",
    [
        param(_PLOT_CHILD, id="plot"),
        param(_KUBE_CHILD, id="kube"),
    ],
)  # fmt: skip
def test_cli_exits_quietly_when_stdout_reader_is_gone(child: str) -> None:
    """``aiperf plot ... | head -1`` / ``aiperf kube ... | head -1`` after ``head`` exits.

    No ``--- Logging error ---`` traceback, no ``Exception ignored`` from the
    interpreter's final stdout flush, and the normal exit status is kept.
    """
    script = textwrap.dedent(child) + textwrap.dedent("""
        import sys
        for _ in range(3):
            log.warning("x" * 200)
        sys.stderr.write("REACHED_END\\n")
    """)
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            stdout=write_fd,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120,
            check=False,
        )
    finally:
        os.close(write_fd)

    assert "REACHED_END" in proc.stderr
    assert "Logging error" not in proc.stderr
    assert "Exception ignored" not in proc.stderr
    assert "BrokenPipeError" not in proc.stderr
    assert proc.returncode == 0, proc.stderr
