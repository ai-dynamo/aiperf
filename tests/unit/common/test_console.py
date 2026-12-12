# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import logging
import os
from collections.abc import Iterator
from unittest.mock import patch

import pytest

from aiperf.common.console import NonExitingConsole
from aiperf.exporters.exporter_manager import ExporterManager
from aiperf.plot.logging import setup_console_only_logging, setup_plot_logging

_LINE = "results summary"


@pytest.fixture
def closed_pipe() -> Iterator[io.TextIOWrapper]:
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    stream = os.fdopen(write_fd, "w")
    yield stream
    with contextlib.suppress(OSError):
        stream.close()


@contextlib.contextmanager
def _stdout_never_replaced() -> Iterator[None]:
    """Fail if Rich's default handler dup2()s the null device over stdout."""
    with patch("os.dup2") as dup2:
        yield
    dup2.assert_not_called()


@contextlib.contextmanager
def _isolated_root_logging() -> Iterator[None]:
    """Detach the root handlers (including pytest's) while plot setup replaces them.

    The plot setup functions close every attached root handler, so this runs
    inside the test body, where pytest's call-phase handlers are attached.
    """
    root = logging.getLogger()
    saved, level = root.handlers[:], root.level
    for handler in saved:
        root.removeHandler(handler)
    try:
        yield
    finally:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            handler.close()
        for handler in saved:
            root.addHandler(handler)
        root.setLevel(level)


def test_closed_stream_raises_broken_pipe_without_touching_stdout(
    closed_pipe,
) -> None:
    console = NonExitingConsole(file=closed_pipe, force_terminal=True)
    with _stdout_never_replaced(), pytest.raises(BrokenPipeError):
        console.print(_LINE)
    assert console.quiet


@pytest.mark.parametrize(
    "setup",
    [
        pytest.param(lambda tmp_path: setup_console_only_logging(), id="console_only"),
        pytest.param(lambda tmp_path: setup_plot_logging(tmp_path), id="plot"),
    ],
)
def test_plot_log_handler_survives_closed_stdout(
    setup, tmp_path, closed_pipe, monkeypatch
) -> None:
    with _isolated_root_logging():
        setup(tmp_path)
        (handler,) = [h for h in logging.getLogger().handlers if hasattr(h, "console")]
        assert isinstance(handler.console, NonExitingConsole)
        handler.console.file = closed_pipe
        handle_error: list[logging.LogRecord] = []
        monkeypatch.setattr(handler, "handleError", handle_error.append)

        with _stdout_never_replaced():
            logging.getLogger("aiperf.plot.test").warning(_LINE)

        assert len(handle_error) == 1


def test_exporter_live_console_raises_broken_pipe(closed_pipe) -> None:
    console = ExporterManager._fixed_width_console(
        width=120, file=closed_pipe, force_terminal=True
    )
    assert isinstance(console, NonExitingConsole)
    with _stdout_never_replaced(), pytest.raises(BrokenPipeError):
        console.print(_LINE)


def test_failed_write_is_not_retried_by_later_prints() -> None:
    stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    console = NonExitingConsole(file=stream, force_terminal=False, width=80)

    with pytest.raises(UnicodeEncodeError):
        console.print("snowman \u2603")
    console.print("plain")
    console.print("ascii")

    stream.flush()
    assert stream.buffer.getvalue() == b"plain\nascii\n"


@pytest.mark.parametrize("logger_name", ["aiperf.kube", "aiperf.kube.stderr"])
def test_kube_log_handlers_survive_closed_stream(
    logger_name, closed_pipe, monkeypatch
) -> None:
    from rich.logging import RichHandler

    import aiperf.kubernetes.console  # noqa: F401  (installs the handlers)

    (handler,) = [
        h for h in logging.getLogger(logger_name).handlers if isinstance(h, RichHandler)
    ]
    assert isinstance(handler.console, NonExitingConsole)
    monkeypatch.setattr(handler.console, "file", closed_pipe)
    monkeypatch.setattr(handler.console, "quiet", False)
    handle_error: list[logging.LogRecord] = []
    monkeypatch.setattr(handler, "handleError", handle_error.append)

    with _stdout_never_replaced():
        logging.getLogger(logger_name).warning(_LINE)

    assert len(handle_error) == 1
