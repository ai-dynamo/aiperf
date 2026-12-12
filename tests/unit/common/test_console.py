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


@pytest.fixture
def restore_root_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        handler.close()
    for handler in handlers:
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
@pytest.mark.usefixtures("restore_root_logging")
def test_plot_log_handler_survives_closed_stdout(
    setup, tmp_path, closed_pipe, monkeypatch
) -> None:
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
