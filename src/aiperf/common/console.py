# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rich console that reports a closed output stream instead of exiting."""

import contextlib
import errno
import logging
import os
import sys

from rich.console import Console
from rich.logging import RichHandler


class NonExitingConsole(Console):
    """Console whose broken-pipe handling never exits the process.

    Rich's default ``on_broken_pipe`` dup2()s ``/dev/null`` over ``sys.stdout``
    (even when the console writes to another stream) and raises ``SystemExit``.
    ``SystemExit`` escapes ``except Exception``, ``logging.Handler.handleError``
    and asyncio task error handling, so one closed pipe could skip readiness or
    shutdown cleanup. Raise ``BrokenPipeError`` instead, so callers handle a
    closed stream like any other ``OSError``.

    The null device is still redirected, but only onto this console's own
    stream: the bytes left in that stream's buffer then flush harmlessly during
    interpreter shutdown, and a healthy stdout or stderr is never replaced.

    Rich also clears its output buffer only after a successful write, so after
    a ``UnicodeEncodeError`` or ``OSError`` every later print would retry the
    failed text and the buffer would keep growing. Drop the unwritten output
    when a write fails.
    """

    def on_broken_pipe(self) -> None:
        self.quiet = True
        with contextlib.suppress(AttributeError, OSError, ValueError):
            fd = self.file.fileno()
            devnull = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(devnull, fd)
            finally:
                os.close(devnull)
        raise BrokenPipeError(errno.EPIPE, "console output stream is closed")

    def _check_buffer(self) -> None:
        try:
            super()._check_buffer()
        except BaseException:
            del self._buffer[:]
            raise


class ClosedStreamRichHandler(RichHandler):
    """RichHandler that drops records quietly once its output stream is closed.

    A reader that went away (``| head``) is not a logging error; reporting it
    would print a ``--- Logging error ---`` traceback for every record. Any
    other write failure still goes to ``logging.Handler.handleError``.
    """

    def handleError(self, record: logging.LogRecord) -> None:
        if isinstance(sys.exc_info()[1], BrokenPipeError):
            return
        super().handleError(record)
