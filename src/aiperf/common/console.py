# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rich console that reports a closed output stream instead of exiting."""

import errno

from rich.console import Console


class NonExitingConsole(Console):
    """Console whose broken-pipe handling never exits the process.

    Rich's default ``on_broken_pipe`` dup2()s ``/dev/null`` over ``sys.stdout``
    (even when the console writes to another stream) and raises ``SystemExit``.
    ``SystemExit`` escapes ``except Exception``, ``logging.Handler.handleError``
    and asyncio task error handling, so one closed pipe could skip readiness or
    shutdown cleanup. Raise ``BrokenPipeError`` instead and leave stdout alone,
    so callers handle a closed stream like any other ``OSError``.

    Rich also clears its output buffer only after a successful write, so after
    a ``UnicodeEncodeError`` or ``OSError`` every later print would retry the
    failed text and the buffer would keep growing. Drop the unwritten output
    when a write fails.
    """

    def on_broken_pipe(self) -> None:
        self.quiet = True
        raise BrokenPipeError(errno.EPIPE, "console output stream is closed")

    def _check_buffer(self) -> None:
        try:
            super()._check_buffer()
        except BaseException:
            del self._buffer[:]
            raise
