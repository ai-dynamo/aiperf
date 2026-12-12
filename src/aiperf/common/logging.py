# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import codecs
import errno
import logging
import multiprocessing
import queue
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Console, ConsoleRenderable, Group
from rich.highlighter import ReprHighlighter
from rich.logging import RichHandler
from rich.text import Text
from rich.traceback import Traceback

from aiperf.common.aiperf_logger import _DEBUG, _TRACE, AIPerfLogger
from aiperf.common.environment import Environment
from aiperf.common.utils import is_tty
from aiperf.config.artifacts import OutputDefaults
from aiperf.config.runtime import ServiceDefaults
from aiperf.plugin import plugins
from aiperf.plugin.enums import PluginType, ServiceType, UIType

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun

_logger = AIPerfLogger(__name__)
_global_log_queue: "multiprocessing.Queue | None" = None
_log_queue_lock = threading.Lock()

_LOG_LEVEL_STYLES = {
    "TRACE": "dim",
    "DEBUG": "dim",
    "INFO": "cyan",
    "NOTICE": "blue",
    "WARNING": "yellow",
    "SUCCESS": "green",
    "ERROR": "red",
    "CRITICAL": "bold red",
}

_BASIC_LOG_FORMAT = (
    "%(asctime)s.%(msecs)03d %(levelname)-8s %(message)s (%(filename)s:%(lineno)d)"
)
_BASIC_DATE_FORMAT = "%H:%M:%S"


class _EncodableFormatter(logging.Formatter):
    """Formatter that degrades characters the stream cannot encode.

    A single-byte console encoding, and cp1252 is the Windows default, cannot
    represent the box-drawing characters Rich puts in a rendered table. Writing
    one raises inside ``StreamHandler.emit``, and logging's own handler then
    discards the whole record: the operator loses the line entirely rather than
    the character. Substituting keeps the line.
    """

    def __init__(self, *args, encoding: str, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._encoding = encoding

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        return formatted.encode(self._encoding, errors="replace").decode(self._encoding)


def _stream_encoding(stream: object) -> str | None:
    return getattr(stream, "encoding", None) or None


def is_utf8_encoding(encoding: str | None) -> bool:
    """Whether a stream reporting ``encoding`` can take any message as is.

    The one rule for "is this sink narrower than the message", shared by the
    basic formatter and the sweep table's box style so the two cannot drift.
    """
    if encoding is None:
        return False
    try:
        return codecs.lookup(encoding).name == "utf-8"
    except LookupError:
        return False


def _encodable_formatter(
    fmt: str, datefmt: str | None, encoding: str | None
) -> logging.Formatter:
    """A plain formatter on a UTF-8 sink, a substituting one on anything else.

    Anything not known to be UTF-8 is treated as possibly narrower than the
    message, including a stream that reports no encoding and a codec name
    Python does not recognise. Guessing UTF-8 there costs the whole record when
    the guess is wrong, while substituting costs one character when it was
    right, so the unknown cases fall back to ASCII.
    """
    if is_utf8_encoding(encoding):
        return logging.Formatter(fmt, datefmt=datefmt)
    if encoding is not None:
        try:
            codecs.lookup(encoding)
            return _EncodableFormatter(fmt, datefmt=datefmt, encoding=encoding)
        except LookupError:
            pass
    return _EncodableFormatter(fmt, datefmt=datefmt, encoding="ascii")


def _basic_formatter(encoding: str | None) -> logging.Formatter:
    return _encodable_formatter(_BASIC_LOG_FORMAT, _BASIC_DATE_FORMAT, encoding)


_PREFLIGHT_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def install_preflight_handler() -> bool:
    """Install a temporary stderr handler for output before rich logging starts.

    Returns False and does nothing when root already has a handler, so a
    caller's own logging config wins. ``setup_rich_logging`` removes the
    handler this installs; left in place it printed every later line a second
    time, through a stream nobody had checked could encode it.
    """
    root = logging.getLogger()
    if root.handlers:
        return False
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        _encodable_formatter(_PREFLIGHT_LOG_FORMAT, None, _stream_encoding(sys.stderr))
    )
    handler._aiperf_preflight = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    return True


def _remove_preflight_handlers() -> None:
    root = logging.getLogger()
    for handler in root.handlers[:]:
        if getattr(handler, "_aiperf_preflight", False):
            root.removeHandler(handler)


def _create_basic_handler(level: str | int) -> logging.StreamHandler:
    """Create a basic non-rich StreamHandler for non-TTY environments.

    Uses sys.stdout to match CustomRichHandler's _LogConsole() which also defaults to stdout.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(_basic_formatter(_stream_encoding(sys.stdout)))
    return handler


def get_global_log_queue() -> multiprocessing.Queue:
    """Get the global log queue. Will create a new queue if it doesn't exist.

    Thread-safe singleton pattern using double-checked locking.
    """
    global _global_log_queue
    if _global_log_queue is None:
        with _log_queue_lock:
            if _global_log_queue is None:
                _global_log_queue = multiprocessing.Queue(
                    maxsize=Environment.LOGGING.QUEUE_MAXSIZE
                )
    return _global_log_queue


async def cleanup_global_log_queue() -> None:
    """Clean up the global log queue to prevent semaphore leaks.

    This should be called during shutdown to properly close and join the queue,
    which releases the internal semaphores used by multiprocessing.Queue.
    Thread-safe.
    """
    global _global_log_queue
    with _log_queue_lock:
        if _global_log_queue is not None:
            try:
                _global_log_queue.close()
                await asyncio.wait_for(
                    asyncio.to_thread(_global_log_queue.join_thread), timeout=1.0
                )
                _logger.debug("Cleaned up global log queue")
            except Exception as e:
                _logger.debug(f"Error cleaning up log queue: {e}")
            finally:
                from aiperf.common.resource_tracker import unregister_queue_semaphores

                unregister_queue_semaphores(_global_log_queue)
                _global_log_queue = None


def _is_service_in_types(service_id: str, service_types: set[ServiceType]) -> bool:
    """Check if a service is in a set of services."""
    for service_type in service_types:
        # for cases of service_id being "worker_xxxxxx" and service_type being "worker",
        # we want to set the log level to debug
        if (
            service_id == service_type
            or service_id.startswith(f"{service_type}_")
            and service_id
            != f"{service_type}_manager"  # for worker vs worker_manager, etc.
        ):
            return True

        # Check if the provided logger name is the same as the service's class name
        ServiceClass = plugins.get_class(PluginType.SERVICE, service_type)
        if ServiceClass.__name__ == service_id:
            return True
    return False


def setup_child_process_logging(
    log_queue: "multiprocessing.Queue | None" = None,
    service_id: str | None = None,
    run: "BenchmarkRun | None" = None,
) -> None:
    """Set up logging for a child process to send logs to the main process.

    This should be called early in child process initialization.

    Args:
        log_queue: The multiprocessing queue to send logs to. If None, tries to get the global queue.
        service_id: The ID of the service to log under. If None, logs will be under the process name.
        run: BenchmarkRun whose ``cfg.logging.level``, ``cfg.runtime.ui``, and
            ``cfg.artifacts.dir`` drive level/handler/log-folder choices.
    """
    root_logger = logging.getLogger()
    level = ServiceDefaults.LOG_LEVEL.upper()
    ui_type = None
    if run is not None:
        level = run.cfg.logging.level.upper()
        ui_type = run.cfg.runtime.ui

        if service_id:
            # If the service is in the trace or debug services, set the level to trace or debug
            if Environment.DEV.TRACE_SERVICES and _is_service_in_types(
                service_id, Environment.DEV.TRACE_SERVICES
            ):
                level = _TRACE
            elif Environment.DEV.DEBUG_SERVICES and _is_service_in_types(
                service_id, Environment.DEV.DEBUG_SERVICES
            ):
                level = _DEBUG

    # Set the root logger level to ensure logs are passed to handlers
    root_logger.setLevel(level)

    # Remove all existing handlers to avoid duplicate logs
    for existing_handler in root_logger.handlers[:]:
        root_logger.removeHandler(existing_handler)

    if log_queue is not None and ui_type == UIType.DASHBOARD:
        # For dashboard UI, we want to log to the queue, so it can be displayed in the UI
        # log viewer, instead of the console directly.
        queue_handler = MultiProcessLogHandler(log_queue, service_id)
        queue_handler.setLevel(level)
        root_logger.addHandler(queue_handler)
    elif is_tty():
        # For TTY environments, set up custom rich logging to the console
        rich_handler = CustomRichHandler(
            rich_tracebacks=True,
            show_path=False,
            console=_LogConsole(),
            show_time=False,
            show_level=False,
            tracebacks_show_locals=False,
        )
        rich_handler.setLevel(level)
        root_logger.addHandler(rich_handler)
    else:
        # For non-TTY environments, use basic logging without rich formatting
        root_logger.addHandler(_create_basic_handler(level))

    if run is not None:
        file_handler = create_file_handler(
            run.cfg.artifacts.dir / OutputDefaults.LOG_FOLDER, level
        )
        root_logger.addHandler(file_handler)


# TODO: Integrate with the subprocess logging instead of being separate
def setup_rich_logging(run: "BenchmarkRun") -> None:
    """Set up rich logging with appropriate configuration. Falls back to basic logging for non-TTY."""
    # Set logging level for the root logger (affects all loggers)
    level = run.cfg.logging.level.upper()
    logging.root.setLevel(level)
    _remove_preflight_handlers()

    if is_tty():
        console_handler = CustomRichHandler(
            rich_tracebacks=True,
            show_path=False,
            console=_LogConsole(),
            show_time=False,
            show_level=False,
            tracebacks_show_locals=False,
        )
    else:
        console_handler = _create_basic_handler(level)
    logging.root.addHandler(console_handler)

    # Enable file logging for services. UTF-8 explicitly: without an encoding
    # the file opens in the locale's code page, cp1252 on a default Windows
    # box, and on a TTY this file is the one sink narrower than the messages.
    log_folder = run.cfg.artifacts.dir / OutputDefaults.LOG_FOLDER
    logging.root.addHandler(create_file_handler(log_folder, level))

    _logger.debug(lambda: f"Logging initialized with level: {level}")


def create_file_handler(
    log_folder: Path,
    level: str | int,
) -> logging.FileHandler:
    """Configure a file handler for logging."""

    log_folder.mkdir(parents=True, exist_ok=True)
    log_file_path = log_folder / OutputDefaults.LOG_FILE

    file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s.%(msecs)03d - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    return file_handler


class _LogConsole(Console):
    """Console for the log handler.

    Rich's default ``on_broken_pipe`` dup2()s ``/dev/null`` over ``sys.stdout``
    and raises ``SystemExit``, which escapes ``except Exception`` and would let a
    log call end its caller (e.g. skip shutdown cleanup). Raise the original
    ``BrokenPipeError`` instead, so ``CustomRichHandler.emit`` can hand it to
    ``handleError`` like any other stream failure. Later records still reach
    the file handler.
    """

    def on_broken_pipe(self) -> None:
        self.quiet = True
        raise BrokenPipeError(errno.EPIPE, "log stream is closed")


class CustomRichHandler(RichHandler):
    """Custom RichHandler that formats logs with the logger name right-aligned at the end."""

    DEFAULT_WIDTH = 120
    MAX_MESSAGE_LENGTH = 2000

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.highlighter = ReprHighlighter()

    def render(
        self,
        *,
        record: logging.LogRecord,
        traceback: Traceback | None,
        message_renderable: ConsoleRenderable,
    ) -> ConsoleRenderable:
        """Render log for display with file:line at end, using character-level wrapping."""
        timestamp = f"{time.strftime('%H:%M:%S', time.localtime(record.created))}.{int(record.msecs):03d}"
        level_style = _LOG_LEVEL_STYLES.get(record.levelname, "white")
        message = record.getMessage()[: self.MAX_MESSAGE_LENGTH]
        log_suffix = f"({record.filename}:{record.lineno})"

        # Calculate widths
        console_width = self.console.size.width if self.console else self.DEFAULT_WIDTH
        target_width = max(console_width - 2, 40)

        prefix = f"{timestamp} {record.levelname:<8} "
        prefix_len = len(prefix)
        content_width = target_width - prefix_len

        # Combine message and suffix into one string for character-level wrapping
        full_content = f"{message} {log_suffix}"
        suffix_start_pos = (
            len(message) + 1
        )  # Position where suffix starts in full_content

        # Only indent continuation lines on wide consoles (90+)
        indent_continuations = console_width >= 90
        # Continuation lines get full width when not indented
        continuation_width = content_width if indent_continuations else target_width

        # Manual character-level wrapping
        lines = []
        remaining = full_content
        is_first_line = True
        while remaining:
            line_width = content_width if is_first_line else continuation_width
            if len(remaining) <= line_width:
                lines.append(remaining)
                break
            lines.append(remaining[:line_width])
            remaining = remaining[line_width:]
            is_first_line = False

        # Build output with proper styling
        parts = []
        char_pos = 0  # Track position in full_content
        for i, line in enumerate(lines):
            if i > 0:
                parts.append(Text("\n"))
                if indent_continuations:
                    parts.append(Text(" " * prefix_len))
            else:
                parts.append(Text(f"{timestamp} ", style="log.time"))
                parts.append(Text(f"{record.levelname:<8} ", style=level_style))

            line_end_pos = char_pos + len(line)

            # Determine how much of this line is message vs suffix
            if char_pos >= suffix_start_pos:
                # Entire line is suffix
                parts.append(Text(line, style="dim italic"))
            elif line_end_pos <= suffix_start_pos:
                # Entire line is message
                parts.append(self.highlighter(Text(line)))
            else:
                # Line contains both message and suffix
                msg_chars = suffix_start_pos - char_pos
                parts.append(self.highlighter(Text(line[:msg_chars])))
                parts.append(Text(line[msg_chars:], style="dim italic"))

            char_pos = line_end_pos

        formatted_log = Text.assemble(*parts)
        formatted_log.no_wrap = True  # Prevent Rich from re-wrapping

        if traceback:
            return Group(formatted_log, traceback)

        return formatted_log

    def emit(self, record: logging.LogRecord) -> None:
        """Emit with soft_wrap=False to prevent Rich from adding word-based wrapping.

        Per the ``logging.Handler`` contract, a failure to write the record (a
        closed or non-encoding stream) goes to ``handleError`` instead of
        raising into the code that logged.
        """
        try:
            message = self.format(record)
            traceback = None
            if (
                self.rich_tracebacks
                and record.exc_info
                and record.exc_info != (None, None, None)
            ):
                traceback = Traceback.from_exception(*record.exc_info)
            message_renderable = self.render_message(record, message)
            log_renderable = self.render(
                record=record,
                traceback=traceback,
                message_renderable=message_renderable,
            )
            self.console.print(log_renderable, soft_wrap=False)
        except Exception:
            self.handleError(record)


class MultiProcessLogHandler(RichHandler):
    """Custom logging handler that forwards log records to a multiprocessing queue."""

    def __init__(
        self, log_queue: multiprocessing.Queue, service_id: str | None = None
    ) -> None:
        super().__init__()
        self.log_queue = log_queue
        self.service_id = service_id
        self._proc_name = multiprocessing.current_process().name
        self._proc_id = multiprocessing.current_process().pid

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record to the queue."""
        try:
            # Create a serializable log data structure
            log_data = {
                "name": record.name,
                "levelname": record.levelname,
                "levelno": record.levelno,
                "msg": record.getMessage(),
                "created": record.created,
                "filename": record.filename,
                "lineno": record.lineno,
                "process_name": self._proc_name,
                "process_id": self._proc_id,
                "service_id": self.service_id,
            }
            self.log_queue.put_nowait(log_data)
        except queue.Full:
            # Drop logs if queue is full to prevent blocking. Do not log to prevent recursion.
            pass
        except Exception:
            # Do not log to prevent recursion
            pass
