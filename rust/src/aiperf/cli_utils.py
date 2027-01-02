# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared formatting helpers for the Python utility command modules."""

from __future__ import annotations

import sys
from contextlib import AbstractContextManager

from rich.align import AlignMethod
from rich.console import Console, RenderableType
from rich.markup import escape
from rich.panel import Panel
from rich.style import StyleType

console = Console(stderr=True)


def raise_startup_error_and_exit(
    message: RenderableType,
    *,
    text_color: StyleType | None = None,
    title: str = "Error",
    exit_code: int = 1,
    border_style: str = "bold red",
    title_align: AlignMethod = "left",
) -> None:
    """Render an error panel and terminate with the requested exit code."""
    if isinstance(message, str):
        message = f"[{text_color}]{message}[/{text_color}]" if text_color else message
    console.print(
        Panel(
            renderable=message,
            title=title,
            title_align=title_align,
            border_style=border_style,
        )
    )
    console.file.flush()
    sys.exit(exit_code)


class exit_on_error(AbstractContextManager[None]):
    """Render caught user-facing errors consistently before exiting."""

    def __init__(
        self,
        *exceptions: type[BaseException],
        message: RenderableType = "{e}",
        text_color: StyleType | None = None,
        title: str = "Error",
        exit_code: int = 1,
        show_traceback: bool = True,
        quiet_for: tuple[type[BaseException], ...] = (),
    ) -> None:
        self.message = message
        self.text_color = text_color
        self.title = title
        self.exit_code = exit_code
        self.exceptions = exceptions
        self.show_traceback = show_traceback
        self.quiet_for = quiet_for

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is None:
            return None
        if (
            not self.exceptions
            and not isinstance(exc_value, (SystemExit, KeyboardInterrupt))
        ) or issubclass(exc_type, self.exceptions):
            if self.show_traceback and not (
                self.quiet_for and issubclass(exc_type, self.quiet_for)
            ):
                console.print_exception(
                    show_locals=False,
                    max_frames=10,
                    word_wrap=True,
                    width=console.width,
                )
                console.file.flush()
            message = (
                self.message.format(e=escape(str(exc_value)))
                if isinstance(self.message, str)
                else self.message
            )
            raise_startup_error_and_exit(
                message,
                text_color=self.text_color,
                title=self.title,
                exit_code=self.exit_code,
            )
        return None
