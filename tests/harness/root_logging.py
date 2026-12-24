# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolate the root logger's handlers from code that replaces them."""

import contextlib
import logging
from collections.abc import Iterator


@contextlib.contextmanager
def isolated_root_logging() -> Iterator[None]:
    """Detach the root handlers (including pytest's) while the code under test replaces them.

    Logging setup functions such as the plot ones close every attached root
    handler. Use this inside the test body, where pytest's call-phase handlers
    are attached, so that those handlers and pytest's log-file handler survive.
    Handlers added inside the block are closed on exit.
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
