# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ordered worker-process map shared by the source-only checkers.

These checkers are per-file scans: each one reads thousands of small files and
derives a verdict from each independently. That work parallelizes cleanly, and
the parent keeps all aggregation and ordering, so a verdict never depends on
scheduling.

Processes are an execution policy, not part of a check. A forked worker cannot
see module state patched after the fork, so a library caller (the unit tests
call these modules directly) must be able to stay in-process; ``enabled`` is the
command line's decision, set by each tool's ``main``.
"""

from __future__ import annotations

import atexit
import os
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ProcessPoolExecutor
from typing import TypeVar

_T = TypeVar("_T")
_R = TypeVar("_R")

MAX_WORKERS = 64
# Below this many items a pool costs more than it saves: starting the workers
# is the dominant term for a handful of files.
MIN_ITEMS = 4

_IS_WORKER = False
_pool: ProcessPoolExecutor | None = None
_enabled = False


def _mark_worker() -> None:
    global _IS_WORKER
    _IS_WORKER = True


def enable(enabled: bool = True) -> None:
    """Allow process fan-out for this command line."""
    global _enabled
    _enabled = enabled


def worker_count() -> int:
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:  # Windows has no affinity mask.
        available = os.cpu_count() or 1
    return max(1, min(available, MAX_WORKERS))


def _ensure_pool() -> ProcessPoolExecutor | None:
    global _pool
    if _IS_WORKER or not _enabled or worker_count() < 2:
        return None
    if _pool is None:
        try:
            _pool = ProcessPoolExecutor(
                max_workers=worker_count(), initializer=_mark_worker
            )
        except (OSError, RuntimeError):
            return None
    return _pool


def ordered_map(
    function: Callable[[_T], _R],
    items: Iterable[_T],
    *,
    minimum: int = MIN_ITEMS,
) -> list[_R]:
    """Apply ``function`` over ``items`` in order, across processes when it pays."""
    items = list(items)
    pool = _ensure_pool() if len(items) >= minimum else None
    if pool is None:
        return [function(item) for item in items]
    try:
        chunksize = max(1, len(items) // (worker_count() * 8))
        return list(pool.map(function, items, chunksize=chunksize))
    except (OSError, RuntimeError):
        # A sandbox without process support is slow, not wrong: fall back.
        shutdown()
        return [function(item) for item in items]


def submit(function: Callable[..., _R], *args: object) -> Future[_R] | None:
    """Run one call in a worker; None means the caller runs it in-process."""
    pool = _ensure_pool()
    if pool is None:
        return None
    try:
        return pool.submit(function, *args)
    except (OSError, RuntimeError):
        shutdown()
        return None


def shutdown() -> None:
    global _pool
    if _pool is not None:
        _pool.shutdown(wait=False)
        _pool = None


atexit.register(shutdown)
