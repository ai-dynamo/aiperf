# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""glibc malloc helpers for long-lived services. Every call is a no-op off Linux."""

import ctypes

from aiperf.common.constants import IS_LINUX


def _libc() -> ctypes.CDLL | None:
    if not IS_LINUX:
        return None
    try:
        return ctypes.CDLL("libc.so.6")
    except OSError:
        return None


def trim_heap() -> bool:
    """Return freed arena memory to the kernel (``malloc_trim(0)``).

    Returns whether any memory was released. The call releases the GIL, so it
    can run in a thread while the event loop keeps going.
    """
    libc = _libc()
    if libc is None:
        return False
    return bool(libc.malloc_trim(0))
