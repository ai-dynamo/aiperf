# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import MagicMock

import pytest
from pytest import param

from aiperf.common import glibc_malloc


@pytest.mark.parametrize(
    "released, expected",
    [
        param(1, True, id="memory_released"),
        param(0, False, id="nothing_to_release"),
    ],
)  # fmt: skip
def test_trim_heap_calls_malloc_trim(
    monkeypatch, released: int, expected: bool
) -> None:
    libc = MagicMock()
    libc.malloc_trim.return_value = released
    monkeypatch.setattr(glibc_malloc, "_libc", lambda: libc)

    assert glibc_malloc.trim_heap() is expected
    libc.malloc_trim.assert_called_once_with(0)


def test_trim_heap_noops_when_not_linux(monkeypatch) -> None:
    monkeypatch.setattr(glibc_malloc, "IS_LINUX", False)
    cdll = MagicMock()
    monkeypatch.setattr(glibc_malloc.ctypes, "CDLL", cdll)

    assert glibc_malloc.trim_heap() is False
    cdll.assert_not_called()


def test_trim_heap_noops_without_glibc(monkeypatch) -> None:
    monkeypatch.setattr(glibc_malloc, "IS_LINUX", True)
    monkeypatch.setattr(glibc_malloc.ctypes, "CDLL", MagicMock(side_effect=OSError))

    assert glibc_malloc.trim_heap() is False
