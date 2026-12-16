# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

from tests.harness import fixed_console


def test_fixed_console_legacy_host_keeps_requested_width_and_modern_borders() -> None:
    with patch("rich.console.detect_legacy_windows", return_value=True):
        console = fixed_console(60)

    assert console.width == 60
    assert not console.options.legacy_windows


def test_fixed_console_explicit_legacy_mode_is_respected() -> None:
    with patch("rich.console.detect_legacy_windows", return_value=False):
        console = fixed_console(60, legacy_windows=True)

    assert console.options.legacy_windows
