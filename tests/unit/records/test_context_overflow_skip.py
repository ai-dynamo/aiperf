# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which context-overflow records are skipped rather than reported as errors."""

from unittest.mock import MagicMock

import pytest
from pytest import param

from aiperf.records.record_processor_service import is_context_overflow_skip


def _record(*, context_overflow: bool, turn_index: int) -> MagicMock:
    return MagicMock(
        context_overflow=context_overflow,
        request_info=MagicMock(turn_index=turn_index),
    )


@pytest.mark.parametrize(
    "context_overflow,turn_index,agentic_replay,expected",
    [
        param(True, 1, False, True, id="later_turn_overflow_skipped"),
        param(True, 0, False, False, id="first_turn_overflow_stays_error"),
        param(True, 0, True, True, id="agentic_first_turn_overflow_skipped"),
        param(False, 1, False, False, id="no_overflow"),
        param(False, 1, True, False, id="agentic_no_overflow"),
    ],
)  # fmt: skip
def test_is_context_overflow_skip(
    context_overflow: bool, turn_index: int, agentic_replay: bool, expected: bool
) -> None:
    record = _record(context_overflow=context_overflow, turn_index=turn_index)

    assert is_context_overflow_skip(record, agentic_replay=agentic_replay) is expected
