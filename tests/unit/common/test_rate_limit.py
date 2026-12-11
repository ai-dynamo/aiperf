# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HTTP 429 retry rules: the server's delay, what counts as a 429, and the backoff."""

from __future__ import annotations

import email.utils
import math
import time
from unittest.mock import patch

import pytest
from multidict import CIMultiDict, CIMultiDictProxy

from aiperf.common.models import ErrorDetails, RequestRecord
from aiperf.common.rate_limit import (
    RateLimitRetryPolicy,
    is_rate_limited,
    parse_retry_after,
)

_POLICY = RateLimitRetryPolicy(
    max_retries=3, initial_backoff=0.5, max_backoff=8.0, max_retry_after=120.0
)


def _headers(**values: str) -> CIMultiDictProxy[str]:
    return CIMultiDictProxy(
        CIMultiDict({k.replace("_", "-"): v for k, v in values.items()})
    )


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (_headers(retry_after_ms="1500"), 1.5),
        (_headers(Retry_After="3"), 3.0),
        (_headers(retry_after="2.5"), 2.5),
        # milliseconds win over seconds, as in the OpenAI SDK
        (_headers(retry_after_ms="250", retry_after="9"), 0.25),
        # a malformed retry-after-ms falls through to Retry-After
        (_headers(retry_after_ms="soon", retry_after="4"), 4.0),
        (_headers(retry_after="soon"), None),
        (_headers(), None),
    ],
)
def test_parse_retry_after(headers, expected):
    assert parse_retry_after(headers) == expected


def test_parse_retry_after_http_date():
    when = email.utils.formatdate(time.time() + 30, usegmt=True)

    delay = parse_retry_after(_headers(retry_after=when))

    assert delay is not None and 28 <= delay <= 31


def test_parse_retry_after_out_of_range_date_is_no_delay():
    # Parses as a date but cannot be converted; must not replace the 429 with an exception.
    assert (
        parse_retry_after(_headers(retry_after="Thu, 01 Jan 10000 00:00:00 GMT"))
        is None
    )


@pytest.mark.parametrize(
    ("status", "error_code", "expected"),
    [
        (429, 429, True),  # complete 429 response
        (None, 429, False),  # video job: a throttled poll or download, not this request
        (429, None, False),  # 429 whose body read failed: connection state unknown
        (503, 503, False),
    ],
)  # fmt: skip
def test_is_rate_limited(status, error_code, expected):
    error = ErrorDetails(code=error_code, message="x")

    assert is_rate_limited(RequestRecord(status=status, error=error)) is expected


@pytest.mark.parametrize(
    ("retry_after", "expected"),
    [
        (3.0, 3.0),  # server-directed delay is honored
        (120.0, 120.0),  # at the limit
        (0.0, 0.5),  # not a positive delay: backoff
        (-4.0, 0.5),  # HTTP date in the past: backoff
        (120.5, None),  # past the limit: the 429 is recorded
        (math.inf, None),
        (math.nan, None),
    ],
)  # fmt: skip
def test_delay_follows_the_server_within_the_limit(retry_after, expected):
    with patch("aiperf.common.rate_limit.random.random", return_value=0.0):
        assert _POLICY.delay(retries=0, retry_after=retry_after) == expected


def test_backoff_doubles_up_to_the_cap_with_jitter_taken_off():
    with patch("aiperf.common.rate_limit.random.random", return_value=1.0):
        delays = [_POLICY.delay(retries=n, retry_after=None) for n in range(6)]

    # 0.5 x 2^n capped at 8 s, each reduced by the full 25% jitter.
    assert delays == [0.375, 0.75, 1.5, 3.0, 6.0, 6.0]
