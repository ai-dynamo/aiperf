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
from pytest import param

from aiperf.common.models import ErrorDetails, RequestRecord
from aiperf.common.rate_limit import (
    RateLimitRetryPolicy,
    is_rate_limited,
    parse_retry_after,
    server_refuses_retry,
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
        param(_headers(retry_after_ms="1500"), 1.5, id="ms"),
        param(_headers(Retry_After="3"), 3.0, id="seconds-any-case"),
        param(_headers(retry_after="2.5"), 2.5, id="fractional-seconds"),
        # milliseconds win over seconds, as in the OpenAI SDK
        param(_headers(retry_after_ms="250", retry_after="9"), 0.25, id="ms-wins"),
        # a malformed retry-after-ms falls through to Retry-After
        param(_headers(retry_after_ms="soon", retry_after="4"), 4.0, id="bad-ms-falls-through"),
        param(_headers(retry_after="soon"), None, id="unparseable"),
        param(_headers(), None, id="absent"),
    ],
)  # fmt: skip
def test_parse_retry_after(headers, expected):
    assert parse_retry_after(headers) == expected


def test_parse_retry_after_http_date():
    when = email.utils.formatdate(time.time() + 30, usegmt=True)

    delay = parse_retry_after(_headers(retry_after=when))

    assert delay is not None and 28 <= delay <= 31


@pytest.mark.parametrize(
    "date",
    [
        param("Thu, 01 Jan 10000 00:00:00 GMT", id="value-error"),
        param("Thu, 01 Jan 99999999999 00:00:00 GMT", id="overflow-error"),
    ],
)  # fmt: skip
def test_parse_retry_after_out_of_range_date_is_no_delay(date):
    # Parses as a date but cannot be converted; must not replace the 429 with an exception.
    assert parse_retry_after(_headers(retry_after=date)) is None


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        param(_headers(x_should_retry="false"), True, id="false-refuses"),
        param(_headers(x_should_retry="true"), False, id="true"),
        param(_headers(), False, id="absent"),
        # The OpenAI SDK compares the exact string.
        param(_headers(x_should_retry="False"), False, id="exact-match-only"),
    ],
)  # fmt: skip
def test_server_refuses_retry(headers, expected):
    assert server_refuses_retry(headers) is expected


@pytest.mark.parametrize(
    ("status", "error_code", "expected"),
    [
        param(429, 429, True, id="complete-429"),
        # video job: a throttled poll or download, not this request
        param(None, 429, False, id="video-poll-or-download"),
        # 429 whose body read failed: connection state unknown
        param(429, None, False, id="body-read-failed"),
        param(503, 503, False, id="other-status"),
    ],
)  # fmt: skip
def test_is_rate_limited(status, error_code, expected):
    error = ErrorDetails(code=error_code, message="x")

    assert is_rate_limited(RequestRecord(status=status, error=error)) is expected


@pytest.mark.parametrize(
    ("retry_after", "expected"),
    [
        param(3.0, 3.0, id="server-delay-honored"),
        param(120.0, 120.0, id="at-the-limit"),
        param(0.0, 0.5, id="zero-backs-off"),
        param(-4.0, 0.5, id="past-date-backs-off"),
        param(120.5, None, id="past-the-limit-recorded"),
        # Unlike the OpenAI SDK, which ignores these and backs off.
        param(math.inf, None, id="inf-recorded"),
        param(math.nan, None, id="nan-recorded"),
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
