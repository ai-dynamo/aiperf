# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A 429's retry-after-ms / Retry-After reaches the 429 retry in InferenceClient."""

from __future__ import annotations

import email.utils
import time
from unittest.mock import patch

import pytest
from multidict import CIMultiDict, CIMultiDictProxy

from aiperf.transports.aiohttp_client import AioHttpClient, parse_retry_after
from tests.unit.transports.conftest import (
    create_mock_error_response,
    setup_mock_session,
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


def test_parse_retry_after_out_of_range_date_is_no_delay():
    # Parses as a date but cannot be converted; must not replace the 429 with an exception.
    assert (
        parse_retry_after(_headers(retry_after="Thu, 01 Jan 10000 00:00:00 GMT"))
        is None
    )


def test_parse_retry_after_http_date():
    when = email.utils.formatdate(time.time() + 30, usegmt=True)

    delay = parse_retry_after(_headers(retry_after=when))

    assert delay is not None and 28 <= delay <= 31


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "expected"), [(429, 7.0), (503, None)])
async def test_retry_after_is_kept_for_429_only(
    aiohttp_client: AioHttpClient, status: int, expected: float | None
):
    with patch("aiohttp.ClientSession") as mock_session_class:
        response = create_mock_error_response(status, "Busy", "server_overloaded")
        response.headers = _headers(retry_after="7")
        setup_mock_session(mock_session_class, response, ["request"])

        record = await aiohttp_client.post_request("http://test.com", "{}", {})

    assert record.error.code == status
    assert record._retry_after_s == expected
