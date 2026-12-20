# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A 429's retry-after-ms / Retry-After and x-should-retry reach the 429 retry in InferenceClient.

Parsing itself is tested in tests/unit/common/test_rate_limit.py.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from pytest import param

from aiperf.transports.aiohttp_client import AioHttpClient
from tests.unit.transports.conftest import (
    create_mock_error_response,
    setup_mock_session,
)


def _headers(**values: str) -> CIMultiDictProxy[str]:
    return CIMultiDictProxy(
        CIMultiDict({k.replace("_", "-"): v for k, v in values.items()})
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "expected_delay", "expected_refused"),
    [
        param(429, 7.0, True, id="429"),
        param(503, None, False, id="other-status-ignored"),
    ],
)  # fmt: skip
async def test_retry_headers_are_kept_for_429_only(
    aiohttp_client: AioHttpClient,
    status: int,
    expected_delay: float | None,
    expected_refused: bool,
):
    with patch("aiohttp.ClientSession") as mock_session_class:
        response = create_mock_error_response(status, "Busy", "server_overloaded")
        response.headers = _headers(retry_after="7", x_should_retry="false")
        setup_mock_session(mock_session_class, response, ["request"])

        record = await aiohttp_client.post_request("http://test.com", "{}", {})

    assert record.error.code == status
    assert record._retry_after_s == expected_delay
    assert record._retry_refused is expected_refused
