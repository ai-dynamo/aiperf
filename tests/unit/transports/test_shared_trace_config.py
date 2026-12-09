# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Requests on one client share its TraceConfig and keep their own trace state."""

from unittest.mock import Mock, patch

import pytest

from aiperf.transports.aiohttp_client import AioHttpClient
from tests.unit.transports.conftest import (
    assert_successful_request_record,
    setup_mock_session,
)


@pytest.mark.asyncio
async def test_requests_share_one_trace_config_with_per_request_state(
    aiohttp_client: AioHttpClient, mock_aiohttp_response: Mock
) -> None:
    with patch("aiohttp.ClientSession") as mock_session_class:
        mock_session = setup_mock_session(
            mock_session_class, mock_aiohttp_response, ["request"]
        )
        for _ in range(2):
            record = await aiohttp_client.post_request("http://test.com", b"{}", {})
            assert_successful_request_record(record)

    configs = [c.kwargs["trace_configs"] for c in mock_session_class.call_args_list]
    assert len(configs) == 2
    assert configs[0] == configs[1]
    assert len(configs[0]) == 1 and configs[0][0] is configs[1][0]

    contexts = [
        c.kwargs["trace_request_ctx"] for c in mock_session.request.call_args_list
    ]
    assert len(contexts) == 2
    assert contexts[0] is not contexts[1]
