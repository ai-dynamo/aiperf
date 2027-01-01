# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real localhost HTTP regression for failed non-streaming Responses objects."""

from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from aiperf.common.models import Text, Turn
from aiperf.endpoints.openai_responses import ResponsesEndpoint
from aiperf.plugin.enums import EndpointType
from aiperf.transports.aiohttp_transport import AioHttpTransport
from aiperf.workers.inference_client import InferenceClient
from tests.unit.endpoints.conftest import create_model_endpoint, create_request_info


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,error,expected_error",
    [
        pytest.param("completed", None, None, id="completed"),
        pytest.param("incomplete", None, None, id="output-limit"),
        pytest.param(
            "failed",
            {"code": "server_error", "message": "Generation failed"},
            "Generation failed",
            id="failed",
        ),
        pytest.param("failed", None, "Response failed", id="failed-without-detail"),
    ],
)
async def test_nonstream_responses_terminal_status(
    setup_inference_parser, status, error, expected_error
) -> None:
    body = {
        "id": "resp_test",
        "object": "response",
        "status": status,
        "error": error,
        "incomplete_details": {"reason": "max_output_tokens"}
        if status == "incomplete"
        else None,
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "incomplete" if status == "failed" else "completed",
                "content": [
                    {"type": "output_text", "text": "partial answer", "annotations": []}
                ],
            }
        ],
        "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
    }

    async def handler(request: web.Request) -> web.Response:
        wire = await request.json()
        assert wire["stream"] is False
        return web.json_response(body)

    app = web.Application()
    app.router.add_post("/v1/responses", handler)
    async with TestServer(app) as server:
        me = create_model_endpoint(EndpointType.RESPONSES, streaming=False)
        me.endpoint.base_urls = [str(server.make_url("")).rstrip("/")]
        # The unit suite replaces the HTTP plugin with FakeTransport globally.
        # Use the real endpoint and transport for the localhost request.
        with patch(
            "aiperf.workers.inference_client.plugins.get_class",
            side_effect=[ResponsesEndpoint, AioHttpTransport],
        ):
            client = InferenceClient(model_endpoint=me, service_id="probe")
        await client.initialize_and_start()
        try:
            info = create_request_info(
                model_endpoint=me,
                turns=[
                    Turn(
                        texts=[Text(contents=["Hello world"])],
                        model=me.primary_model_name,
                    )
                ],
            )
            record = await client.send_request(info)
        finally:
            await client.stop()

    assert record.status == 200
    assert record.responses[0].get_json() == body
    assert record.has_error is (expected_error is not None)
    if expected_error is not None:
        assert record.error.message == expected_error
        assert record.error.code == 502
    setup_inference_parser.endpoint = ResponsesEndpoint(me)
    parsed = await setup_inference_parser.parse_request_record(record)
    assert parsed.has_error is (expected_error is not None)
    assert parsed.token_counts.output == (None if expected_error is not None else 2)
