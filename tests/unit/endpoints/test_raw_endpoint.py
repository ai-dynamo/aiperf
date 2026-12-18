# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from pytest import param

from aiperf.common.models import (
    AwsEventStreamMessage,
    BaseResponseData,
    EmbeddingResponseData,
    RankingsResponseData,
    SSEMessage,
    TextResponse,
    TextResponseData,
    Turn,
)
from aiperf.endpoints.raw_endpoint import RawEndpoint
from aiperf.plugin.enums import EndpointType
from tests.unit.endpoints.conftest import (
    create_endpoint_with_mock_transport,
    create_model_endpoint,
    create_request_info,
)


@pytest.fixture
def raw_endpoint() -> RawEndpoint:
    ep_info = create_model_endpoint(EndpointType.RAW)
    return create_endpoint_with_mock_transport(RawEndpoint, ep_info)


class TestRawEndpointFormatPayload:
    def test_returns_raw_payload_from_last_turn(self, raw_endpoint):
        payload = {
            "messages": [{"role": "user", "content": "hi"}],
            "model": "Qwen/Qwen3-0.6B",
            "max_tokens": 16,
        }
        turn = Turn(role="user", raw_payload=payload)
        ep_info = create_model_endpoint(EndpointType.RAW)
        request_info = create_request_info(model_endpoint=ep_info, turns=[turn])
        assert raw_endpoint.format_payload(request_info) == payload

    def test_no_raw_payload_raises(self, raw_endpoint):
        turn = Turn(role="user")
        ep_info = create_model_endpoint(EndpointType.RAW)
        request_info = create_request_info(model_endpoint=ep_info, turns=[turn])
        with pytest.raises(NotImplementedError) as exc_info:
            raw_endpoint.format_payload(request_info)
        assert "raw_payload" in str(exc_info.value)

    def test_no_turns_raises(self, raw_endpoint):
        ep_info = create_model_endpoint(EndpointType.RAW)
        request_info = create_request_info(model_endpoint=ep_info, turns=[])
        with pytest.raises(NotImplementedError):
            raw_endpoint.format_payload(request_info)


class TestRawEndpointParseResponse:
    @pytest.mark.parametrize(
        "text, expected",
        [
            param(
                '[{"index": 0, "score": 0.98}]',
                RankingsResponseData(rankings=[{"index": 0, "score": 0.98}]),
                id="list_of_dict_rankings",
            ),
            param(
                "[0.1, 0.2, 0.3]",
                EmbeddingResponseData(embeddings=[[0.1, 0.2, 0.3]]),
                id="list_of_float_embedding",
            ),
            param(
                "[[0.1, 0.2], [0.3, 0.4]]",
                EmbeddingResponseData(embeddings=[[0.1, 0.2], [0.3, 0.4]]),
                id="list_of_list_float_batch_embeddings",
            ),
        ],
    )  # fmt: skip
    def test_top_level_json_array_is_parsed(
        self,
        raw_endpoint: RawEndpoint,
        text: str,
        expected: BaseResponseData,
    ) -> None:
        """A top-level JSON array (e.g. a reranker response) must not crash."""
        response = TextResponse(perf_ns=1, text=text)
        parsed = raw_endpoint.parse_response(response)
        assert parsed is not None
        assert parsed.data == expected

    @pytest.mark.parametrize(
        "response",
        [
            param(SSEMessage.parse("data: [DONE]", perf_ns=1), id="sse"),
            param(
                AwsEventStreamMessage(
                    perf_ns=1, line="[DONE]", raw_line=b"data: [DONE]"
                ),
                id="aws_eventstream",
            ),
        ],
    )  # fmt: skip
    def test_parse_response_stream_done_terminator_returns_none(
        self, raw_endpoint: RawEndpoint, response: SSEMessage | AwsEventStreamMessage
    ) -> None:
        """The ``[DONE]`` terminator of a stream is not generated text."""
        assert raw_endpoint.parse_response(response) is None

    @pytest.mark.parametrize(
        "response",
        [
            param(SSEMessage.parse("data: Hello", perf_ns=1), id="sse"),
            param(
                AwsEventStreamMessage(perf_ns=1, line="Hello", raw_line=b"Hello"),
                id="aws_eventstream",
            ),
        ],
    )  # fmt: skip
    def test_parse_response_stream_plain_text_falls_back_to_text(
        self, raw_endpoint: RawEndpoint, response: SSEMessage | AwsEventStreamMessage
    ) -> None:
        """Other non-JSON stream data is still returned as text."""
        parsed = raw_endpoint.parse_response(response)
        assert parsed is not None
        assert parsed.data == TextResponseData(text="Hello")

    def test_parse_response_non_sse_done_text_is_kept(
        self, raw_endpoint: RawEndpoint
    ) -> None:
        """A non-streaming body that reads ``[DONE]`` is content, not a terminator."""
        response = TextResponse(perf_ns=1, text="[DONE]")
        parsed = raw_endpoint.parse_response(response)
        assert parsed is not None
        assert parsed.data == TextResponseData(text="[DONE]")
