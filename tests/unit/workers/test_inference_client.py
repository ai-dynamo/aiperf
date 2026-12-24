# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import time
import warnings
from base64 import b64encode
from unittest.mock import AsyncMock, MagicMock, patch

import orjson
import pytest
from pytest import param

from aiperf.common.enums import CreditPhase, ModelSelectionStrategy
from aiperf.common.messages import InferenceResultsMessage
from aiperf.common.models.dataset_models import Text, Turn
from aiperf.common.models.model_endpoint_info import (
    EndpointInfo,
    ModelEndpointInfo,
    ModelInfo,
    ModelListInfo,
)
from aiperf.common.models.record_models import RequestInfo, RequestRecord, TextResponse
from aiperf.common.monotonic_clock import process_clock
from aiperf.common.redact import REDACTED_VALUE
from aiperf.endpoints.chat_embeddings import ChatEmbeddingsEndpoint
from aiperf.endpoints.nim_embeddings import NIMEmbeddingsEndpoint
from aiperf.endpoints.openai_embeddings import EmbeddingsEndpoint
from aiperf.plugin.enums import EndpointType, TransportType
from aiperf.workers.inference_client import InferenceClient, detect_transport_from_url
from aiperf.zmq.inference_results_wire import (
    decode_inference_results,
    encode_inference_results,
)


@pytest.fixture
def mock_http_transport_entry():
    """Create a mock transport entry with http/https url_schemes."""
    entry = MagicMock()
    entry.name = TransportType.HTTP.value
    entry.metadata = {"url_schemes": ["http", "https"]}
    return entry


class TestDetectTransportFromUrl:
    """Tests for detect_transport_from_url function."""

    @pytest.fixture(autouse=True)
    def mock_transport_entries(self, mock_http_transport_entry):
        """Mock plugins.list_entries to return http transport with url_schemes."""
        with patch(
            "aiperf.workers.inference_client.plugins.list_entries",
            return_value=[mock_http_transport_entry],
        ):
            yield

    @pytest.mark.parametrize(
        "url,expected_transport",
        [
            param("http://api.example.com:8000", TransportType.HTTP.value, id="http_with_port"),
            param("https://api.example.com:8443", TransportType.HTTP.value, id="https_with_port"),
            param("http://localhost:8000", TransportType.HTTP.value, id="http_localhost"),
            param("http://127.0.0.1:8000", TransportType.HTTP.value, id="http_localhost_ip"),
            param("http://[::1]:8000", TransportType.HTTP.value, id="http_ipv6"),
            param("http://api.example.com", TransportType.HTTP.value, id="http_no_port"),
            param("https://api.example.com", TransportType.HTTP.value, id="https_no_port"),
            param("http://localhost:8000/api/v1/chat", TransportType.HTTP.value, id="with_path"),
            param("http://api.example.com?model=gpt-4&key=value", TransportType.HTTP.value, id="with_query"),
            param("http://user:password@api.example.com:8000", TransportType.HTTP.value, id="with_credentials"),
            param("http://api.example.com#section", TransportType.HTTP.value, id="with_fragment"),
            param("http://api.example.com/path/with%20spaces", TransportType.HTTP.value, id="with_encoded_spaces"),
            param("https://api.openai.com/v1/chat/completions", TransportType.HTTP.value, id="openai_api"),
        ],
    )  # fmt: skip
    def test_http_https_detection(self, url, expected_transport):
        """Test detection of HTTP/HTTPS URLs with various components."""
        result = detect_transport_from_url(url)
        assert result == expected_transport

    @pytest.mark.parametrize(
        "url",
        [
            param("HTTP://api.example.com", id="uppercase_scheme"),
            param("Http://api.example.com", id="mixed_case_scheme"),
            param("hTTp://api.example.com", id="random_case_scheme"),
        ],
    )
    def test_scheme_case_insensitive(self, url):
        """Test that scheme detection is case-insensitive."""
        assert detect_transport_from_url(url) == TransportType.HTTP.value

    @pytest.mark.parametrize(
        "url",
        [
            param("", id="empty_string"),
            param("http://", id="scheme_only"),
            param("api.example.com:8000", id="no_scheme_with_port"),
            param("api.example.com", id="no_scheme_no_port"),
            param("localhost", id="localhost_no_scheme"),
            param("/path/to/file.sock", id="file_path"),
        ],
    )
    def test_edge_cases_default_to_http_or_raise(self, url):
        """Test edge cases return HTTP or raise ValueError."""
        with contextlib.suppress(ValueError):
            assert detect_transport_from_url(url) == TransportType.HTTP.value

    @pytest.mark.parametrize(
        "url",
        [
            param("unknown://api.example.com", id="unknown_scheme"),
            param("ftp://files.example.com", id="ftp_scheme"),
            param("grpc://localhost:50051", id="grpc_scheme"),
        ],
    )
    def test_unregistered_schemes_raise_error(self, url):
        """Test that unregistered schemes raise ValueError."""
        with pytest.raises(ValueError):
            detect_transport_from_url(url)


class TestInferenceClient:
    """Tests for InferenceClient functionality."""

    @pytest.fixture
    def model_endpoint(self):
        """Create a test ModelEndpointInfo."""
        return ModelEndpointInfo(
            models=ModelListInfo(
                models=[ModelInfo(name="test-model")],
                model_selection_strategy=ModelSelectionStrategy.ROUND_ROBIN,
            ),
            endpoint=EndpointInfo(
                type=EndpointType.CHAT,
                base_url="http://localhost:8000/v1/test",
            ),
        )

    @pytest.fixture
    def inference_client(self, model_endpoint, mock_http_transport_entry):
        """Create an InferenceClient instance."""
        mock_transport = MagicMock()
        mock_endpoint = MagicMock()
        mock_endpoint.get_endpoint_headers.return_value = {}
        mock_endpoint.get_endpoint_params.return_value = {}
        mock_endpoint.format_payload.return_value = {}

        def mock_get_class(protocol, name):
            if protocol == "endpoint":
                return lambda **kwargs: mock_endpoint
            if protocol == "transport":
                return lambda **kwargs: mock_transport
            raise ValueError(f"Unknown protocol: {protocol}")

        with (
            patch(
                "aiperf.workers.inference_client.plugins.get_class",
                side_effect=mock_get_class,
            ),
            patch(
                "aiperf.workers.inference_client.plugins.list_entries",
                return_value=[mock_http_transport_entry],
            ),
        ):
            return InferenceClient(
                model_endpoint=model_endpoint, service_id="test-service-id"
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("endpoint_type", "endpoint_class", "requested", "wire_vector", "expected"),
        [
            param(
                EndpointType.EMBEDDINGS,
                EmbeddingsEndpoint,
                {"embed_dtype": "float16"},
                bytes.fromhex("003c00c1"),
                [1.0, -2.5],
                id="embeddings-float16",
            ),
            param(
                EndpointType.CHAT_EMBEDDINGS,
                ChatEmbeddingsEndpoint,
                {"embed_dtype": "float16", "endianness": "big"},
                bytes.fromhex("3c00c100"),
                [1.0, -2.5],
                id="chat-big-endian",
            ),
            param(
                EndpointType.NIM_EMBEDDINGS,
                NIMEmbeddingsEndpoint,
                {"embedding_type": "ubinary"},
                bytes([1, 255]),
                [1, 255],
                id="nim-packed-unsigned",
            ),
        ],
    )
    @pytest.mark.parametrize("preformatted", [False, True])
    async def test_embedding_decode_uses_format_sent_to_transport(
        self,
        model_endpoint,
        sample_request_info,
        endpoint_type,
        endpoint_class,
        requested,
        wire_vector,
        expected,
        preformatted,
    ) -> None:
        model_endpoint.endpoint.type = endpoint_type
        model_endpoint.transport = TransportType.HTTP
        request_info = sample_request_info.model_copy(
            update={
                "model_endpoint": model_endpoint,
                "turns": [Turn(texts=[Text(contents=["test"])], extra_body=requested)],
            }
        )
        if preformatted:
            request_info.payload_bytes = orjson.dumps({"input": ["test"], **requested})
        response = TextResponse(
            perf_ns=2,
            content_type="application/json",
            text=orjson.dumps(
                {
                    "data": [
                        {
                            "object": "embedding",
                            "embedding": b64encode(wire_vector).decode(),
                        }
                    ],
                }
            ).decode(),
        )
        transport = MagicMock()
        transport.send_request = AsyncMock(
            return_value=RequestRecord(responses=[response])
        )
        with patch(
            "aiperf.workers.inference_client.plugins.get_class",
            side_effect=[endpoint_class, lambda **kwargs: transport],
        ):
            client = InferenceClient(
                model_endpoint=model_endpoint,
                service_id="test-service-id",
                strip_record_payload_bytes=True,
            )

        record = await client.send_request(request_info)
        sent = orjson.loads(transport.send_request.call_args.kwargs["payload"])
        assert all(sent[key] == value for key, value in requested.items())
        assert record.request_info.payload_bytes is None
        parsed, _ = client.endpoint.process_responses(
            record, capture_assistant_turn=False
        )
        assert parsed[0].data.embeddings == [expected]
        downstream = decode_inference_results(
            encode_inference_results(
                InferenceResultsMessage(service_id="test-service-id", record=record)
            )
        ).record
        assert client.endpoint.extract_response_data(downstream)[0].data.embeddings == [
            expected
        ]

    @pytest.mark.asyncio
    async def test_send_request_forwards_transport_boundaries(
        self, inference_client, sample_request_info
    ) -> None:
        started = MagicMock()
        completed = MagicMock()
        inference_client.transport.send_request = AsyncMock(
            return_value=RequestRecord(request_info=sample_request_info)
        )

        await inference_client.send_request(
            sample_request_info,
            transport_start_callback=started,
            transport_eof_callback=completed,
        )

        kwargs = inference_client.transport.send_request.call_args.kwargs
        assert kwargs["transport_start_callback"] is started
        assert kwargs["transport_eof_callback"] is completed

    @pytest.mark.asyncio
    async def test_send_request_sets_endpoint_headers(
        self, inference_client, model_endpoint, sample_request_info
    ):
        """Test that send_request sets endpoint_headers on request_info and redacts after transport."""
        model_endpoint.endpoint.api_key = "test-key"
        model_endpoint.endpoint.headers = [("X-Custom", "value")]

        request_info = sample_request_info

        expected_headers = {
            "Authorization": "Bearer test-key",
            "X-Custom": "value",
        }
        inference_client.endpoint.get_endpoint_headers.return_value = expected_headers

        inference_client.transport.send_request = AsyncMock(
            return_value=RequestRecord(request_info=sample_request_info)
        )

        await inference_client.send_request(request_info)

        # After send_request, sensitive headers are redacted on request_info
        assert "Authorization" in request_info.endpoint_headers
        assert request_info.endpoint_headers["Authorization"] == REDACTED_VALUE
        assert request_info.endpoint_headers["X-Custom"] == "value"

    @pytest.mark.asyncio
    async def test_transport_exception_record_uses_process_clock(
        self, inference_client, sample_request_info, monkeypatch
    ):
        """An error record's wall start comes from the process clock, not a fresh wall read."""
        process_clock()
        # A wall-clock step must not move the error record's exported start.
        monkeypatch.setattr(time, "time_ns", lambda: 0)
        inference_client.transport.send_request = AsyncMock(
            side_effect=RuntimeError("boom")
        )

        record = await inference_client.send_request(sample_request_info)

        assert record.error is not None
        assert record.timestamp_ns == process_clock().wall_ns_at(record.start_perf_ns)

    @pytest.mark.asyncio
    async def test_send_request_sets_endpoint_params(
        self, inference_client, model_endpoint, sample_request_info
    ):
        """Test that send_request sets endpoint_params on request_info."""
        model_endpoint.endpoint.url_params = {"api-version": "v1", "timeout": "30"}

        request_info = sample_request_info

        expected_params = {"api-version": "v1", "timeout": "30"}
        inference_client.endpoint.get_endpoint_params.return_value = expected_params

        inference_client.transport.send_request = AsyncMock(
            return_value=RequestRecord(request_info=sample_request_info)
        )

        await inference_client.send_request(request_info)

        assert request_info.endpoint_params["api-version"] == "v1"
        assert request_info.endpoint_params["timeout"] == "30"

    @pytest.mark.asyncio
    async def test_send_request_calls_transport(
        self,
        inference_client,
        model_endpoint,
        sample_request_info,
        sample_request_record,
    ):
        """Test that send_request delegates to transport."""
        request_info = sample_request_info
        expected_record = sample_request_record

        inference_client.transport.send_request = AsyncMock(
            return_value=expected_record
        )

        record = await inference_client.send_request(request_info)

        inference_client.transport.send_request.assert_called_once()
        call_args = inference_client.transport.send_request.call_args
        assert call_args[0][0] == request_info
        assert record == expected_record

    @pytest.mark.asyncio
    async def test_send_request_sends_raw_payload_without_endpoint_formatting(
        self, inference_client, sample_request_info
    ):
        """Test that raw_payload turns bypass endpoint payload formatting."""
        raw_payload = {
            "messages": [{"role": "user", "content": "exact body"}],
            "temperature": 0.7,
            "vendor_flag": {"preserve": True},
        }
        request_info = sample_request_info
        request_info.turns = [Turn(role="user", raw_payload=raw_payload)]
        expected_record = RequestRecord(request_info=request_info)
        inference_client.endpoint.format_payload.return_value = {"rewritten": True}
        inference_client.transport.send_request = AsyncMock(
            return_value=expected_record
        )

        await inference_client.send_request(request_info)

        inference_client.endpoint.format_payload.assert_not_called()
        call_args = inference_client.transport.send_request.call_args
        # raw_payload bypasses endpoint formatting but is canonicalised to
        # bytes before transport dispatch (so the transport skips its own
        # orjson.dumps and the record carries the exact wire payload).
        assert call_args.kwargs["payload"] == orjson.dumps(raw_payload)

    @pytest.mark.parametrize(
        "pre_encoded,expected",
        [
            param(False, 2, id="formatted"),
            param(True, None, id="pre_encoded"),
        ],
    )  # fmt: skip
    @pytest.mark.asyncio
    async def test_send_request_counts_sequences(
        self, inference_client, sample_request_info, pre_encoded, expected
    ):
        """Formatted payloads are counted before dispatch, at no decode cost."""
        payload = {"prompt": ["a", "b"]}
        inference_client.endpoint.format_payload.return_value = payload
        if pre_encoded:
            sample_request_info.payload_bytes = orjson.dumps(payload)
        inference_client.transport.send_request = AsyncMock(
            return_value=RequestRecord(request_info=sample_request_info)
        )

        await inference_client.send_request(sample_request_info)

        assert sample_request_info.num_choices == expected

    @pytest.mark.asyncio
    async def test_send_request_sends_empty_raw_payload_without_formatting(
        self, inference_client, sample_request_info
    ):
        """Test that an empty raw_payload is still a verbatim payload."""
        raw_payload = {}
        request_info = sample_request_info
        request_info.turns = [Turn(role="user", raw_payload=raw_payload)]
        expected_record = RequestRecord(request_info=request_info)
        inference_client.endpoint.format_payload.return_value = {"rewritten": True}
        inference_client.transport.send_request = AsyncMock(
            return_value=expected_record
        )

        await inference_client.send_request(request_info)

        inference_client.endpoint.format_payload.assert_not_called()
        call_args = inference_client.transport.send_request.call_args
        assert call_args.kwargs["payload"] == orjson.dumps(raw_payload)

    @pytest.mark.asyncio
    async def test_send_request_preserves_raw_payload_formatter_conflicts(
        self, inference_client, sample_request_info
    ):
        """Test raw_payload top-level fields are not overwritten by endpoint defaults."""
        raw_payload = {
            "messages": [{"role": "user", "content": "authored"}],
            "model": "payload-model",
            "stream": True,
            "max_tokens": 17,
            "temperature": 0.01,
            "tools": [{"type": "function", "function": {"name": "do_it"}}],
        }
        request_info = sample_request_info
        request_info.turns = [Turn(role="user", raw_payload=raw_payload)]
        expected_record = RequestRecord(request_info=request_info)
        inference_client.endpoint.format_payload.return_value = {
            "model": "endpoint-model",
            "stream": False,
            "messages": [{"role": "user", "content": "rewritten"}],
        }
        inference_client.transport.send_request = AsyncMock(
            return_value=expected_record
        )

        await inference_client.send_request(request_info)

        call_args = inference_client.transport.send_request.call_args
        # Verbatim raw_payload, canonicalised to bytes (no endpoint-default
        # overwrites of the authored top-level fields).
        assert call_args.kwargs["payload"] == orjson.dumps(raw_payload)
        sent = orjson.loads(call_args.kwargs["payload"])
        assert sent["model"] == "payload-model"
        assert sent["stream"] is True
        assert sent["messages"][0]["content"] == "authored"

    @pytest.mark.asyncio
    async def test_send_request_formats_when_only_earlier_turn_has_raw_payload(
        self, inference_client, sample_request_info
    ):
        """Test raw_payload passthrough is scoped to the current turn."""
        request_info = sample_request_info
        request_info.turns = [
            Turn(
                role="user",
                raw_payload={"messages": [{"role": "user", "content": "old"}]},
            ),
            Turn(role="user", texts=[Text(contents=["current"])]),
        ]
        expected_payload = {"messages": [{"role": "user", "content": "current"}]}
        expected_record = RequestRecord(request_info=request_info)
        inference_client.endpoint.format_payload.return_value = expected_payload
        inference_client.transport.send_request = AsyncMock(
            return_value=expected_record
        )

        await inference_client.send_request(request_info)

        inference_client.endpoint.format_payload.assert_called_once_with(request_info)
        call_args = inference_client.transport.send_request.call_args
        assert call_args.kwargs["payload"] == orjson.dumps(expected_payload)

    @pytest.mark.asyncio
    async def test_send_request_raises_on_empty_turns(self, inference_client):
        """Test that send_request raises ValueError when turns is empty."""
        request_info = RequestInfo(
            model_endpoint=inference_client.model_endpoint,
            turns=[],
            turn_index=0,
            credit_num=42,
            credit_phase=CreditPhase.PROFILING,
            x_request_id="test-id",
            x_correlation_id="test-corr",
            conversation_id="test-conv",
        )

        with pytest.raises(ValueError, match="no turns"):
            await inference_client.send_request(request_info)

    def test_enrich_request_record_uses_last_turn_model(self, inference_client):
        """Test _enrich_request_record uses turns[-1] not turns[turn_index].

        In MESSAGE_ARRAY_WITH_RESPONSES mode, turn_list has only 1 element
        but turn_index reflects the actual conversation position (e.g. 3).
        Using turns[turn_index] would raise IndexError.
        """
        turn = Turn(
            texts=[Text(contents=["standalone turn"])],
            role="user",
            model="standalone-model",
        )
        request_info = RequestInfo(
            model_endpoint=inference_client.model_endpoint,
            turns=[turn],
            turn_index=3,
            credit_num=0,
            credit_phase=CreditPhase.PROFILING,
            x_request_id="test-id",
            x_correlation_id="test-corr",
            conversation_id="test-conv",
        )
        record = RequestRecord(
            request_info=request_info,
            start_perf_ns=1000,
            timestamp_ns=1000,
            end_perf_ns=2000,
        )

        result = inference_client._finalize_request_record(
            record=record, request_info=request_info
        )

        assert result.model_name == "standalone-model"

    def test_finalize_request_record_hoists_per_turn_scalars(self, inference_client):
        """max_tokens / audio_duration_seconds / scheduled_send_ms must be
        hoisted from the turns onto the RecordContext so record metrics can
        read them off the record after the downcast strips ``turns``.
        """
        turn = Turn(
            texts=[Text(contents=["hoisted turn"])],
            role="user",
            max_tokens=128,
            audio_duration_seconds=12.5,
            timestamp=42.5,
        )
        request_info = RequestInfo(
            model_endpoint=inference_client.model_endpoint,
            turns=[turn],
            turn_index=0,
            credit_num=0,
            credit_phase=CreditPhase.PROFILING,
            x_request_id="test-id",
            x_correlation_id="test-corr",
            conversation_id="test-conv",
        )
        record = RequestRecord(
            request_info=request_info,
            start_perf_ns=1000,
            timestamp_ns=1000,
            end_perf_ns=2000,
        )

        result = inference_client._finalize_request_record(
            record=record, request_info=request_info
        )

        assert result.request_info.max_tokens == 128
        assert result.request_info.audio_duration_seconds == 12.5
        assert result.request_info.scheduled_send_ms == 42.5
        assert "turns" not in result.request_info.model_dump()

    def test_finalize_request_record_uses_last_turn_audio_duration_seconds(
        self, inference_client
    ):
        """audio_duration_seconds must be hoisted from the dispatched (last) turn."""
        first_turn = Turn(
            texts=[Text(contents=["first turn"])],
            role="user",
            audio_duration_seconds=10.0,
        )
        second_turn = Turn(
            texts=[Text(contents=["second turn"])],
            role="user",
            audio_duration_seconds=25.0,
        )
        request_info = RequestInfo(
            model_endpoint=inference_client.model_endpoint,
            turns=[first_turn, second_turn],
            turn_index=1,
            credit_num=0,
            credit_phase=CreditPhase.PROFILING,
            x_request_id="test-id",
            x_correlation_id="test-corr",
            conversation_id="test-conv",
        )
        record = RequestRecord(
            request_info=request_info,
            start_perf_ns=1000,
            timestamp_ns=1000,
            end_perf_ns=2000,
        )

        result = inference_client._finalize_request_record(
            record=record, request_info=request_info
        )

        assert result.request_info.audio_duration_seconds == 25.0

    @pytest.mark.parametrize(
        "strip,expected_payload_bytes",
        [
            param(True, None, id="strip_enabled_drops_payload_bytes"),
            param(False, b'{"model": "test-model"}', id="strip_disabled_retains_payload_bytes"),
        ],
    )  # fmt: skip
    def test_finalize_request_record_payload_bytes_retention(
        self, inference_client, strip, expected_payload_bytes
    ):
        """With strip_record_payload_bytes enabled the canonical payload bytes
        are dropped from the RecordContext after dispatch (memory optimization
        resolved by the worker's payload-retention auto-detection); disabled
        leaves them intact for downstream consumers.
        """
        assert inference_client.strip_record_payload_bytes is False
        inference_client.strip_record_payload_bytes = strip
        request_info = RequestInfo(
            model_endpoint=inference_client.model_endpoint,
            turns=[Turn(texts=[Text(contents=["payload turn"])], role="user")],
            turn_index=0,
            credit_num=0,
            credit_phase=CreditPhase.PROFILING,
            x_request_id="test-id",
            x_correlation_id="test-corr",
            conversation_id="test-conv",
            payload_bytes=b'{"model": "test-model"}',
        )
        record = RequestRecord(
            request_info=request_info,
            start_perf_ns=1000,
            timestamp_ns=1000,
            end_perf_ns=2000,
        )

        result = inference_client._finalize_request_record(
            record=record, request_info=request_info
        )

        assert result.request_info.payload_bytes == expected_payload_bytes

    def test_finalize_request_record_strips_without_decoding(
        self, inference_client, sample_request_info
    ):
        """Stripping keeps the worker-provided count and never decodes bytes."""
        inference_client.strip_record_payload_bytes = True
        sample_request_info.payload_bytes = b'{"prompt": ["a", "b"]}'
        sample_request_info.num_choices = 2
        record = RequestRecord(request_info=sample_request_info)

        with patch(
            "aiperf.workers.inference_client.orjson.loads",
            side_effect=AssertionError("decoded"),
        ):
            result = inference_client._finalize_request_record(
                record=record, request_info=sample_request_info
            )

        assert result.request_info.payload_bytes is None
        assert result.request_info.num_choices == 2

    @pytest.mark.parametrize(
        "base_url",
        [
            param("http://127.0.0.1:8000", id="explicit-http"),
            param("https://api.example.com", id="explicit-https"),
        ],
    )  # fmt: skip
    def test_auto_detected_transport_serializes_without_pydantic_warning(
        self, base_url, mock_http_transport_entry
    ):
        """InferenceClient must set transport as a TransportType enum, not a bare str.

        Assigning the raw plugin name string post-validation triggers
        PydanticSerializationUnexpectedValue at model_dump() time because the
        field is typed TransportType | None but holds a plain str.
        """
        model_endpoint = ModelEndpointInfo(
            models=ModelListInfo(
                models=[ModelInfo(name="test-model")],
                model_selection_strategy=ModelSelectionStrategy.ROUND_ROBIN,
            ),
            endpoint=EndpointInfo(
                type=EndpointType.CHAT,
                base_urls=[base_url],
            ),
        )

        def mock_get_class(protocol, name):
            return MagicMock()

        with (
            patch(
                "aiperf.workers.inference_client.plugins.get_class",
                side_effect=mock_get_class,
            ),
            patch(
                "aiperf.workers.inference_client.plugins.list_entries",
                return_value=[mock_http_transport_entry],
            ),
        ):
            InferenceClient(model_endpoint=model_endpoint, service_id="test-svc")

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            model_endpoint.model_dump()

        pydantic_warnings = [
            w
            for w in captured
            if "PydanticSerializationUnexpectedValue" in str(w.message)
        ]
        assert not pydantic_warnings, (
            f"Unexpected Pydantic serialization warnings for {base_url!r}: {pydantic_warnings}"
        )
