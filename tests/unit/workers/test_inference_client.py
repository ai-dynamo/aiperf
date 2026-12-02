# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import time
import warnings
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import orjson
import pytest
from pytest import param

from aiperf.common.enums import CreditPhase, MemoryMapFormat, ModelSelectionStrategy
from aiperf.common.environment import Environment
from aiperf.common.models.dataset_models import Conversation, Text, Turn
from aiperf.common.models.model_endpoint_info import (
    EndpointInfo,
    ModelEndpointInfo,
    ModelInfo,
    ModelListInfo,
)
from aiperf.common.models.record_models import (
    ParsedResponse,
    RequestInfo,
    RequestRecord,
    TextResponseData,
)
from aiperf.common.monotonic_clock import process_clock
from aiperf.common.redact import REDACTED_VALUE
from aiperf.config.resolution.plan import BenchmarkRun
from aiperf.config.tokenizer import TokenizerConfig
from aiperf.dataset.memory_map_utils import (
    MemoryMapDatasetBackingStore,
    MemoryMapDatasetClient,
    turn_from_payload_turn,
)
from aiperf.endpoints.openai_chat import ChatEndpoint
from aiperf.plugin.enums import EndpointType, PluginType, TransportType
from aiperf.records.inference_result_parser import InferenceResultParser
from aiperf.workers.inference_client import InferenceClient, detect_transport_from_url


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
    def inference_client(
        self, model_endpoint, mock_http_transport_entry, request, monkeypatch
    ):
        """Create an InferenceClient instance."""
        monkeypatch.setattr(
            Environment.ENDPOINT, "REQUEST_ID_FIELD", getattr(request, "param", None)
        )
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

    @pytest.mark.parametrize(
        "endpoint_type", [EndpointType.DECISIONS, EndpointType.SYSTEMONE]
    )
    @pytest.mark.parametrize("request_id_field", ["rid", "model"])
    def test_constructor_rejects_worker_local_body_injection_for_exact_replay(
        self,
        model_endpoint: ModelEndpointInfo,
        monkeypatch: pytest.MonkeyPatch,
        endpoint_type: EndpointType,
        request_id_field: str,
    ) -> None:
        configured = model_endpoint.model_copy(
            update={
                "endpoint": model_endpoint.endpoint.model_copy(
                    update={"type": endpoint_type}
                ),
                "transport": TransportType.HTTP,
            }
        )
        monkeypatch.setattr(Environment.ENDPOINT, "REQUEST_ID_FIELD", request_id_field)
        with patch("aiperf.workers.inference_client.plugins.get_class") as get_class:
            with pytest.raises(ValueError, match="AIPERF_ENDPOINT_REQUEST_ID_FIELD"):
                InferenceClient(model_endpoint=configured, service_id="worker-local")
            get_class.assert_not_called()

    @pytest.mark.parametrize(
        "endpoint_type",
        [EndpointType.DECISIONS, EndpointType.SYSTEMONE, EndpointType.CHAT],
    )
    @pytest.mark.parametrize("strip_payload", [False, True])
    def test_constructor_preserves_required_payload_bytes(
        self,
        model_endpoint: ModelEndpointInfo,
        monkeypatch: pytest.MonkeyPatch,
        endpoint_type: EndpointType,
        strip_payload: bool,
    ) -> None:
        configured = model_endpoint.model_copy(
            update={
                "endpoint": model_endpoint.endpoint.model_copy(
                    update={"type": endpoint_type}
                ),
                "transport": TransportType.HTTP,
            }
        )
        monkeypatch.setattr(Environment.ENDPOINT, "REQUEST_ID_FIELD", None)
        with patch("aiperf.workers.inference_client.plugins.get_class") as get_class:
            if strip_payload and endpoint_type != EndpointType.CHAT:
                with pytest.raises(ValueError, match="requires request payload bytes"):
                    InferenceClient(
                        model_endpoint=configured,
                        service_id="worker-local",
                        strip_record_payload_bytes=True,
                    )
                get_class.assert_not_called()
            else:
                client = InferenceClient(
                    model_endpoint=configured,
                    service_id="worker-local",
                    strip_record_payload_bytes=strip_payload,
                )
                assert client.strip_record_payload_bytes is strip_payload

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

    @pytest.mark.asyncio
    @pytest.mark.parametrize("pre_encoded", [False, True])
    async def test_preformatted_index_preserves_sent_model_through_dispatch(
        self,
        inference_client: InferenceClient,
        sample_request_info: RequestInfo,
        pre_encoded: bool,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        inference_client.model_endpoint.models.models = [
            ModelInfo(name="configured-primary"),
            ModelInfo(name="authored-secondary"),
            ModelInfo(name="sent-model"),
        ]
        inference_client.model_endpoint.endpoint.extra = [("model", "sent-model")]
        inference_client.endpoint = ChatEndpoint(inference_client.model_endpoint)
        sample_request_info.model_endpoint = inference_client.model_endpoint
        sample_request_info.turns = [
            Turn(
                model="authored-secondary",
                raw_messages=[{"role": "user", "content": "actual request"}],
            )
        ]
        sample_request_info.tokenizer_model_name = "configured-primary"
        payload = inference_client.endpoint.format_payload(sample_request_info)
        assert payload["model"] == "sent-model"
        authored_turn = sample_request_info.turns[0].model_copy(
            update={"raw_payload": payload}
        )
        monkeypatch.setattr(Environment.DATASET, "MMAP_BASE_PATH", tmp_path)
        store = MemoryMapDatasetBackingStore(
            benchmark_id="sent_model", format=MemoryMapFormat.PAYLOAD_BYTES
        )
        await store.initialize()
        try:
            await store.add_conversation(
                "session", Conversation(session_id="session", turns=[authored_turn])
            )
            await store.finalize()
            metadata = store.get_client_metadata()
            client = await asyncio.to_thread(
                MemoryMapDatasetClient,
                metadata.data_file_path,
                metadata.index_file_path,
            )
            try:
                entry = client.get_payload_turn("session", 0)
                assert entry is not None
                assert entry.model == "sent-model"
                sample_request_info.turns = [
                    Turn(model=entry.model)
                    if pre_encoded
                    else turn_from_payload_turn(entry)
                ]
                sample_request_info.payload_bytes = (
                    entry.payload_bytes if pre_encoded else None
                )
                inference_client.transport.send_request = AsyncMock(
                    return_value=RequestRecord()
                )
                with patch(
                    "aiperf.workers.inference_client.orjson.loads",
                    side_effect=AssertionError("decoded"),
                ) as decode:
                    record = await inference_client.send_request(sample_request_info)

                decode.assert_not_called()
                assert (
                    inference_client.transport.send_request.call_args.kwargs["payload"]
                    == entry.payload_bytes
                )
                assert record.model_name == "sent-model"
                assert record.request_info.pre_override_model_name is None
                assert authored_turn.model == "authored-secondary"
            finally:
                await asyncio.to_thread(client.close)
        finally:
            await store.stop()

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
    @pytest.mark.parametrize("inference_client", ["model"], indirect=True)
    @pytest.mark.parametrize("pre_encoded", [False, True])
    @pytest.mark.parametrize("strip_payload", [False, True])
    async def test_request_id_model_override_attributes_final_wire_model(
        self,
        inference_client: InferenceClient,
        sample_request_info: RequestInfo,
        pre_encoded: bool,
        strip_payload: bool,
    ) -> None:
        inference_client.model_endpoint.models.models = [
            ModelInfo(name="configured-primary"),
            ModelInfo(name="indexed-secondary"),
        ]
        inference_client.strip_record_payload_bytes = strip_payload
        payload = {
            "model": "indexed-secondary",
            "messages": [{"role": "user", "content": "input"}],
        }
        turn = Turn(
            model="indexed-secondary",
            raw_payload=None if pre_encoded else payload,
            max_tokens=9,
        )
        sample_request_info.turns = [turn]
        sample_request_info.source_kind = "inputs_json"
        sample_request_info.tokenizer_model_name = "configured-primary"
        sample_request_info.x_request_id = "wire-model-alias"
        original_bytes = orjson.dumps(payload)
        sample_request_info.payload_bytes = original_bytes if pre_encoded else None
        inference_client.transport.send_request = AsyncMock(
            return_value=RequestRecord()
        )

        with patch(
            "aiperf.workers.inference_client.orjson.loads", wraps=orjson.loads
        ) as decode:
            record = await inference_client.send_request(sample_request_info)

        expected_bytes = orjson.dumps({**payload, "model": "wire-model-alias"})
        assert decode.call_count == int(pre_encoded)
        assert (
            inference_client.transport.send_request.call_args.kwargs["payload"]
            == expected_bytes
        )
        assert record.model_name == "wire-model-alias"
        assert record.request_info.pre_override_model_name == "indexed-secondary"
        assert record.request_info.source_kind == "inputs_json"
        assert record.request_info.tokenizer_model_name == "configured-primary"
        assert record.request_info.max_tokens == 9
        assert record.request_info.payload_bytes == (
            None if strip_payload else expected_bytes
        )
        assert turn.model == "indexed-secondary"
        assert payload["model"] == "indexed-secondary"
        assert original_bytes == orjson.dumps(payload)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("inference_client", ["model"], indirect=True)
    @pytest.mark.parametrize("payload", [b"not json", b"[]", b"null"])
    async def test_request_id_model_override_preserves_non_object_bytes_attribution(
        self,
        inference_client: InferenceClient,
        sample_request_info: RequestInfo,
        payload: bytes,
    ) -> None:
        sample_request_info.turns = [Turn(model="indexed-secondary")]
        sample_request_info.payload_bytes = payload
        inference_client.transport.send_request = AsyncMock(
            return_value=RequestRecord()
        )

        record = await inference_client.send_request(sample_request_info)

        assert record.error is None
        assert record.model_name == "indexed-secondary"
        assert record.request_info.pre_override_model_name is None
        assert (
            inference_client.transport.send_request.call_args.kwargs["payload"]
            is payload
        )
        assert record.request_info.payload_bytes is payload

    @pytest.mark.asyncio
    @pytest.mark.parametrize("inference_client", ["model"], indirect=True)
    @pytest.mark.parametrize("second_dispatch", ["nonobject", "headers", "encoding"])
    async def test_request_id_model_override_does_not_leak_across_dispatches(
        self,
        inference_client: InferenceClient,
        sample_request_info: RequestInfo,
        second_dispatch: str,
    ) -> None:
        sample_request_info.turns = [
            Turn(model="indexed-secondary", raw_payload={"model": "formatted-first"})
        ]
        inference_client.transport.send_request = AsyncMock(
            side_effect=lambda *_, **__: RequestRecord()
        )
        first = await inference_client.send_request(sample_request_info)
        assert first.model_name == sample_request_info.x_request_id
        assert first.request_info.pre_override_model_name == "formatted-first"
        if second_dispatch == "nonobject":
            sample_request_info.payload_bytes = b"null"
        elif second_dispatch == "headers":
            inference_client.endpoint.get_endpoint_headers.side_effect = RuntimeError(
                "header failure"
            )
        else:
            sample_request_info.payload_bytes = None
            sample_request_info.turns = [
                Turn(model="indexed-secondary", raw_payload={"invalid": object()})
            ]

        second = await inference_client.send_request(sample_request_info)

        assert second.model_name == "indexed-secondary"
        assert second.request_info.pre_override_model_name is None
        assert sample_request_info._request_payload_model is None
        assert (second.error is not None) == (second_dispatch != "nonobject")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("inference_client", [None, "model", "rid"], indirect=True)
    @pytest.mark.parametrize(
        "payload_source", ["endpoint_extra", "extra_body", "raw", "bytes"]
    )
    async def test_request_id_model_override_preserves_formatted_model_identity(
        self,
        inference_client: InferenceClient,
        sample_request_info: RequestInfo,
        payload_source: str,
    ) -> None:
        inference_client.endpoint = ChatEndpoint(inference_client.model_endpoint)
        sample_request_info.model_endpoint = inference_client.model_endpoint
        turn = Turn(
            model="authored-model",
            raw_messages=[{"role": "user", "content": "input"}],
        )
        sample_request_info.turns = [turn]
        sample_request_info.tokenizer_model_name = "fallback-primary"
        if payload_source == "endpoint_extra":
            inference_client.model_endpoint.endpoint.extra = [
                ("model", "formatted-model")
            ]
        elif payload_source == "extra_body":
            turn.extra_body = {"model": "formatted-model"}
        if payload_source in ("raw", "bytes"):
            original = {
                "model": "formatted-model",
                "messages": [{"role": "user", "content": "input"}],
            }
            if payload_source == "raw":
                turn.raw_payload = original
            else:
                sample_request_info.payload_bytes = orjson.dumps(original)
        else:
            original = inference_client.endpoint.format_payload(sample_request_info)
        assert original["model"] == "formatted-model"
        inference_client.transport.send_request = AsyncMock(
            return_value=RequestRecord()
        )

        with patch(
            "aiperf.workers.inference_client.orjson.loads", wraps=orjson.loads
        ) as decode:
            record = await inference_client.send_request(sample_request_info)

        field = inference_client._request_id_field
        expected = orjson.dumps(
            {**original, field: sample_request_info.x_request_id} if field else original
        )
        assert (
            inference_client.transport.send_request.call_args.kwargs["payload"]
            == expected
        )
        assert decode.call_count == int(payload_source == "bytes" and bool(field))
        expected_model = "formatted-model"
        if field == "model":
            expected_model = sample_request_info.x_request_id
        elif payload_source == "bytes" and field is None:
            # Unmodified bytes use indexed metadata instead of decoding again.
            expected_model = "authored-model"
        assert record.model_name == expected_model
        assert record.request_info.pre_override_model_name == (
            "formatted-model" if field == "model" else None
        )
        assert record.request_info.tokenizer_model_name == "fallback-primary"
        assert turn.model == "authored-model"
        assert original["model"] == "formatted-model"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("inference_client", [None, "rid", "model"], indirect=True)
    async def test_formatted_model_token_counts_are_independent_of_request_id_field(
        self,
        inference_client: InferenceClient,
        sample_request_info: RequestInfo,
        benchmark_run: BenchmarkRun,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        inference_client.model_endpoint.endpoint.extra = [("model", "formatted-model")]
        inference_client.endpoint = ChatEndpoint(inference_client.model_endpoint)
        sample_request_info.model_endpoint = inference_client.model_endpoint
        sample_request_info.turns = [
            Turn(
                model="authored-model",
                raw_messages=[{"role": "user", "content": "input"}],
            )
        ]
        benchmark_run.cfg.tokenizer = TokenizerConfig(
            resolved_names={
                "authored-model": "authored-tokenizer",
                "formatted-model": "formatted-tokenizer",
            }
        )
        with patch(
            "aiperf.plugin.plugins.get_class",
            side_effect=lambda kind, _: (
                ChatEndpoint
                if kind == PluginType.ENDPOINT
                else lambda **__: MagicMock()
            ),
        ):
            parser = InferenceResultParser(run=benchmark_run)
        authored = MagicMock()
        authored.encode.return_value = [1, 2]
        formatted = MagicMock()
        formatted.encode.return_value = list(range(7))
        tokenizers = {"authored-tokenizer": authored, "formatted-tokenizer": formatted}
        factory = MagicMock(side_effect=lambda source, **_: tokenizers[source])
        monkeypatch.setattr(
            "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
        )
        inference_client.transport.send_request = AsyncMock(
            return_value=RequestRecord()
        )

        record = await inference_client.send_request(sample_request_info)
        counts = await parser._compute_client_side_token_counts(
            record, [ParsedResponse(perf_ns=10, data=TextResponseData(text="answer"))]
        )

        assert (counts.input, counts.output) == (7, 7)
        assert factory.call_args.args[0] == "formatted-tokenizer"
        authored.encode.assert_not_called()
        formatted.encode.assert_any_call("input")
        formatted.encode.assert_any_call("answer")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("inference_client", ["model"], indirect=True)
    @pytest.mark.parametrize("pre_encoded", [False, True])
    @pytest.mark.parametrize(
        "payload",
        [
            param({}, id="missing"),
            param({"model": None}, id="null"),
            param({"model": ""}, id="empty"),
            param({"model": 3}, id="number"),
            param({"model": False}, id="boolean"),
        ],
    )  # fmt: skip
    async def test_request_id_model_override_uses_index_when_original_model_is_invalid(
        self,
        inference_client: InferenceClient,
        sample_request_info: RequestInfo,
        pre_encoded: bool,
        payload: dict,
    ) -> None:
        sample_request_info.turns = [
            Turn(
                model="indexed-secondary", raw_payload=None if pre_encoded else payload
            )
        ]
        sample_request_info.payload_bytes = (
            orjson.dumps(payload) if pre_encoded else None
        )
        inference_client.transport.send_request = AsyncMock(
            return_value=RequestRecord()
        )

        record = await inference_client.send_request(sample_request_info)

        assert record.model_name == sample_request_info.x_request_id
        assert record.request_info.pre_override_model_name == "indexed-secondary"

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

    @pytest.mark.parametrize("tokenizer_model", [None, "test-model"])
    def test_finalize_request_record_strips_without_decoding(
        self,
        inference_client: InferenceClient,
        sample_request_info: RequestInfo,
        tokenizer_model: str | None,
    ) -> None:
        """Stripping keeps the worker-provided count and never decodes bytes."""
        inference_client.strip_record_payload_bytes = True
        sample_request_info.tokenizer_model_name = tokenizer_model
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
