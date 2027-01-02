# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from msgspec.structs import replace
from pytest import param

from aiperf.common.enums import ConversationContextMode, CreditPhase
from aiperf.common.messages import ErrorMessage
from aiperf.common.models import (
    Conversation,
    ErrorDetails,
    ParsedResponse,
    ProcessHealth,
    RequestInfo,
    RequestRecord,
    SSEMessage,
    Text,
    TextResponseData,
    Turn,
)
from aiperf.common.monotonic_clock import MonotonicClock, process_clock
from aiperf.common.utils import yield_to_event_loop
from aiperf.config.phases import ConcurrencyPhase
from aiperf.credit.messages import CreditReturn, FirstToken, StreamingContent
from aiperf.credit.structs import Credit, CreditContext
from aiperf.dataset.memory_map_utils import PayloadTurnData
from aiperf.endpoints.openai_chat import ChatEndpoint
from aiperf.endpoints.openai_responses import ResponsesEndpoint
from aiperf.plugin.enums import EndpointType
from aiperf.workers.session_manager import UserSession
from aiperf.workers.worker import (
    Worker,
    _credit_task_key,
    _is_terminal_context_overflow,
    _phase_needs_first_token_callback,
)
from tests.harness.fake_communication import FakeCommunication as FakeCommunication
from tests.harness.fake_service_manager import FakeServiceManager as FakeServiceManager
from tests.harness.fake_tokenizer import FakeTokenizer
from tests.harness.fake_transport import FakeTransport as FakeTransport
from tests.unit.endpoints.conftest import create_model_endpoint


@pytest.mark.parametrize(
    ("phase_data", "expected"),
    [
        (
            {
                "name": "profiling",
                "type": "concurrency",
                "requests": 1,
                "concurrency": 4,
                "prefill_concurrency": 2,
            },
            True,
        ),
        (
            {
                "name": "profiling",
                "type": "concurrency",
                "duration": 600,
                "concurrency": 200,
                "adaptive_scale": True,
                "adaptive_sustain_duration": 120,
                "sla": [
                    {
                        "metric_tag": "time_to_first_token",
                        "stat": "p95",
                        "op": "le",
                        "threshold": 30000,
                    }
                ],
            },
            True,
        ),
        (
            {
                "name": "profiling",
                "type": "concurrency",
                "duration": 600,
                "concurrency": 200,
                "adaptive_scale": True,
                "adaptive_sustain_duration": 120,
                "sla": [
                    {
                        "metric_tag": "request_latency",
                        "stat": "p95",
                        "op": "le",
                        "threshold": 30000,
                    }
                ],
            },
            False,
        ),
    ],
)
def test_phase_needs_first_token_callback(phase_data, expected):
    phase = ConcurrencyPhase.model_validate(phase_data)

    assert _phase_needs_first_token_callback(phase) is expected


@pytest.fixture
async def mock_worker(
    benchmark_run,
    fake_tokenizer: FakeTokenizer,
    skip_service_registration,
):
    """Create a fully initialized and started MockWorker (no SystemController needed)."""
    worker = Worker(
        run=benchmark_run,
        service_id="mock-service-id",
    )
    await worker.initialize()
    await worker.start()
    yield worker
    await worker.stop()


# --- FirstToken Callback Test Helpers ---


def create_first_token_callback(worker: Worker):
    """Create a first token callback that mirrors Worker implementation.

    This callback uses endpoint.parse_response to check if an SSE message
    contains meaningful content.

    Returns:
        Async callback function (ttft_ns, message) -> bool
    """

    async def first_token_callback(ttft_ns: int, message: SSEMessage) -> bool:
        parsed = worker.inference_client.endpoint.parse_response(message)
        return parsed is not None and parsed.data is not None

    return first_token_callback


def setup_mock_endpoint(worker: Worker, monkeypatch, parse_response_return):
    """Setup mock endpoint with specified parse_response return value.

    Args:
        worker: MockWorker instance
        monkeypatch: pytest monkeypatch fixture
        parse_response_return: Return value or side_effect for parse_response
    """
    mock_endpoint = Mock()
    if isinstance(parse_response_return, list):
        mock_endpoint.parse_response = Mock(side_effect=parse_response_return)
        parsed_responses = [
            response for response in parse_response_return if response is not None
        ]
    else:
        mock_endpoint.parse_response = Mock(return_value=parse_response_return)
        parsed_responses = (
            [parse_response_return] if parse_response_return is not None else []
        )
    mock_endpoint.extract_response_data = Mock(return_value=parsed_responses)
    monkeypatch.setattr(worker.inference_client, "endpoint", mock_endpoint)
    return mock_endpoint


@pytest.mark.asyncio
class TestWorkerFirstTokenCallback:
    """Test suite for Worker's first_token_callback logic."""

    @pytest.mark.parametrize(
        "parse_return,expected_result,description",
        [
            # Meaningful content - should return True
            pytest.param(
                ParsedResponse(
                    perf_ns=100_000_000, data=TextResponseData(text="Hello")
                ),
                True,
                "meaningful text content",
                id="meaningful_content",
            ),
            # None response - should return False
            pytest.param(
                None,
                False,
                "parse_response returns None",
                id="none_response",
            ),
            # ParsedResponse with data=None (usage only) - should return False
            pytest.param(
                ParsedResponse(
                    perf_ns=100_000_000,
                    data=None,
                    usage={"prompt_tokens": 10, "completion_tokens": 0},
                ),
                False,
                "usage-only response with data=None",
                id="none_data",
            ),
        ],
    )
    async def test_callback_return_value(
        self, monkeypatch, mock_worker, parse_return, expected_result, description
    ):
        """Test callback returns correct bool based on parse_response result."""
        setup_mock_endpoint(mock_worker, monkeypatch, parse_return)
        callback = create_first_token_callback(mock_worker)

        test_message = SSEMessage(perf_ns=100_000_000)
        result = await callback(50_000_000, test_message)

        assert result is expected_result, f"Failed for: {description}"

    async def test_callback_finds_first_meaningful_content_after_junk(
        self, monkeypatch, mock_worker
    ):
        """Test callback correctly identifies first meaningful content after junk messages."""
        parse_returns = [
            None,  # First: junk
            ParsedResponse(perf_ns=200_000_000, data=None),  # Second: usage only
            ParsedResponse(  # Third: actual content
                perf_ns=300_000_000,
                data=TextResponseData(text="Finally some content!"),
            ),
        ]

        setup_mock_endpoint(mock_worker, monkeypatch, parse_returns)
        callback = create_first_token_callback(mock_worker)

        messages = [SSEMessage(perf_ns=i * 100_000_000) for i in range(1, 4)]
        results = [await callback(msg.perf_ns, msg) for msg in messages]

        assert results == [False, False, True]


@pytest.mark.asyncio
class TestWorkerResponseProcessing:
    """Verify optimized and protocol-compatible response processing."""

    async def test_process_responses_for_record_optimized_endpoint_uses_fast_path(
        self: "TestWorkerResponseProcessing",
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
    ) -> None:
        parsed_responses = [
            ParsedResponse(perf_ns=150, data=TextResponseData(text="response"))
        ]
        assistant_turn = Turn(role="assistant")
        process_responses = Mock(return_value=(parsed_responses, assistant_turn))
        extract_response_data = Mock()
        endpoint = SimpleNamespace(
            process_responses=process_responses,
            extract_response_data=extract_response_data,
        )
        monkeypatch.setattr(mock_worker.inference_client, "endpoint", endpoint)
        record = RequestRecord(start_perf_ns=100)

        result = mock_worker._process_responses_for_record(
            record, capture_assistant_turn=True
        )

        assert result == (parsed_responses, assistant_turn)
        process_responses.assert_called_once_with(record, capture_assistant_turn=True)
        extract_response_data.assert_not_called()

    @pytest.mark.parametrize(
        ("capture_assistant_turn", "include_builder", "expected_builder_calls"),
        [
            param(False, True, 0, id="capture-disabled"),
            param(True, False, 0, id="builder-unavailable"),
            param(True, True, 1, id="builder-available"),
        ],
    )  # fmt: skip
    async def test_process_responses_for_record_protocol_endpoint_uses_extraction(
        self: "TestWorkerResponseProcessing",
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
        capture_assistant_turn: bool,
        include_builder: bool,
        expected_builder_calls: int,
    ) -> None:
        parsed_responses = [
            ParsedResponse(perf_ns=150, data=TextResponseData(text="response"))
        ]
        assistant_turn = Turn(role="assistant")
        extract_response_data = Mock(return_value=parsed_responses)
        build_assistant_turn = Mock(return_value=assistant_turn)
        endpoint_attributes = {"extract_response_data": extract_response_data}
        if include_builder:
            endpoint_attributes["build_assistant_turn"] = build_assistant_turn
        endpoint = SimpleNamespace(**endpoint_attributes)
        monkeypatch.setattr(mock_worker.inference_client, "endpoint", endpoint)
        record = RequestRecord(start_perf_ns=100)

        result = mock_worker._process_responses_for_record(
            record, capture_assistant_turn=capture_assistant_turn
        )

        expected_turn = (
            assistant_turn if capture_assistant_turn and include_builder else None
        )
        assert result == (parsed_responses, expected_turn)
        extract_response_data.assert_called_once_with(record)
        assert build_assistant_turn.call_count == expected_builder_calls


@pytest.mark.asyncio
class TestWorkerRequestLatency:
    async def test_request_latency_uses_last_parsed_content_response(
        self: "TestWorkerRequestLatency",
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
    ) -> None:
        parse_returns = [
            ParsedResponse(perf_ns=150, data=TextResponseData(text="first")),
            ParsedResponse(perf_ns=200, data=None),
            ParsedResponse(perf_ns=250, data=TextResponseData(text="last")),
        ]
        endpoint = setup_mock_endpoint(mock_worker, monkeypatch, parse_returns)
        record = RequestRecord(
            start_perf_ns=100,
            responses=[
                SSEMessage(perf_ns=150),
                SSEMessage(perf_ns=200),
                SSEMessage(perf_ns=250),
            ],
        )

        assert mock_worker._request_latency_ns_for_record(record) == 150
        endpoint.extract_response_data.assert_called_once_with(record)

    async def test_request_latency_is_none_without_content_response(
        self: "TestWorkerRequestLatency",
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
    ) -> None:
        setup_mock_endpoint(
            mock_worker,
            monkeypatch,
            ParsedResponse(perf_ns=200, data=None),
        )
        record = RequestRecord(
            start_perf_ns=100,
            responses=[SSEMessage(perf_ns=200)],
        )

        assert mock_worker._request_latency_ns_for_record(record) is None

    @pytest.mark.parametrize(
        ("per_chunk", "text", "first_tokens", "expected"),
        [
            param(True, "abc", 3, 40, id="bundled-first-chunk"),
            param(False, "abc", 3, 24, id="unsolicited-usage"),
            param(False, "", None, 20, id="empty-without-usage"),
            param(True, "", 0, 20, id="empty-with-usage"),
            param(True, "abc", None, 24, id="missing-first-usage"),
            param(True, "abc", 0, 24, id="lagging-usage"),
            param(True, "abc", 6, 24, id="no-decode-tokens"),
            param(True, "abc", 7, 24, id="excess-usage"),
        ],
    )  # fmt: skip
    async def test_inter_token_latency_accounts_for_first_content_chunk(
        self,
        mock_worker: Worker,
        per_chunk: bool,
        text: str,
        first_tokens: int | None,
        expected: int,
    ) -> None:
        mock_worker.run.cfg.endpoint.use_server_token_count = True
        mock_worker.run.cfg.endpoint.per_chunk_usage = per_chunk
        usage = None if first_tokens is None else {"completion_tokens": first_tokens}
        responses = [
            ParsedResponse(perf_ns=110, data=None),
            ParsedResponse(perf_ns=120, data=TextResponseData(text=text), usage=usage),
            ParsedResponse(perf_ns=240, data=TextResponseData(text="end")),
            ParsedResponse(perf_ns=260, data=None, usage={"completion_tokens": 6}),
        ]

        # Only the 120 ns between the first and last content chunks is decode time.
        record = RequestRecord(start_perf_ns=100, responses=[])
        assert (
            mock_worker._inter_token_latency_ns_for_record(
                record, parsed_responses=responses
            )
            == expected
        )

    async def test_inter_token_latency_ignores_later_cumulative_usage(
        self, mock_worker: Worker, sample_credit_context: CreditContext
    ) -> None:
        mock_worker.run.cfg.endpoint.use_server_token_count = True
        mock_worker.run.cfg.endpoint.per_chunk_usage = True
        record = RequestRecord(start_perf_ns=100, responses=[])
        responses = [
            ParsedResponse(perf_ns=120, data=TextResponseData(text="a")),
            ParsedResponse(
                perf_ns=160,
                data=TextResponseData(text="bc"),
                usage={"completion_tokens": 3},
            ),
            ParsedResponse(perf_ns=200, data=TextResponseData(text="def")),
            ParsedResponse(perf_ns=210, data=None, usage={"completion_tokens": 6}),
        ]

        mock_worker._populate_response_metrics(sample_credit_context, record, responses)

        # The count of three includes tokens after TTFT. Fall back to one.
        assert sample_credit_context.inter_token_latency_ns == 80 / (6 - 1)

    async def test_inter_token_latency_uses_output_sequence_length(
        self: "TestWorkerRequestLatency",
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
    ) -> None:
        parse_returns = [
            ParsedResponse(perf_ns=150, data=TextResponseData(text="first")),
            ParsedResponse(perf_ns=200, data=None),
            ParsedResponse(perf_ns=250, data=TextResponseData(text="middle")),
            ParsedResponse(
                perf_ns=350,
                data=TextResponseData(text="last"),
                usage={"completion_tokens": 6},
            ),
        ]
        setup_mock_endpoint(mock_worker, monkeypatch, parse_returns)
        record = RequestRecord(
            start_perf_ns=100,
            responses=[
                SSEMessage(perf_ns=150),
                SSEMessage(perf_ns=200),
                SSEMessage(perf_ns=250),
                SSEMessage(perf_ns=350),
            ],
        )

        assert mock_worker._inter_token_latency_ns_for_record(record) == 40

    async def test_output_sequence_length_uses_final_usage(
        self: "TestWorkerRequestLatency",
        mock_worker: Worker,
    ) -> None:
        parsed_responses = [
            ParsedResponse(
                perf_ns=150,
                data=TextResponseData(text="first"),
                usage={"completion_tokens": 3},
            ),
            ParsedResponse(
                perf_ns=250,
                data=TextResponseData(text="last"),
                usage={"completion_tokens": 7},
            ),
        ]

        assert mock_worker._output_sequence_length_for_responses(parsed_responses) == 7

    async def test_inter_token_latency_is_none_without_two_content_chunks(
        self: "TestWorkerRequestLatency",
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
    ) -> None:
        setup_mock_endpoint(
            mock_worker,
            monkeypatch,
            ParsedResponse(perf_ns=150, data=TextResponseData(text="only")),
        )
        record = RequestRecord(
            start_perf_ns=100,
            responses=[SSEMessage(perf_ns=150)],
        )

        assert mock_worker._inter_token_latency_ns_for_record(record) is None

    async def test_inter_token_latency_is_none_without_usage(
        self: "TestWorkerRequestLatency",
        mock_worker: Worker,
    ) -> None:
        record = RequestRecord(start_perf_ns=100, responses=[])
        parsed_responses = [
            ParsedResponse(perf_ns=150, data=TextResponseData(text="first")),
            ParsedResponse(perf_ns=250, data=TextResponseData(text="last")),
        ]
        content_perf_ns = [150, 250]

        assert (
            mock_worker._inter_token_latency_ns_for_record(
                record, content_perf_ns, parsed_responses
            )
            is None
        )

    async def test_inter_token_latency_is_none_for_short_output_sequence(
        self: "TestWorkerRequestLatency",
        mock_worker: Worker,
    ) -> None:
        record = RequestRecord(start_perf_ns=100, responses=[])
        parsed_responses = [
            ParsedResponse(perf_ns=150, data=TextResponseData(text="first")),
            ParsedResponse(
                perf_ns=250,
                data=TextResponseData(text="last"),
                usage={"completion_tokens": 1},
            ),
        ]
        content_perf_ns = [150, 250]

        assert (
            mock_worker._inter_token_latency_ns_for_record(
                record, content_perf_ns, parsed_responses
            )
            is None
        )

    async def test_inter_token_latency_is_none_for_negative_timing(
        self: "TestWorkerRequestLatency",
        mock_worker: Worker,
    ) -> None:
        record = RequestRecord(start_perf_ns=300, responses=[])
        parsed_responses = [
            ParsedResponse(perf_ns=150, data=TextResponseData(text="first")),
            ParsedResponse(
                perf_ns=250,
                data=TextResponseData(text="last"),
                usage={"completion_tokens": 6},
            ),
        ]
        content_perf_ns = [150, 250]

        assert (
            mock_worker._inter_token_latency_ns_for_record(
                record, content_perf_ns, parsed_responses
            )
            is None
        )


@pytest.mark.asyncio
class TestCreateRequestInfo:
    async def test_create_request_info_overrides_only_outgoing_turn(self, mock_worker):
        original = Turn(max_tokens=4096)
        turns = [original]
        credit_context = CreditContext(
            credit=Credit(
                id=1,
                phase=CreditPhase.WARMUP,
                conversation_id="test-conv",
                x_correlation_id="test-correlation",
                turn_index=0,
                num_turns=1,
                issued_at_ns=0,
                max_tokens_override=1,
            ),
            drop_perf_ns=0,
        )

        request_info = mock_worker._create_request_info(
            x_request_id="request-id",
            credit_context=credit_context,
            turns=turns,
        )

        assert request_info.turns[-1].max_tokens == 1
        assert original.max_tokens == 4096

    @pytest.mark.parametrize(
        "recorded_payload, cap_key",
        [
            param(
                {"model": "m", "messages": [], "max_tokens": 4096, "stream": True},
                "max_tokens",
                id="chat-max_tokens",
            ),
            param(
                {"model": "m", "messages": [], "max_completion_tokens": 4096},
                "max_completion_tokens",
                id="chat-max_completion_tokens",
            ),
            param(
                {"model": "m", "input": [], "max_output_tokens": 4096},
                "max_output_tokens",
                id="responses-max_output_tokens",
            ),
        ],
    )  # fmt: skip
    async def test_create_request_info_override_rewrites_raw_payload_wire_cap(
        self, mock_worker, recorded_payload, cap_key
    ):
        # PAYLOAD_BYTES turns carry a verbatim raw_payload dict that
        # inference_client ships as-is, so the override must rewrite the wire
        # max-token keys too -- not just Turn.max_tokens -- or the recorded cap
        # would reach the server while the record claims the override.
        original = Turn(max_tokens=4096, raw_payload=recorded_payload)
        request_info = mock_worker._create_request_info(
            x_request_id="request-id",
            credit_context=self._warmup_override_credit(),
            turns=[original],
        )

        outgoing = request_info.turns[-1]
        assert outgoing.max_tokens == 1
        assert outgoing.raw_payload[cap_key] == 1
        # Source turn (and its nested dict) left untouched.
        assert original.max_tokens == 4096
        assert original.raw_payload[cap_key] == 4096

    @pytest.mark.parametrize(
        "recorded_payload, expected_key",
        [
            param({"model": "m", "messages": []}, "max_tokens", id="chat-no-cap"),
            param(
                {"model": "m", "input": []},
                "max_output_tokens",
                id="responses-no-cap",
            ),
        ],
    )  # fmt: skip
    async def test_create_request_info_override_injects_dialect_cap_when_none_recorded(
        self, mock_worker, recorded_payload, expected_key
    ):
        # A recorded body with no cap key must still get the override, using the
        # dialect's canonical key so the server honors it: Responses bodies
        # (keyed by "input") take max_output_tokens; chat/completions take
        # max_tokens.
        original = Turn(max_tokens=None, raw_payload=recorded_payload)
        request_info = mock_worker._create_request_info(
            x_request_id="request-id",
            credit_context=self._warmup_override_credit(),
            turns=[original],
        )

        outgoing = request_info.turns[-1]
        assert outgoing.max_tokens == 1
        assert outgoing.raw_payload[expected_key] == 1
        # Only the dialect-canonical key is injected, no cross-dialect leakage.
        other_keys = {"max_tokens", "max_completion_tokens", "max_output_tokens"} - {
            expected_key
        }
        assert not (other_keys & outgoing.raw_payload.keys())

    @staticmethod
    def _warmup_override_credit() -> CreditContext:
        return CreditContext(
            credit=Credit(
                id=1,
                phase=CreditPhase.WARMUP,
                conversation_id="test-conv",
                x_correlation_id="test-correlation",
                turn_index=0,
                num_turns=1,
                issued_at_ns=0,
                max_tokens_override=1,
            ),
            drop_perf_ns=0,
        )

    async def test_create_request_info_plumbs_phase_fields_from_credit(
        self, mock_worker
    ):
        credit_context = CreditContext(
            credit=Credit(
                id=1,
                phase=CreditPhase.PROFILING,
                phase_index=2,
                profiling_index=1,
                phase_name="second-profiling",
                phase_kind="profiling",
                conversation_id="test-conv",
                x_correlation_id="test-correlation",
                turn_index=0,
                num_turns=1,
                issued_at_ns=0,
            ),
            drop_perf_ns=0,
        )

        request_info = mock_worker._create_request_info(
            x_request_id="request-id",
            credit_context=credit_context,
            turns=[Turn()],
        )

        assert request_info.phase_index == 2
        assert request_info.profiling_index == 1
        assert request_info.phase_name == "second-profiling"
        assert request_info.phase_kind == "profiling"


@pytest.mark.asyncio
class TestEmitCreditFailureRecord:
    async def test_emit_credit_failure_record_plumbs_phase_fields(
        self,
        mock_worker,
    ):
        credit_context = CreditContext(
            credit=Credit(
                id=1,
                phase=CreditPhase.PROFILING,
                phase_index=2,
                profiling_index=1,
                phase_name="second-profiling",
                phase_kind="profiling",
                conversation_id="test-conv",
                x_correlation_id="test-correlation",
                turn_index=0,
                num_turns=1,
                issued_at_ns=0,
            ),
            drop_perf_ns=0,
            error=ErrorDetails(message="boom", type="CreditProcessingError", code=500),
        )
        mock_worker._send_inference_result_message = AsyncMock()

        await mock_worker._emit_credit_failure_record(credit_context)

        record = mock_worker._send_inference_result_message.call_args.args[0]
        assert record.request_info.phase_index == 2
        assert record.request_info.profiling_index == 1
        assert record.request_info.phase_name == "second-profiling"
        assert record.request_info.phase_kind == "profiling"

    async def test_emit_credit_failure_record_uses_process_clock(
        self, mock_worker, monkeypatch
    ):
        credit_context = CreditContext(
            credit=Credit(
                id=1,
                phase=CreditPhase.PROFILING,
                conversation_id="test-conv",
                x_correlation_id="test-correlation",
                turn_index=0,
                num_turns=1,
                issued_at_ns=0,
            ),
            drop_perf_ns=0,
            error=ErrorDetails(message="boom", type="CreditProcessingError", code=500),
        )
        mock_worker._send_inference_result_message = AsyncMock()
        process_clock()
        # A wall-clock step must not move the record's exported start.
        monkeypatch.setattr(time, "time_ns", lambda: 0)

        await mock_worker._emit_credit_failure_record(credit_context)

        record = mock_worker._send_inference_result_message.call_args.args[0]
        assert record.timestamp_ns == process_clock().wall_ns_at(record.start_perf_ns)

    async def test_conversation_retrieval_error_record_uses_process_clock(
        self, mock_worker, monkeypatch
    ):
        credit_context = CreditContext(
            credit=Credit(
                id=1,
                phase=CreditPhase.PROFILING,
                conversation_id="test-conv",
                x_correlation_id="test-correlation",
                turn_index=0,
                num_turns=1,
                issued_at_ns=0,
            ),
            drop_perf_ns=0,
        )
        mock_worker.conversation_request_client = Mock(
            request=AsyncMock(
                return_value=ErrorMessage(
                    error=ErrorDetails(message="missing", type="NotFound", code=404)
                )
            )
        )
        mock_worker._send_inference_result_message = AsyncMock()
        process_clock()
        monkeypatch.setattr(time, "time_ns", lambda: 0)

        with pytest.raises(ValueError, match="Failed to retrieve conversation"):
            await mock_worker._request_conversation_from_dataset_manager(
                "test-conv", credit_context
            )

        record = mock_worker._send_inference_result_message.call_args.args[0]
        assert record.timestamp_ns == process_clock().wall_ns_at(record.start_perf_ns)


# --- Fixture for CreditContext ---


@pytest.fixture
def sample_credit_context() -> CreditContext:
    """Create a sample CreditContext for testing."""
    return CreditContext(
        credit=Credit(
            id=1,
            phase=CreditPhase.PROFILING,
            phase_index=2,
            conversation_id="test-conv-123",
            x_correlation_id="test-correlation-id",
            turn_index=0,
            num_turns=1,
            issued_at_ns=1000000,
        ),
        drop_perf_ns=2000000,
    )


# --- RetrieveConversation Tests ---


@pytest.mark.asyncio
class TestRetrieveConversation:
    """Test suite for Worker's _retrieve_conversation method."""

    async def test_returns_from_dataset_client_when_available(
        self, mock_worker, sample_credit_context
    ):
        """When _dataset_client is set, should return conversation from it."""
        expected_conversation = Conversation(session_id="test-conv-123", turns=[])
        mock_client = AsyncMock()
        mock_client.get_conversation = AsyncMock(return_value=expected_conversation)
        mock_worker._dataset_client = mock_client

        result = await mock_worker._retrieve_conversation(
            conversation_id="test-conv-123",
            credit_context=sample_credit_context,
        )

        assert result == expected_conversation
        mock_client.get_conversation.assert_called_once_with("test-conv-123")

    async def test_raises_cancelled_error_when_stop_requested_and_no_client(
        self, mock_worker, sample_credit_context
    ):
        """When _dataset_client is None and stop_requested, should raise CancelledError."""
        mock_worker._dataset_client = None
        mock_worker.stop_requested = True

        with pytest.raises(asyncio.CancelledError, match="Stop requested"):
            await mock_worker._retrieve_conversation(
                conversation_id="test-conv-123",
                credit_context=sample_credit_context,
            )

    async def test_falls_back_to_dataset_manager_when_no_client_and_not_stopping(
        self, monkeypatch, mock_worker, sample_credit_context
    ):
        """When _dataset_client is None and not stopping, should request from DatasetManager."""
        mock_worker._dataset_client = None
        expected_conversation = Conversation(session_id="test-conv-123", turns=[])
        mock_fallback = AsyncMock(return_value=expected_conversation)
        monkeypatch.setattr(
            mock_worker, "_request_conversation_from_dataset_manager", mock_fallback
        )

        result = await mock_worker._retrieve_conversation(
            conversation_id="test-conv-123",
            credit_context=sample_credit_context,
        )

        assert result == expected_conversation
        mock_fallback.assert_called_once_with("test-conv-123", sample_credit_context)

    async def test_sessions_on_one_conversation_share_the_decoded_object(
        self, mock_worker, sample_credit_context
    ):
        """The session path decodes a conversation once while a session holds it."""
        mock_client = AsyncMock()
        mock_client.get_conversation = AsyncMock(
            side_effect=lambda conversation_id: Conversation(
                session_id=conversation_id, turns=[]
            )
        )
        mock_worker._dataset_client = mock_client
        mock_worker._is_payload_bytes = False

        first = await mock_worker._retrieve_conversation_for_session(
            credit_context=sample_credit_context
        )
        second = await mock_worker._retrieve_conversation_for_session(
            credit_context=sample_credit_context
        )

        assert second is first
        mock_client.get_conversation.assert_called_once()


@pytest.mark.asyncio
class TestReleaseAndEvictForTerminal:
    """Test suite for Worker's _release_and_evict_for_terminal method."""

    async def test_release_and_evict_for_terminal_evicts_session(
        self, mock_worker, sample_credit_context
    ):
        """A terminal eviction removes the (non-fork) session from the session manager.

        Routed through ``evict_if_unpinned`` rather than a hard ``evict`` so an
        in-flight FORK pin is honored even when the session's
        ``is_fork_parent`` stamp is False (a parent created from a conversation
        whose ``branches`` were already stripped still gets pinned by arriving
        children).
        """
        credit = sample_credit_context.credit
        mock_worker.session_manager = MagicMock()
        mock_worker.session_manager.get.return_value = None

        mock_worker._release_and_evict_for_terminal(credit, credit.x_correlation_id)

        mock_worker.session_manager.evict_if_unpinned.assert_called_once_with(
            credit.x_correlation_id
        )
        mock_worker.session_manager.evict.assert_not_called()

    async def test_terminal_eviction_honors_a_pin_on_an_unstamped_parent(
        self, mock_worker, sample_credit_context
    ):
        """A pinned session survives its own terminal turn even without the stamp."""
        from aiperf.common.models.dataset_models import Conversation, Turn
        from aiperf.workers.session_manager import UserSession, UserSessionManager

        credit = sample_credit_context.credit
        corr = credit.x_correlation_id
        manager = UserSessionManager(max_sessions=8)
        manager.store(
            corr,
            UserSession(
                x_correlation_id=corr,
                num_turns=1,
                conversation=Conversation(session_id=corr, turns=[Turn()]),
            ),
        )
        manager.pin_for_fork_child(corr)
        mock_worker.session_manager = manager

        mock_worker._release_and_evict_for_terminal(credit, corr)

        assert manager.get(corr) is not None


_OVERFLOW_BODY = "This model's maximum context length is 8192 tokens"


class TestTerminalContextOverflowClassifier:
    """``_is_terminal_context_overflow`` classifies a context-overflow error on a non-final, non-cancelled turn as terminal, but not final-turn or cancelled returns."""

    @pytest.mark.parametrize(
        "is_final, cancelled, error, expected",
        [
            param(False, False, _OVERFLOW_BODY, True, id="nonfinal-overflow"),
            param(False, False, "connection reset by peer", False, id="nonfinal-plain-error"),
            param(False, False, None, False, id="nonfinal-no-error"),
            param(True, False, _OVERFLOW_BODY, False, id="final-turn"),
            param(False, True, _OVERFLOW_BODY, False, id="cancelled"),
        ],
    )  # fmt: skip
    def test_classifier(self, is_final, cancelled, error, expected) -> None:
        credit = MagicMock(is_final_turn=is_final)
        ctx = MagicMock(cancelled=cancelled, error=error)
        assert _is_terminal_context_overflow(credit, ctx) is expected


class TestDetectEndedOnTruncation:
    """``_detect_ended_on_truncation`` flags only a truncated, successful,
    non-final root turn, and only when the option is enabled."""

    def _detect(
        self,
        *,
        enabled: bool = True,
        is_final: bool = False,
        agent_depth: int = 0,
        has_error: bool = False,
        truncated: bool = True,
        endpoint_has_method: bool = True,
    ) -> bool:
        worker = MagicMock()
        worker._end_conversation_on_truncation = enabled
        endpoint = MagicMock(spec=["is_truncated"] if endpoint_has_method else [])
        if endpoint_has_method:
            endpoint.is_truncated.return_value = truncated
        worker.inference_client.endpoint = endpoint
        ctx = CreditContext(
            credit=MagicMock(is_final_turn=is_final, agent_depth=agent_depth),
            drop_perf_ns=0,
        )
        record = MagicMock(has_error=has_error)
        Worker._detect_ended_on_truncation.__get__(worker)(ctx, record)
        return ctx.ended_on_truncation

    def test_detect_truncated_nonfinal_root_sets_flag(self) -> None:
        assert self._detect() is True

    @pytest.mark.parametrize(
        "kwargs",
        [
            param({"enabled": False}, id="option-off"),
            param({"is_final": True}, id="final-turn"),
            param({"has_error": True}, id="errored"),
            param({"truncated": False}, id="not-truncated"),
            param({"endpoint_has_method": False}, id="protocol-only-endpoint"),
        ],
    )  # fmt: skip
    def test_detect_not_applicable_leaves_flag_unset(self, kwargs: dict) -> None:
        assert self._detect(**kwargs) is False


class TestTerminalDisposition:
    """Every terminal disposition (final turn, cancellation, terminal context overflow) routes to ``_release_and_evict_for_terminal``; a non-final plain error does not."""

    def _dispatch_terminal(
        self,
        *,
        is_final: bool,
        cancelled: bool,
        error,
        ended_on_truncation: bool = False,
    ) -> MagicMock:
        """Drive the real terminal-disposition gate on a mock worker."""
        worker = MagicMock()
        worker._release_and_evict_for_terminal = Mock()
        credit = MagicMock(is_final_turn=is_final)
        ctx = MagicMock(
            cancelled=cancelled, error=error, ended_on_truncation=ended_on_truncation
        )
        Worker._handle_terminal_disposition.__get__(worker)(credit, ctx, "conv-X")
        return worker

    def test_final_turn_evicts(self) -> None:
        worker = self._dispatch_terminal(is_final=True, cancelled=False, error=None)
        worker._release_and_evict_for_terminal.assert_called_once()

    def test_cancelled_evicts(self) -> None:
        worker = self._dispatch_terminal(is_final=False, cancelled=True, error=None)
        worker._release_and_evict_for_terminal.assert_called_once()

    def test_terminal_context_overflow_evicts(self) -> None:
        worker = self._dispatch_terminal(
            is_final=False, cancelled=False, error=_OVERFLOW_BODY
        )
        worker._release_and_evict_for_terminal.assert_called_once()

    def test_nonfinal_plain_error_does_not_evict(self) -> None:
        worker = self._dispatch_terminal(
            is_final=False, cancelled=False, error="connection reset by peer"
        )
        worker._release_and_evict_for_terminal.assert_not_called()

    def test_nonfinal_ended_on_truncation_evicts(self) -> None:
        worker = self._dispatch_terminal(
            is_final=False, cancelled=False, error=None, ended_on_truncation=True
        )
        worker._release_and_evict_for_terminal.assert_called_once()

    def test_nonfinal_success_does_not_evict(self) -> None:
        worker = self._dispatch_terminal(is_final=False, cancelled=False, error=None)
        worker._release_and_evict_for_terminal.assert_not_called()


# --- Payload Bytes Fast Path Tests ---


@pytest.mark.asyncio
class TestPayloadBytesFastPath:
    """Branch coverage for Worker._try_payload_bytes_fast_path."""

    async def test_returns_false_when_not_payload_bytes(
        self, mock_worker, sample_credit_context
    ):
        mock_worker._is_payload_bytes = False
        mock_worker._dataset_client = AsyncMock()

        handled = await mock_worker._try_payload_bytes_fast_path(
            sample_credit_context, "x-req-1", None
        )

        assert handled is False
        mock_worker._dataset_client.get_payload_turn.assert_not_called()

    async def test_returns_false_for_dag_descendants(self, mock_worker):
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        credit_context = CreditContext(
            credit=Credit(
                id=2,
                phase=CreditPhase.PROFILING,
                conversation_id="conv-dag",
                x_correlation_id="corr-dag",
                turn_index=0,
                num_turns=1,
                issued_at_ns=1000000,
                agent_depth=1,
                parent_correlation_id="parent-corr",
            ),
            drop_perf_ns=2000000,
        )

        handled = await mock_worker._try_payload_bytes_fast_path(
            credit_context, "x-req-2", None
        )

        assert handled is False
        mock_worker._dataset_client.get_payload_turn.assert_not_called()

    async def test_returns_false_when_no_payload_for_turn(
        self, mock_worker, sample_credit_context
    ):
        """A missing per-turn payload defers to the normal session path."""
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        mock_worker._dataset_client.get_payload_turn.return_value = None

        handled = await mock_worker._try_payload_bytes_fast_path(
            sample_credit_context, "x-req-3", None
        )

        assert handled is False
        mock_worker._dataset_client.get_payload_turn.assert_awaited_once_with(
            "test-conv-123", 0
        )

    @pytest.mark.parametrize("finite", [param(False, id="ordinary"), param(True, id="finite")])  # fmt: skip
    @pytest.mark.parametrize("path", [param("payload", id="payload-bytes"), param("session", id="session")])  # fmt: skip
    async def test_request_error_is_recorded_on_credit_context(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        finite: bool,
        path: str,
    ) -> None:
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        mock_worker._dataset_client.get_payload_turn.return_value = PayloadTurnData(
            payload_bytes=b'{"p": 1}'
        )

        sample_credit_context.credit = replace(
            sample_credit_context.credit, finite_replay=finite
        )
        sample_credit_context.transport_start_sent = True
        sample_credit_context.transport_eof_wall_ns = 5
        sample_credit_context.transport_eof_perf_ns = 5
        sample_credit_context.transport_eof_correction_ns = 0
        sample_credit_context.transport_eof_clock_offset_spread_ns = 0
        error_record = RequestRecord(
            timestamp_ns=1,
            start_perf_ns=1,
            end_perf_ns=6,
            response_body_eof_perf_ns=5,
            status=500,
            error=ErrorDetails(message="boom", type="TestError"),
        )
        mock_worker.inference_client.send_request = AsyncMock(return_value=error_record)
        mock_worker._send_inference_result_message = AsyncMock()
        mock_worker._process_credit_with_session = AsyncMock()

        if path == "payload":
            handled = await mock_worker._try_payload_bytes_fast_path(
                sample_credit_context, "x-req-4", None
            )
            assert handled is True
        else:
            request_info = mock_worker._create_request_info(
                x_request_id="x-req-4", credit_context=sample_credit_context
            )
            assert (
                await mock_worker._execute_request(
                    sample_credit_context, request_info, None
                )
                is error_record
            )
        assert sample_credit_context.error == error_record.error
        assert sample_credit_context.record_emitted is True
        mock_worker._send_inference_result_message.assert_awaited_once_with(
            error_record
        )
        sent_request_info = mock_worker.inference_client.send_request.call_args.args[0]
        if path == "payload":
            assert sent_request_info.payload_bytes == b'{"p": 1}'
        assert error_record.response_body_eof_perf_ns == 5
        assert sample_credit_context.transport_eof_wall_ns is None
        assert sample_credit_context.transport_eof_perf_ns is None

        mock_worker.credit_return_push_client.send = AsyncMock()
        await mock_worker._send_ordered_credit_return(sample_credit_context)
        returned = mock_worker.credit_return_push_client.send.call_args.args[0]
        assert returned.error is not None
        assert returned.transport_eof_wall_ns is None
        assert returned.transport_eof_perf_ns is None
        # The fast path handled the credit; the session path never ran.
        mock_worker._process_credit_with_session.assert_not_awaited()

    async def test_successful_fast_path_sets_record_emitted(
        self, mock_worker, sample_credit_context
    ):
        """Lockstep guard must not emit a duplicate failure record after success."""
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        mock_worker._dataset_client.get_payload_turn.return_value = PayloadTurnData(
            payload_bytes=b'{"p": 1}'
        )

        success_record = RequestRecord(
            timestamp_ns=1,
            start_perf_ns=1,
            end_perf_ns=2,
        )
        mock_worker.inference_client.send_request = AsyncMock(
            return_value=success_record
        )
        mock_worker._send_inference_result_message = AsyncMock()

        assert sample_credit_context.record_emitted is False
        handled = await mock_worker._try_payload_bytes_fast_path(
            sample_credit_context, "x-req-5", None
        )

        assert handled is True
        assert sample_credit_context.record_emitted is True
        assert sample_credit_context.error is None
        mock_worker._send_inference_result_message.assert_awaited_once_with(
            success_record
        )

    async def test_fast_path_turn_carries_max_tokens_and_timestamp(
        self, mock_worker, sample_credit_context
    ):
        """PAYLOAD_BYTES fast path must hoist turn scalars (max_tokens, timestamp, source_kind, audio_duration_seconds) for metric enrichment, else OSL-mismatch, schedule-lag, and audio-duration/RTFx metrics go silent and every record is attributed to the run-level label."""
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        payload = b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
        mock_worker._dataset_client.get_payload_turn.return_value = PayloadTurnData(
            payload_bytes=payload,
            max_tokens=64,
            timestamp=1234.5,
            source_kind="coding",
            audio_duration_seconds=30.0,
            num_choices=2,
        )

        success_record = RequestRecord(
            timestamp_ns=1,
            start_perf_ns=1,
            end_perf_ns=2,
        )
        mock_worker.inference_client.send_request = AsyncMock(
            return_value=success_record
        )
        mock_worker._send_inference_result_message = AsyncMock()

        handled = await mock_worker._try_payload_bytes_fast_path(
            sample_credit_context, "x-req-scalars", None
        )

        assert handled is True
        sent_request_info = mock_worker.inference_client.send_request.call_args.args[0]
        assert sent_request_info.payload_bytes == payload
        assert len(sent_request_info.turns) == 1
        assert sent_request_info.turns[0].max_tokens == 64
        assert sent_request_info.turns[0].timestamp == 1234.5
        assert sent_request_info.turns[0].source_kind == "coding"
        assert sent_request_info.turns[0].audio_duration_seconds == 30.0
        assert sent_request_info.source_kind == "coding"
        assert sent_request_info.num_choices == 2

    async def test_retrieve_conversation_for_session_restores_scalars(
        self, mock_worker, sample_credit_context
    ):
        """Session-path reconstruction must restore max_tokens, timestamp, source_kind, and audio_duration_seconds."""
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        mock_worker._dataset_client.get_payload_turn.return_value = PayloadTurnData(
            payload_bytes=b'{"max_completion_tokens":32,"messages":[]}',
            max_tokens=32,
            timestamp=99,
            source_kind="math",
            audio_duration_seconds=45.0,
        )
        mock_worker.session_manager = MagicMock()
        mock_worker.session_manager.default_context_mode = None

        conversation = await mock_worker._retrieve_conversation_for_session(
            credit_context=sample_credit_context
        )

        assert len(conversation.turns) == 1
        assert conversation.turns[0].max_tokens == 32
        assert conversation.turns[0].timestamp == 99
        assert conversation.turns[0].source_kind == "math"
        assert conversation.turns[0].audio_duration_seconds == 45.0
        assert conversation.turns[0].raw_payload == {
            "max_completion_tokens": 32,
            "messages": [],
        }


@pytest.mark.asyncio
class TestFinalizeSessionResponseChaining:
    """`_finalize_session_response` must chain only onto successful responses."""

    def _chaining_session(self) -> UserSession:
        conv = Conversation(
            conversation_id="test-conv-chain",
            turns=[Turn(raw_messages=[{"role": "user", "content": "Q1"}])],
        )
        return UserSession(
            x_correlation_id="test-corr",
            num_turns=1,
            conversation=conv,
            context_mode=ConversationContextMode.DELTAS_WITHOUT_RESPONSES,
        )

    async def test_finalize_session_response_error_keeps_last_good_id(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failed turn may emit a partial ``response.created`` id; chaining onto
        it would corrupt server context, so the last good id must be preserved."""
        monkeypatch.setattr(
            mock_worker, "_process_responses_for_record", Mock(return_value=([], None))
        )
        monkeypatch.setattr(mock_worker, "_populate_response_metrics", Mock())
        extract = Mock(return_value="resp_partial")
        monkeypatch.setattr(
            mock_worker.inference_client.endpoint, "extract_response_id", extract
        )
        session = self._chaining_session()
        session.store_response_id("resp_prev_good")
        record = RequestRecord(error=ErrorDetails(message="boom", type="TestError"))

        mock_worker._finalize_session_response(session, sample_credit_context, record)

        assert session.previous_response_id == "resp_prev_good"
        extract.assert_not_called()

    async def test_finalize_session_response_success_stores_new_id(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            mock_worker, "_process_responses_for_record", Mock(return_value=([], None))
        )
        monkeypatch.setattr(mock_worker, "_populate_response_metrics", Mock())
        monkeypatch.setattr(
            mock_worker.inference_client.endpoint,
            "extract_response_id",
            Mock(return_value="resp_new"),
        )
        session = self._chaining_session()
        record = RequestRecord(timestamp_ns=1, start_perf_ns=1, end_perf_ns=2)

        mock_worker._finalize_session_response(session, sample_credit_context, record)

        assert session.previous_response_id == "resp_new"

    async def test_finalize_session_response_success_records_system_prompt_flag(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The flag is computed from the full RequestInfo that was sent, not the
        slim RecordContext on the record."""
        monkeypatch.setattr(
            mock_worker, "_process_responses_for_record", Mock(return_value=([], None))
        )
        monkeypatch.setattr(mock_worker, "_populate_response_metrics", Mock())
        endpoint = mock_worker.inference_client.endpoint
        monkeypatch.setattr(
            endpoint, "extract_response_id", Mock(return_value="resp_new")
        )
        stored = Mock(return_value=True)
        monkeypatch.setattr(
            endpoint, "stored_history_has_system_prompt", stored, raising=False
        )
        session = self._chaining_session()
        request_info = Mock(spec=RequestInfo)
        record = RequestRecord(timestamp_ns=1, start_perf_ns=1, end_perf_ns=2)

        mock_worker._finalize_session_response(
            session, sample_credit_context, record, request_info
        )

        stored.assert_called_once_with(request_info)
        assert session.previous_response_id == "resp_new"
        assert session.system_prompt_in_stored_history is True

    async def test_finalize_real_responses_endpoint_other_id_override_records_false(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Real ``RequestInfo`` + real ``ResponsesEndpoint`` flag computation.

        Storing the assistant turn appends to ``session.turn_list``. The sent
        request must keep ending at the dispatch turn (``RequestInfo`` copies
        the list), and an override chaining onto another response must record
        the prompt as not stored, even though the session's own chain held it.
        """
        endpoint = ResponsesEndpoint(
            model_endpoint=create_model_endpoint(
                EndpointType.RESPONSES, extra=[("store", True)]
            )
        )
        monkeypatch.setattr(mock_worker.inference_client, "endpoint", endpoint)
        monkeypatch.setattr(
            endpoint, "extract_response_id", Mock(return_value="resp_new")
        )
        assistant = Turn(role="assistant", texts=[Text(contents=["REPLY"])])
        monkeypatch.setattr(
            mock_worker,
            "_process_responses_for_record",
            Mock(return_value=([], assistant)),
        )
        monkeypatch.setattr(mock_worker, "_populate_response_metrics", Mock())

        dispatch = Turn(
            raw_messages=[{"role": "user", "content": "SECOND", "type": "message"}],
            extra_body={"previous_response_id": "resp_elsewhere"},
        )
        conv = Conversation(
            conversation_id="test-conv-override",
            turns=[
                Turn(
                    raw_messages=[
                        {"role": "system", "content": "DATASET POLICY"},
                        {"role": "user", "content": "FIRST"},
                    ]
                ),
                dispatch,
            ],
        )
        session = UserSession(
            x_correlation_id="test-corr",
            num_turns=2,
            conversation=conv,
            context_mode=ConversationContextMode.DELTAS_WITHOUT_RESPONSES,
        )
        session.advance_turn(0)
        session.store_response_id("resp_first", system_prompt_in_history=True)
        session.advance_turn(1)
        request_info = mock_worker._create_request_info(
            session=session,
            credit_context=sample_credit_context,
            x_request_id="x-req",
            system_message="CLI POLICY",
            user_context_message=None,
        )
        record = RequestRecord(timestamp_ns=1, start_perf_ns=1, end_perf_ns=2)

        mock_worker._finalize_session_response(
            session, sample_credit_context, record, request_info
        )

        assert session.turn_list[-1] is assistant
        assert request_info.turns[-1] == dispatch
        assert session.previous_response_id == "resp_new"
        assert session.system_prompt_in_stored_history is False

    @pytest.mark.parametrize("last_good_flag", [param(True, id="flag_true"), param(False, id="flag_false")])  # fmt: skip
    async def test_finalize_session_response_error_keeps_last_good_system_prompt_flag(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
        last_good_flag: bool,
    ) -> None:
        """A failed request never reached stored history, so neither the id nor
        the flag may move off the last successful response."""
        monkeypatch.setattr(
            mock_worker, "_process_responses_for_record", Mock(return_value=([], None))
        )
        monkeypatch.setattr(mock_worker, "_populate_response_metrics", Mock())
        endpoint = mock_worker.inference_client.endpoint
        monkeypatch.setattr(
            endpoint, "extract_response_id", Mock(return_value="resp_partial")
        )
        stored = Mock(return_value=not last_good_flag)
        monkeypatch.setattr(
            endpoint, "stored_history_has_system_prompt", stored, raising=False
        )
        session = self._chaining_session()
        session.store_response_id("resp_good", system_prompt_in_history=last_good_flag)
        record = RequestRecord(error=ErrorDetails(message="boom", type="TestError"))

        mock_worker._finalize_session_response(
            session, sample_credit_context, record, Mock(spec=RequestInfo)
        )

        stored.assert_not_called()
        assert session.previous_response_id == "resp_good"
        assert session.system_prompt_in_stored_history is last_good_flag

    async def test_process_credit_with_session_finalizes_with_sent_request_info(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The record only carries a slim RecordContext, so the full RequestInfo
        that was sent must reach the finalizer for the flag to be computed."""
        session = self._chaining_session()
        monkeypatch.setattr(
            mock_worker.session_manager, "get", Mock(return_value=session)
        )
        sent = Mock(spec=RequestInfo)
        monkeypatch.setattr(
            mock_worker, "_create_request_info", Mock(return_value=sent)
        )
        record = RequestRecord(timestamp_ns=1, start_perf_ns=1, end_perf_ns=2)
        monkeypatch.setattr(
            mock_worker, "_execute_request", AsyncMock(return_value=record)
        )
        finalize = Mock()
        monkeypatch.setattr(mock_worker, "_finalize_session_response", finalize)

        await mock_worker._process_credit_with_session(
            sample_credit_context, "x-req", "test-corr", None
        )

        finalize.assert_called_once_with(session, sample_credit_context, record, sent)


@pytest.mark.asyncio
@pytest.mark.parametrize("last_content_ns", [None, 12_000_000_000])
async def test_credit_task_fallback_preserves_last_content(
    monkeypatch: pytest.MonkeyPatch,
    mock_worker: Worker,
    sample_credit_context: CreditContext,
    last_content_ns: int | None,
) -> None:
    sample_credit_context.last_streaming_content_ns = last_content_ns
    credit = sample_credit_context.credit
    task = Mock(spec=asyncio.Task)
    task.cancelled.return_value = True
    mock_worker.credit_tasks[_credit_task_key(credit)] = task
    mock_worker.credit_return_push_client = AsyncMock()
    schedule = Mock()
    monkeypatch.setattr(mock_worker, "execute_async", schedule)

    mock_worker._on_credit_drop_message_task_done(task, sample_credit_context)

    schedule.assert_called_once()
    await schedule.call_args.args[0]
    mock_worker.credit_return_push_client.send.assert_awaited_once()
    returned = mock_worker.credit_return_push_client.send.await_args.args[0]
    assert isinstance(returned, CreditReturn)
    assert returned.credit is credit
    assert returned.cancelled is True
    assert returned.last_streaming_content_ns == last_content_ns
    assert sample_credit_context.returned is True
    assert _credit_task_key(credit) not in mock_worker.credit_tasks


@pytest.mark.asyncio
class TestMakeContentCallback:
    """Coverage for the REAL Worker._make_content_callback factory."""

    async def test_returns_none_when_prefill_concurrency_disabled(
        self, mock_worker, sample_credit_context
    ):
        mock_worker._prefill_concurrency_enabled = False
        assert mock_worker._make_content_callback(sample_credit_context) is None

    async def test_callback_skips_meaningless_content(
        self, monkeypatch, mock_worker, sample_credit_context
    ):
        mock_worker._prefill_concurrency_enabled = True
        mock_worker.credit_return_push_client = AsyncMock()
        setup_mock_endpoint(mock_worker, monkeypatch, None)

        callback = mock_worker._make_content_callback(sample_credit_context)
        assert callback is not None

        result = await callback(50_000_000, SSEMessage(perf_ns=100_000_000))

        assert result is False
        assert sample_credit_context.first_token_sent is False
        mock_worker.credit_return_push_client.send.assert_not_called()

    async def test_callback_sends_first_token_on_meaningful_content(
        self, monkeypatch, mock_worker, sample_credit_context
    ):
        mock_worker._prefill_concurrency_enabled = True
        mock_worker.credit_return_push_client = AsyncMock()
        setup_mock_endpoint(
            mock_worker,
            monkeypatch,
            ParsedResponse(perf_ns=100_000_000, data=TextResponseData(text="hi")),
        )

        callback = mock_worker._make_content_callback(sample_credit_context)
        assert callback is not None

        result = await callback(50_000_000, SSEMessage(perf_ns=100_000_000))

        assert result is True
        assert sample_credit_context.first_token_sent is True
        sent = mock_worker.credit_return_push_client.send.call_args.args[0]
        assert sent.credit_id == sample_credit_context.credit.id
        assert sent.phase_index == sample_credit_context.credit.phase_index
        assert sent.ttft_ns == 50_000_000

    @pytest.mark.parametrize("prefill_enabled", [False, True])
    async def test_callback_tracks_content_until_cancellation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        prefill_enabled: bool,
    ) -> None:
        mock_worker._prefill_concurrency_enabled = prefill_enabled
        mock_worker._streaming_coverage_enabled = True
        mock_worker._tracks_clock_offset = False
        mock_worker.credit_return_push_client = AsyncMock()
        mock_worker._send_inference_result_message = AsyncMock()
        monkeypatch.setattr(
            "aiperf.workers.worker.process_clock",
            lambda: MonotonicClock(
                perf_anchor_ns=1_000_000_000, wall_anchor_ns=10_000_000_000
            ),
        )
        setup_mock_endpoint(
            mock_worker,
            monkeypatch,
            [
                None,
                ParsedResponse(
                    perf_ns=2_000_000_000, data=TextResponseData(text="first")
                ),
                ParsedResponse(
                    perf_ns=2_500_000_000, data=TextResponseData(text="middle")
                ),
                ParsedResponse(
                    perf_ns=3_000_000_000, data=TextResponseData(text="last")
                ),
                ParsedResponse(perf_ns=4_000_000_000, data=None),
            ],
        )
        callback = mock_worker._make_content_callback(sample_credit_context)
        assert callback is not None
        for timestamp in (
            1_000_000_000,
            2_000_000_000,
            2_500_000_000,
            3_000_000_000,
            4_000_000_000,
        ):
            assert await callback(1, SSEMessage(perf_ns=timestamp)) is False
        assert sample_credit_context.last_streaming_content_ns == 12_000_000_000
        mock_worker._process_credit = AsyncMock(side_effect=asyncio.CancelledError)

        await mock_worker._on_credit_drop_message_task(sample_credit_context)

        messages = [
            call.args[0]
            for call in mock_worker.credit_return_push_client.send.await_args_list
        ]
        assert sum(isinstance(message, FirstToken) for message in messages) == int(
            prefill_enabled
        )
        content_reports = [
            message for message in messages if isinstance(message, StreamingContent)
        ]
        assert [message.timestamp_ns for message in content_reports] == [
            11_000_000_000,
            12_000_000_000,
        ]
        returned = messages[-1]
        assert isinstance(returned, CreditReturn)
        assert returned.cancelled is True
        assert returned.last_streaming_content_ns == 12_000_000_000
        mock_worker._send_inference_result_message.assert_not_called()

    async def test_callback_maps_content_to_controller_clock_on_kubernetes(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
    ) -> None:
        """Phase start is controller time, so worker content must be corrected too."""
        mock_worker._prefill_concurrency_enabled = False
        mock_worker._streaming_coverage_enabled = True
        mock_worker._tracks_clock_offset = True
        mock_worker.credit_return_push_client = AsyncMock()
        monkeypatch.setattr(
            "aiperf.workers.worker.process_clock",
            lambda: MonotonicClock(perf_anchor_ns=0, wall_anchor_ns=10_000_000_000),
        )
        monkeypatch.setattr(
            type(mock_worker.clock_offset_tracker),
            "correction_ns",
            property(lambda _self: 3_000_000_000),
        )
        setup_mock_endpoint(
            mock_worker,
            monkeypatch,
            ParsedResponse(perf_ns=2_000_000_000, data=TextResponseData(text="hi")),
        )
        callback = mock_worker._make_content_callback(sample_credit_context)
        assert callback is not None

        await callback(1, SSEMessage(perf_ns=2_000_000_000))

        assert sample_credit_context.last_streaming_content_ns == 9_000_000_000
        sent = mock_worker.credit_return_push_client.send.await_args.args[0]
        assert isinstance(sent, StreamingContent)
        assert sent.timestamp_ns == 9_000_000_000

    async def test_callback_warmup_does_not_track_profile_coverage(
        self,
        mock_worker: Worker,
    ) -> None:
        mock_worker._prefill_concurrency_enabled = False
        mock_worker._streaming_coverage_enabled = True
        credit_context = TestCreateRequestInfo._warmup_override_credit()
        assert mock_worker._make_content_callback(credit_context) is None

    @pytest.mark.parametrize(
        "payload,has_content",
        [
            param('data: {"object":"chat.completion.chunk","choices":[{"delta":{"content":"hello"}}]}', True, id="text"),
            param('data: {"object":"chat.completion.chunk","choices":[{"delta":{"reasoning_content":"thinking"}}]}', True, id="reasoning"),
            param('data: {"object":"chat.completion.chunk","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"search","arguments":"{}"}}]}}]}', True, id="tool-call"),
            param('data: {"object":"chat.completion.chunk","choices":[{"delta":{"role":"assistant"}}]}', False, id="role"),
            param('data: {"object":"chat.completion.chunk","choices":[],"usage":{"completion_tokens":10}}', False, id="usage"),
            param('data: {"object":"chat.completion.chunk","choices":[{"delta":{},"finish_reason":"stop"}]}', False, id="finish"),
            param(': keepalive', False, id="keepalive"),
            param('data: [DONE]', False, id="done"),
        ],
    )  # fmt: skip
    async def test_callback_counts_only_parsed_content(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        payload: str,
        has_content: bool,
    ) -> None:
        mock_worker._streaming_coverage_enabled = True
        mock_worker._prefill_concurrency_enabled = False
        mock_worker.credit_return_push_client = AsyncMock()
        monkeypatch.setattr(
            mock_worker.inference_client,
            "endpoint",
            ChatEndpoint(mock_worker.model_endpoint),
        )
        callback = mock_worker._make_content_callback(sample_credit_context)
        assert callback is not None

        assert await callback(1, SSEMessage.parse(payload, perf_ns=1)) is False

        assert (
            sample_credit_context.last_streaming_content_ns is not None
        ) is has_content

    def _arm_pending_transport_start(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
        credit_context: CreditContext,
    ) -> asyncio.Future[None]:
        """Coverage and prefill on, with the finite transport-start send still in flight."""
        mock_worker._prefill_concurrency_enabled = True
        mock_worker._streaming_coverage_enabled = True
        mock_worker._tracks_clock_offset = False
        mock_worker.credit_return_push_client = AsyncMock()
        setup_mock_endpoint(
            mock_worker,
            monkeypatch,
            ParsedResponse(perf_ns=2_000_000_000, data=TextResponseData(text="hi")),
        )
        start = asyncio.get_running_loop().create_future()
        mock_worker._transport_start_tasks[_credit_task_key(credit_context.credit)] = (
            start
        )
        return start

    def _sent(self, mock_worker: Worker) -> list[object]:
        return [
            call.args[0]
            for call in mock_worker.credit_return_push_client.send.await_args_list
        ]

    async def test_callback_first_token_waits_for_transport_start(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
    ) -> None:
        """FirstToken keeps main's ordering behind the finite transport-start notice."""
        start = self._arm_pending_transport_start(
            monkeypatch, mock_worker, sample_credit_context
        )
        callback = mock_worker._make_content_callback(sample_credit_context)
        assert callback is not None

        pending = asyncio.create_task(callback(1, SSEMessage(perf_ns=2_000_000_000)))
        for _ in range(5):
            await yield_to_event_loop()
        assert not pending.done()
        assert not any(isinstance(m, FirstToken) for m in self._sent(mock_worker))
        assert sample_credit_context.first_token_sent is False

        start.set_result(None)
        assert await pending is False

        assert [type(m) for m in self._sent(mock_worker)] == [
            StreamingContent,
            FirstToken,
        ]
        assert sample_credit_context.first_token_sent is True

    async def test_callback_streaming_content_not_blocked_by_transport_start(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
    ) -> None:
        """Coverage evidence does not depend on dispatch state, so it is not held."""
        start = self._arm_pending_transport_start(
            monkeypatch, mock_worker, sample_credit_context
        )
        callback = mock_worker._make_content_callback(sample_credit_context)
        assert callback is not None

        pending = asyncio.create_task(callback(1, SSEMessage(perf_ns=2_000_000_000)))
        for _ in range(5):
            await yield_to_event_loop()

        assert sample_credit_context.last_streaming_content_ns is not None
        assert [type(m) for m in self._sent(mock_worker)] == [StreamingContent]
        start.set_result(None)
        await pending


# --- no_request (orchestrator) Credit Tests ---


@pytest.mark.asyncio
class TestNoRequestCredit:
    """Worker short-circuits no_request credits without an HTTP POST."""

    async def test_no_request_credit_skips_send_request_but_returns_credit(
        self, mock_worker
    ):
        credit_context = CreditContext(
            credit=Credit(
                id=42,
                phase=CreditPhase.PROFILING,
                conversation_id="orch-conv",
                x_correlation_id="orch-corr",
                turn_index=0,
                num_turns=1,
                issued_at_ns=1000000,
                no_request=True,
            ),
            drop_perf_ns=2000000,
        )
        mock_worker.inference_client.send_request = AsyncMock()
        mock_worker.credit_return_push_client.send = AsyncMock()

        await mock_worker._on_credit_drop_message_task(credit_context)

        mock_worker.inference_client.send_request.assert_not_called()
        mock_worker.credit_return_push_client.send.assert_awaited_once()
        credit_return = mock_worker.credit_return_push_client.send.call_args.args[0]
        assert credit_return.cancelled is False
        assert credit_return.error is None
        assert credit_return.first_token_sent is False
        assert credit_return.credit.id == 42


class TestHealthMessageStreamChunks:
    """Health reports carry the transport's streamed-chunk count to the watchdog."""

    async def test_create_health_message_reports_transport_stream_chunks(
        self, mock_worker, monkeypatch
    ):
        monkeypatch.setattr(
            mock_worker.inference_client,
            "transport",
            SimpleNamespace(stream_chunks_received=17),
        )
        health = ProcessHealth(
            pid=1, create_time=0.0, uptime=0.0, cpu_usage=0.0, memory_usage=0
        )

        message = mock_worker.create_health_message(health)

        assert message.task_stats.stream_chunks_received == 17
        assert mock_worker.task_stats.stream_chunks_received == 0, (
            "building a health message must not mutate the worker's task stats"
        )

    async def test_create_health_message_tolerates_transport_without_counter(
        self, mock_worker, monkeypatch
    ):
        """A plugin transport written before the counter existed reports 0.

        TransportProtocol is structural, and the health task logs and retries
        on error, so a missing attribute would silently stop health reports.
        """
        monkeypatch.setattr(
            mock_worker.inference_client, "transport", SimpleNamespace()
        )
        health = ProcessHealth(
            pid=1, create_time=0.0, uptime=0.0, cpu_usage=0.0, memory_usage=0
        )

        message = mock_worker.create_health_message(health)

        assert message.task_stats.stream_chunks_received == 0
