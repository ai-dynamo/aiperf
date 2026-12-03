# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import orjson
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
    RecordContext,
    RequestInfo,
    RequestRecord,
    SSEMessage,
    Text,
    TextResponse,
    TextResponseData,
    Turn,
)
from aiperf.common.monotonic_clock import process_clock
from aiperf.config.phases import ConcurrencyPhase
from aiperf.credit.structs import Credit, CreditContext
from aiperf.dataset.memory_map_utils import PayloadTurnData
from aiperf.endpoints.decisions import OpenAIDecisionsEndpoint, SystemOneEndpoint
from aiperf.endpoints.openai_chat import ChatEndpoint
from aiperf.endpoints.openai_responses import ResponsesEndpoint
from aiperf.plugin.enums import EndpointType
from aiperf.workers.inference_client import InferenceClient
from aiperf.workers.session_manager import UserSession
from aiperf.workers.worker import (
    Worker,
    _is_terminal_context_overflow,
    _phase_needs_first_token_callback,
)
from tests.harness.fake_communication import FakeCommunication as FakeCommunication
from tests.harness.fake_service_manager import FakeServiceManager as FakeServiceManager
from tests.harness.fake_tokenizer import FakeTokenizer
from tests.harness.fake_transport import FakeTransport as FakeTransport
from tests.unit.endpoints.conftest import create_model_endpoint, create_request_info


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
    @pytest.mark.parametrize(
        "endpoint_type", [EndpointType.DECISIONS, EndpointType.SYSTEMONE]
    )
    async def test_decision_warmup_preserves_authored_body(
        self, mock_worker: Worker, endpoint_type: EndpointType
    ) -> None:
        mock_worker.model_endpoint = create_model_endpoint(endpoint_type)
        body = (
            {
                "model": "m",
                "input": "evidence",
                "questions": [{"type": "predicate", "instructions": "Useful?"}],
            }
            if endpoint_type == EndpointType.DECISIONS
            else {
                "model": "m",
                "state": "evidence",
                "questions": {"q": {"type": "noul"}},
            }
        )
        original = Turn(raw_payload=body)
        request = mock_worker._create_request_info(
            x_request_id="warmup",
            credit_context=self._warmup_override_credit(),
            turns=[original],
        )
        assert request.turns[-1] is original
        assert request.turns[-1].raw_payload == body
        assert request.turns[-1].max_tokens is None

    @pytest.mark.parametrize("preformatted", [True, False])
    @pytest.mark.parametrize("agent_depth,max_tokens_override", [(1, None), (0, 1)])
    @pytest.mark.parametrize(
        "raw_payload",
        [
            param(None, id="structured-turn"),
            param({}, id="empty-raw-payload"),
            param({"model": "fleet/serving-alias", "messages": []}, id="raw-serving-alias"),
        ],
    )  # fmt: skip
    async def test_session_path_preserves_replay_tokenizer_hint(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        preformatted: bool,
        agent_depth: int,
        max_tokens_override: int | None,
        raw_payload: dict | None,
    ) -> None:
        mock_worker._is_payload_bytes = preformatted
        mock_worker._dataset_client = AsyncMock()
        mock_worker._dataset_client.get_payload_turn.return_value = PayloadTurnData(
            payload_bytes=b'{"model":"fleet/serving-alias","messages":[]}'
        )
        credit_context = CreditContext(
            credit=replace(
                sample_credit_context.credit,
                agent_depth=agent_depth,
                max_tokens_override=max_tokens_override,
            ),
            drop_perf_ns=0,
        )
        turn = Turn(
            model="fleet/serving-alias", source_kind="custom", raw_payload=raw_payload
        )
        session = UserSession(
            x_correlation_id="session-correlation",
            num_turns=1,
            conversation=Conversation(conversation_id="replay", turns=[turn]),
        )
        session.advance_turn(0)
        assert not await mock_worker._try_payload_bytes_fast_path(
            credit_context=credit_context,
            x_request_id="request-id",
            first_token_callback=None,
        )
        mock_worker._dataset_client.get_payload_turn.assert_not_awaited()
        request_info = mock_worker._create_request_info(
            x_request_id="request-id", credit_context=credit_context, session=session
        )
        assert request_info.tokenizer_model_name == (
            "fleet/serving-alias"
            if not preformatted and raw_payload is None
            else mock_worker.model_endpoint.primary_model_name
        )
        assert request_info.turns[-1].model == "fleet/serving-alias"

    @pytest.mark.parametrize("raw_payload", [None, {"model": "wire-alias"}])
    async def test_distinct_authored_model_is_retained_as_tokenizer_fallback(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        raw_payload: dict | None,
    ) -> None:
        mock_worker._is_payload_bytes = False
        turn = Turn(model="configured-secondary", raw_payload=raw_payload)

        request = mock_worker._create_request_info(
            x_request_id="request-id",
            credit_context=sample_credit_context,
            turns=[turn],
        )

        assert request.tokenizer_model_name == "configured-secondary"
        assert request.turns[-1] is turn

    @pytest.mark.parametrize(
        "endpoint_type",
        [
            endpoint_type
            for endpoint_type in EndpointType
            if endpoint_type not in {EndpointType.DECISIONS, EndpointType.SYSTEMONE}
        ],
    )
    @pytest.mark.parametrize("raw_payload", [False, True], ids=["formatted", "raw"])
    async def test_create_request_info_overrides_only_outgoing_turn(
        self,
        mock_worker: Worker,
        endpoint_type: EndpointType,
        raw_payload: bool,
    ) -> None:
        mock_worker.model_endpoint = create_model_endpoint(endpoint_type)
        original = Turn(
            max_tokens=4096,
            raw_payload={"model": "m", "max_tokens": 4096} if raw_payload else None,
        )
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
        if raw_payload:
            assert request_info.turns[-1].raw_payload["max_tokens"] == 1
            assert original.raw_payload["max_tokens"] == 4096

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

    async def test_request_error_is_recorded_on_credit_context(
        self, mock_worker, sample_credit_context
    ):
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        mock_worker._dataset_client.get_payload_turn.return_value = PayloadTurnData(
            payload_bytes=b'{"p": 1}'
        )

        error_record = RequestRecord(
            timestamp_ns=1,
            start_perf_ns=1,
            end_perf_ns=2,
            error=ErrorDetails(message="boom", type="TestError"),
        )
        mock_worker.inference_client.send_request = AsyncMock(return_value=error_record)
        mock_worker._send_inference_result_message = AsyncMock()
        mock_worker._process_credit_with_session = AsyncMock()

        handled = await mock_worker._try_payload_bytes_fast_path(
            sample_credit_context, "x-req-4", None
        )

        assert handled is True
        assert sample_credit_context.error == error_record.error
        assert sample_credit_context.record_emitted is True
        mock_worker._send_inference_result_message.assert_awaited_once_with(
            error_record
        )
        sent_request_info = mock_worker.inference_client.send_request.call_args.args[0]
        assert sent_request_info.payload_bytes == b'{"p": 1}'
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

    @pytest.mark.parametrize("tokenizer_model_name", [None, "configured-secondary"])
    async def test_fast_path_turn_carries_max_tokens_and_timestamp(
        self, mock_worker, sample_credit_context, tokenizer_model_name: str | None
    ):
        """PAYLOAD_BYTES fast path must hoist turn scalars (max_tokens, timestamp, source_kind, audio_duration_seconds) for metric enrichment, else OSL-mismatch, schedule-lag, and audio-duration/RTFx metrics go silent and every record is attributed to the run-level label."""
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        payload = b'{"model":"fleet/internal-gpt2","messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
        mock_worker._dataset_client.get_payload_turn.return_value = PayloadTurnData(
            payload_bytes=payload,
            model="fleet/internal-gpt2",
            tokenizer_model_name=tokenizer_model_name,
            max_tokens=64,
            timestamp=1234.5,
            source_kind="coding",
            audio_duration_seconds=30.0,
            num_choices=2,
        )

        success_record = RequestRecord(
            timestamp_ns=1,
            start_perf_ns=sample_credit_context.drop_perf_ns + 1,
            end_perf_ns=sample_credit_context.drop_perf_ns + 2,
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
        assert sent_request_info.turns[0].model == "fleet/internal-gpt2"
        assert sent_request_info.turns[0].max_tokens == 64
        assert sent_request_info.turns[0].timestamp == 1234.5
        assert sent_request_info.turns[0].source_kind == "coding"
        assert sent_request_info.turns[0].audio_duration_seconds == 30.0
        assert sent_request_info.source_kind == "coding"
        assert sent_request_info.num_choices == 2
        assert sent_request_info.tokenizer_model_name == (
            tokenizer_model_name or mock_worker.model_endpoint.primary_model_name
        )
        InferenceClient._finalize_request_record(
            mock_worker.inference_client,
            record=success_record,
            request_info=sent_request_info,
        )
        restored = RequestRecord.model_validate_json(success_record.model_dump_json())
        assert restored.model_name == "fleet/internal-gpt2"
        assert type(restored.request_info) is RecordContext
        assert restored.request_info.tokenizer_model_name == (
            tokenizer_model_name or mock_worker.model_endpoint.primary_model_name
        )
        assert restored.request_info.source_kind == "coding"

    @pytest.mark.parametrize("tokenizer_model_name", [None, "configured-secondary"])
    @pytest.mark.parametrize("agent_depth,max_tokens_override", [(1, None), (0, 1)])
    async def test_retrieve_conversation_for_session_restores_scalars(
        self,
        mock_worker,
        sample_credit_context,
        tokenizer_model_name: str | None,
        agent_depth: int,
        max_tokens_override: int | None,
    ):
        """Session-path reconstruction must restore max_tokens, timestamp, source_kind, and audio_duration_seconds."""
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        mock_worker._dataset_client.get_payload_turn.return_value = PayloadTurnData(
            payload_bytes=b'{"model":"session-model","max_completion_tokens":32,"messages":[]}',
            model="session-model",
            tokenizer_model_name=tokenizer_model_name,
            max_tokens=32,
            timestamp=99,
            source_kind="math",
            audio_duration_seconds=45.0,
        )
        mock_worker.session_manager = MagicMock()
        mock_worker.session_manager.default_context_mode = None
        sample_credit_context.credit = replace(
            sample_credit_context.credit,
            agent_depth=agent_depth,
            max_tokens_override=max_tokens_override,
        )
        assert not await mock_worker._try_payload_bytes_fast_path(
            sample_credit_context, "request-id", None
        )
        mock_worker._dataset_client.get_payload_turn.assert_not_awaited()

        conversation = await mock_worker._retrieve_conversation_for_session(
            credit_context=sample_credit_context
        )

        assert len(conversation.turns) == 1
        assert conversation.turns[0].model == (tokenizer_model_name or "session-model")
        assert conversation.turns[0].max_tokens == 32
        assert conversation.turns[0].timestamp == 99
        assert conversation.turns[0].source_kind == "math"
        assert conversation.turns[0].audio_duration_seconds == 45.0
        assert conversation.turns[0].raw_payload == {
            "model": "session-model",
            "max_completion_tokens": 32,
            "messages": [],
        }
        request = mock_worker._create_request_info(
            x_request_id="request-id",
            credit_context=sample_credit_context,
            turns=conversation.turns,
        )
        assert request.tokenizer_model_name == (
            tokenizer_model_name or mock_worker.model_endpoint.primary_model_name
        )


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

    def _prepare_session_result(
        self,
        mock_worker: Worker,
        monkeypatch: pytest.MonkeyPatch,
        credit_context: CreditContext,
    ) -> tuple[UserSession, RequestRecord, Mock, AsyncMock]:
        endpoint = ChatEndpoint(create_model_endpoint(EndpointType.CHAT))
        session = self._chaining_session()
        request = create_request_info(endpoint.model_endpoint)
        request.payload_bytes = b'{"model":"test-model","messages":[]}'
        response = {
            "object": "chat.completion",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "OK"},
                    "finish_reason": "length",
                }
            ],
        }
        record = RequestRecord(
            request_info=request,
            status=200,
            timestamp_ns=1001,
            start_perf_ns=100,
            end_perf_ns=300,
            response_body_eof_perf_ns=250,
            responses=[TextResponse(perf_ns=200, text=orjson.dumps(response).decode())],
        )
        monkeypatch.setattr(mock_worker.inference_client, "endpoint", endpoint)
        monkeypatch.setattr(
            mock_worker.inference_client, "send_request", AsyncMock(return_value=record)
        )
        monkeypatch.setattr(
            mock_worker.session_manager, "get", Mock(return_value=session)
        )
        monkeypatch.setattr(
            mock_worker, "_create_request_info", Mock(return_value=request)
        )
        monkeypatch.setattr(
            mock_worker, "_try_payload_bytes_fast_path", AsyncMock(return_value=False)
        )
        emitted = Mock(wraps=mock_worker._send_inference_result_message)
        monkeypatch.setattr(mock_worker, "_send_inference_result_message", emitted)
        monkeypatch.setattr(
            mock_worker.inference_results_push_client, "push", AsyncMock()
        )
        returned = AsyncMock()
        monkeypatch.setattr(mock_worker.credit_return_push_client, "send", returned)
        credit_context.transport_eof_wall_ns = 1250
        credit_context.transport_eof_perf_ns = 250
        credit_context.transport_eof_correction_ns = 10
        credit_context.transport_eof_clock_offset_spread_ns = 2
        return session, record, emitted, returned

    @pytest.mark.parametrize(
        "failure",
        [
            param("success", id="success"),
            param("malformed-chat", id="malformed-chat"),
            param("store-response", id="store-response"),
            param("extract-id", id="extract-id"),
            param("stored-flag", id="stored-flag"),
            param("metrics", id="metrics"),
            param("truncation", id="truncation"),
            param("partial-error", id="partial-error"),
        ],
    )  # fmt: skip
    async def test_session_finalization_preserves_record_and_error_eof_policy(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
        failure: str,
    ) -> None:
        session, record, emitted, returned = self._prepare_session_result(
            mock_worker, monkeypatch, sample_credit_context
        )
        sample_credit_context.credit = replace(
            sample_credit_context.credit, num_turns=2
        )
        mock_worker._end_conversation_on_truncation = True
        session.num_turns = 2
        session.conversation.turns = [
            *session.conversation.turns,
            Turn(raw_messages=[{"role": "user", "content": "NEXT"}]),
        ]
        session.store_response_id("resp_good", system_prompt_in_history=True)
        endpoint = mock_worker.inference_client.endpoint
        monkeypatch.setattr(
            endpoint, "extract_response_id", Mock(return_value="resp_new")
        )
        monkeypatch.setattr(
            endpoint,
            "stored_history_has_system_prompt",
            Mock(return_value=False),
            raising=False,
        )
        if failure == "malformed-chat":
            response = {
                "object": "chat.completion",
                "choices": [{"message": {"role": "assistant", "tool_calls": [None]}}],
            }
            record.responses = [
                TextResponse(perf_ns=200, text=orjson.dumps(response).decode())
            ]
        elif failure == "partial-error":
            record.error = ErrorDetails(
                message="partial response", type="PartialResponseError"
            )
            record.responses = [
                TextResponse(
                    perf_ns=200 + index,
                    text=orjson.dumps(
                        {
                            "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {"content": content}}],
                        }
                    ).decode(),
                )
                for index, content in enumerate(["Partial ", "assistant"])
            ]
        elif failure != "success":
            target, method = {
                "store-response": (session, "store_response"),
                "extract-id": (
                    mock_worker.inference_client.endpoint,
                    "extract_response_id",
                ),
                "stored-flag": (endpoint, "stored_history_has_system_prompt"),
                "metrics": (mock_worker, "_populate_response_metrics"),
                "truncation": (mock_worker, "_detect_ended_on_truncation"),
            }[failure]
            monkeypatch.setattr(target, method, Mock(side_effect=RuntimeError(failure)))
        original_error = record.error
        original = record.model_dump(exclude={"error", "response_body_eof_perf_ns"})
        emitted_eof_state = []
        emitted_error_state: list[tuple[str | None, str] | None] = []

        async def capture_emitted_eof(emitted_record: RequestRecord) -> None:
            emitted_eof_state.append(emitted_record.response_body_eof_perf_ns)
            error = emitted_record.error
            emitted_error_state.append(
                (error.type, error.message) if error is not None else None
            )
            await Worker._send_inference_result_message(mock_worker, emitted_record)

        emitted.side_effect = capture_emitted_eof

        await mock_worker._on_credit_drop_message_task(sample_credit_context)

        emitted.assert_called_once_with(record)
        assert emitted.call_args.args[0] is record
        assert (
            record.model_dump(exclude={"error", "response_body_eof_perf_ns"})
            == original
        )
        assert (record.error is None) == (failure == "success")
        if failure == "partial-error":
            assert record.error is original_error
            assert returned.call_args.args[0].error == str(original_error)
            assert "partial response" in returned.call_args.args[0].error
        assert sample_credit_context.error is record.error
        assert emitted_eof_state == [250 if failure == "success" else None]
        if failure == "success":
            assert emitted_error_state == [None]
        elif failure == "partial-error":
            assert emitted_error_state == [("PartialResponseError", "partial response")]
        elif failure == "malformed-chat":
            assert emitted_error_state == [("AttributeError", record.error.message)]
        else:
            assert emitted_error_state == [
                ("RuntimeError", f"RuntimeError({failure!r})")
            ]
        assert (
            record.response_body_eof_perf_ns,
            sample_credit_context.transport_eof_wall_ns,
            sample_credit_context.transport_eof_perf_ns,
            sample_credit_context.transport_eof_correction_ns,
            sample_credit_context.transport_eof_clock_offset_spread_ns,
        ) == ((250, 1250, 250, 10, 2) if failure == "success" else (None,) * 5)
        assert sample_credit_context.record_emitted is True
        assert (
            mock_worker.task_stats.total,
            mock_worker.task_stats.completed,
            mock_worker.task_stats.failed,
        ) == (1, int(failure == "success"), int(failure != "success"))
        returned.assert_awaited_once()
        assert returned.call_args.args[0].error == (
            str(record.error) if record.error else None
        )
        if failure != "success":
            diagnostic = (
                "partial response"
                if failure == "partial-error"
                else "object has no attribute"
                if failure == "malformed-chat"
                else failure
            )
            assert diagnostic in record.error.message
            assert diagnostic in returned.call_args.args[0].error
        assert returned.call_args.args[0].transport_eof_perf_ns == (
            250 if failure == "success" else None
        )
        assert sample_credit_context.ended_on_truncation == (failure == "success")
        assert returned.call_args.args[0].ended_on_truncation == (failure == "success")
        assert session.previous_response_id == (
            "resp_new" if failure == "success" else "resp_good"
        )
        assert session.system_prompt_in_stored_history == (failure != "success")
        if failure in {"success", "partial-error"}:
            assert len(session.turn_list) == 2
            assert session.turn_list[-1].role == "assistant"
            assert session.turn_list[-1].texts[0].contents == [
                "Partial assistant" if failure == "partial-error" else "OK"
            ]
        else:
            assert session.turn_list == [session.conversation.turns[0]]
        prefix = list(session.turn_list)
        session.advance_turn(1)
        next_request = Worker._create_request_info(
            mock_worker,
            session=session,
            credit_context=sample_credit_context,
            x_request_id="next-request",
        )
        assert next_request.previous_response_id == session.previous_response_id
        assert (
            next_request.system_prompt_in_stored_history
            == session.system_prompt_in_stored_history
        )
        assert next_request.turns == [*prefix, session.conversation.turns[1]]

    @pytest.mark.parametrize(
        "malformed", [param(False, id="success"), param(True, id="late-validation-error")]
    )  # fmt: skip
    async def test_raw_validation_preserves_record_and_error_eof_policy(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
        malformed: bool,
    ) -> None:
        _, record, emitted, returned = self._prepare_session_result(
            mock_worker, monkeypatch, sample_credit_context
        )
        endpoint = OpenAIDecisionsEndpoint(
            create_model_endpoint(EndpointType.DECISIONS)
        )
        payload = orjson.dumps(
            {
                "model": "test-model",
                "input": "evidence",
                "questions": [{"type": "predicate", "instructions": "Useful?"}],
            }
        )
        record.request_info.payload_bytes = payload
        record.request_info.num_choices = 1
        record.request_info.tokenizer_model_name = (
            mock_worker.model_endpoint.primary_model_name
        )
        response = {
            "model": "test-model",
            "answers": [] if malformed else [{"type": "predicate", "probability": 0.8}],
        }
        record.responses = [
            TextResponse(perf_ns=200, text=orjson.dumps(response).decode())
        ]
        monkeypatch.setattr(mock_worker.inference_client, "endpoint", endpoint)
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        mock_worker._dataset_client.get_payload_turn.return_value = PayloadTurnData(
            payload_bytes=payload
        )
        original = record.model_dump(exclude={"error", "response_body_eof_perf_ns"})
        emitted_eof_state = []
        emitted_parsed_responses: list[tuple[ParsedResponse, ...] | None] = []
        emitted_error_state: list[tuple[str | None, str] | None] = []

        async def capture_emitted_eof(emitted_record: RequestRecord) -> None:
            error = emitted_record.error
            emitted_error_state.append(
                (error.type, error.message) if error is not None else None
            )
            emitted_parsed_responses.append(
                None
                if emitted_record._parsed_responses_cache is None
                else tuple(emitted_record._parsed_responses_cache)
            )
            emitted_eof_state.append(
                (
                    emitted_record.response_body_eof_perf_ns,
                    sample_credit_context.transport_eof_wall_ns,
                    sample_credit_context.transport_eof_perf_ns,
                    sample_credit_context.transport_eof_correction_ns,
                    sample_credit_context.transport_eof_clock_offset_spread_ns,
                    sample_credit_context.ended_on_truncation,
                )
            )
            await Worker._send_inference_result_message(mock_worker, emitted_record)

        emitted.side_effect = capture_emitted_eof

        assert await Worker._try_payload_bytes_fast_path(
            mock_worker, sample_credit_context, "x-req", None
        )
        await mock_worker._send_ordered_credit_return(sample_credit_context)

        emitted.assert_called_once_with(record)
        assert emitted.call_args.args[0] is record
        assert (
            record.model_dump(exclude={"error", "response_body_eof_perf_ns"})
            == original
        )
        assert (record.error is not None) == malformed
        if malformed:
            assert "Missing decision answers" in str(record.error)
        assert sample_credit_context.error is record.error
        assert emitted_eof_state == [
            (*((None,) * 5 if malformed else (250, 1250, 250, 10, 2)), False)
        ]
        if malformed:
            (error,) = emitted_error_state
            assert error is not None
            assert error[0] == "ValueError"
            assert "Missing decision answers" in error[1]
            assert emitted_parsed_responses == [()]
        else:
            assert emitted_error_state == [None]
            (parsed_responses,) = emitted_parsed_responses
            assert parsed_responses is not None
            assert len(parsed_responses) == 1
            assert isinstance(parsed_responses[0], ParsedResponse)
        assert (
            record.response_body_eof_perf_ns,
            sample_credit_context.transport_eof_wall_ns,
            sample_credit_context.transport_eof_perf_ns,
            sample_credit_context.transport_eof_correction_ns,
            sample_credit_context.transport_eof_clock_offset_spread_ns,
        ) == ((None,) * 5 if malformed else (250, 1250, 250, 10, 2))
        assert (
            mock_worker.task_stats.total,
            mock_worker.task_stats.completed,
            mock_worker.task_stats.failed,
        ) == (1, int(not malformed), int(malformed))
        assert sample_credit_context.record_emitted is True
        returned.assert_awaited_once()
        if malformed:
            assert "Missing decision answers" in returned.call_args.args[0].error
        else:
            assert returned.call_args.args[0].error is None
        assert returned.call_args.args[0].transport_eof_perf_ns == (
            None if malformed else 250
        )

    @pytest.mark.parametrize(
        "failure", [param("malformed-chat", id="malformed-chat"), param("metrics", id="metrics"), param("truncation", id="truncation"), param("transport-error", id="preserve-transport-error")]
    )  # fmt: skip
    async def test_raw_processing_failure_preserves_original_record(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
        failure: str,
    ) -> None:
        _, record, emitted, returned = self._prepare_session_result(
            mock_worker, monkeypatch, sample_credit_context
        )
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        mock_worker._dataset_client.get_payload_turn.return_value = PayloadTurnData(
            payload_bytes=record.request_info.payload_bytes
        )
        monkeypatch.setattr(
            mock_worker,
            "_try_payload_bytes_fast_path",
            Worker._try_payload_bytes_fast_path.__get__(mock_worker),
        )
        record.request_info.num_choices = 1
        transport_error = ErrorDetails(
            code=503, type="TransportError", message="upstream unavailable"
        )
        record.request_info.tokenizer_model_name = (
            mock_worker.model_endpoint.primary_model_name
        )
        failing_hook = Mock(side_effect=RuntimeError(failure))
        if failure == "malformed-chat":
            response = {
                "object": "chat.completion",
                "choices": [{"message": {"role": "assistant", "tool_calls": [None]}}],
            }
            record.responses = [
                TextResponse(perf_ns=200, text=orjson.dumps(response).decode())
            ]
        else:
            if failure == "transport-error":
                record.error = transport_error
            method = (
                "_detect_ended_on_truncation"
                if failure == "truncation"
                else "_populate_response_metrics"
            )
            monkeypatch.setattr(mock_worker, method, failing_hook)
        original = record.model_dump(exclude={"error", "response_body_eof_perf_ns"})
        emitted_eof_state: list[int | None] = []
        emitted_error_state: list[tuple[str | None, str] | None] = []

        async def capture_emitted_eof(emitted_record: RequestRecord) -> None:
            emitted_eof_state.append(emitted_record.response_body_eof_perf_ns)
            error = emitted_record.error
            emitted_error_state.append(
                (error.type, error.message) if error is not None else None
            )
            await Worker._send_inference_result_message(mock_worker, emitted_record)

        emitted.side_effect = capture_emitted_eof

        await mock_worker._on_credit_drop_message_task(sample_credit_context)

        if failure != "malformed-chat":
            failing_hook.assert_called_once_with(sample_credit_context, record)
        emitted.assert_called_once_with(record)
        assert emitted.call_args.args[0] is record
        assert (
            record.model_dump(exclude={"error", "response_body_eof_perf_ns"})
            == original
        )
        assert record.error is not None
        diagnostic = (
            "upstream unavailable"
            if failure == "transport-error"
            else "object has no attribute"
            if failure == "malformed-chat"
            else failure
        )
        assert diagnostic in record.error.message
        if failure == "transport-error":
            assert record.error is transport_error
        assert sample_credit_context.error is record.error
        assert emitted_eof_state == [None]
        if failure == "transport-error":
            assert emitted_error_state == [("TransportError", "upstream unavailable")]
        elif failure == "malformed-chat":
            assert emitted_error_state == [("AttributeError", record.error.message)]
        else:
            assert emitted_error_state == [
                ("RuntimeError", f"RuntimeError({failure!r})")
            ]
        assert record.response_body_eof_perf_ns is None
        assert sample_credit_context.transport_eof_perf_ns is None
        assert sample_credit_context.ended_on_truncation is False
        assert sample_credit_context.record_emitted is True
        assert (
            mock_worker.task_stats.total,
            mock_worker.task_stats.completed,
            mock_worker.task_stats.failed,
        ) == (1, 0, 1)
        returned.assert_awaited_once()
        assert returned.call_args.args[0].error == str(record.error)
        assert diagnostic in returned.call_args.args[0].error
        assert returned.call_args.args[0].ended_on_truncation is False
        assert returned.call_args.args[0].transport_eof_perf_ns is None

    @pytest.mark.parametrize(
        "stage", [param("_populate_response_metrics", id="metrics"), param("_detect_ended_on_truncation", id="truncation")]
    )  # fmt: skip
    async def test_raw_processing_cancellation_propagates(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
        stage: str,
    ) -> None:
        _, record, emitted, _ = self._prepare_session_result(
            mock_worker, monkeypatch, sample_credit_context
        )
        mock_worker._is_payload_bytes = True
        mock_worker._dataset_client = AsyncMock()
        mock_worker._dataset_client.get_payload_turn.return_value = PayloadTurnData(
            payload_bytes=record.request_info.payload_bytes
        )
        monkeypatch.setattr(
            mock_worker, stage, Mock(side_effect=asyncio.CancelledError())
        )

        with pytest.raises(asyncio.CancelledError):
            await Worker._try_payload_bytes_fast_path(
                mock_worker, sample_credit_context, "x-req", None
            )

        emitted.assert_not_called()
        assert record.error is None
        assert sample_credit_context.record_emitted is False
        assert (
            mock_worker.task_stats.total,
            mock_worker.task_stats.completed,
            mock_worker.task_stats.failed,
        ) == (1, 0, 0)

    async def test_session_finalization_failure_preserves_transport_error(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _, record, emitted, returned = self._prepare_session_result(
            mock_worker, monkeypatch, sample_credit_context
        )
        error = ErrorDetails(
            code=503, type="TransportError", message="upstream unavailable"
        )
        record.error = error
        finalizer = Mock(side_effect=RuntimeError("finalization failed"))
        monkeypatch.setattr(mock_worker, "_finalize_session_response", finalizer)
        emitted_error_state: list[tuple[str | None, str] | None] = []

        async def capture_emitted_error(emitted_record: RequestRecord) -> None:
            emitted_error = emitted_record.error
            emitted_error_state.append(
                (emitted_error.type, emitted_error.message)
                if emitted_error is not None
                else None
            )
            await Worker._send_inference_result_message(mock_worker, emitted_record)

        emitted.side_effect = capture_emitted_error

        await mock_worker._on_credit_drop_message_task(sample_credit_context)

        finalizer.assert_called_once()
        assert emitted.call_count == 1
        assert emitted.call_args.args[0] is record
        assert emitted_error_state == [("TransportError", "upstream unavailable")]
        assert record.error is error
        assert sample_credit_context.error is error
        assert returned.call_args.args[0].error == str(error)
        assert (
            mock_worker.task_stats.total,
            mock_worker.task_stats.completed,
            mock_worker.task_stats.failed,
        ) == (1, 0, 1)

    @pytest.mark.parametrize(
        "stage", [param("_finalize_session_response", id="finalizer"), param("_populate_response_metrics", id="metrics"), param("_detect_ended_on_truncation", id="truncation")]
    )  # fmt: skip
    async def test_session_finalization_cancellation_propagates(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
        stage: str,
    ) -> None:
        session, record, emitted, _ = self._prepare_session_result(
            mock_worker, monkeypatch, sample_credit_context
        )
        session.store_response_id("resp_good", system_prompt_in_history=True)
        monkeypatch.setattr(
            mock_worker,
            stage,
            Mock(side_effect=asyncio.CancelledError()),
        )

        with pytest.raises(asyncio.CancelledError):
            await mock_worker._process_credit_with_session(
                sample_credit_context, "x-req", "test-corr", None
            )

        emitted.assert_not_called()
        assert record.error is None
        assert sample_credit_context.record_emitted is False
        assert session.previous_response_id == "resp_good"
        assert session.system_prompt_in_stored_history is True
        assert session.turn_list == [session.conversation.turns[0]]

    @pytest.mark.parametrize("dialect", ["decisions", "systemone"])
    @pytest.mark.parametrize("malformed", [False, True])
    async def test_session_validation_precedes_record_emission_and_statistics(
        self,
        mock_worker: Worker,
        sample_credit_context: CreditContext,
        monkeypatch: pytest.MonkeyPatch,
        dialect: str,
        malformed: bool,
    ) -> None:
        endpoint_type = (
            SystemOneEndpoint if dialect == "systemone" else OpenAIDecisionsEndpoint
        )
        endpoint = endpoint_type(create_model_endpoint(dialect))
        body = {
            "model": "test-model",
            "input": "evidence",
            "questions": [{"type": "predicate", "instructions": "Useful?"}],
        }
        response = {
            "model": "test-model",
            "answers": [{"type": "predicate", "probability": 0.8}],
        }
        if dialect == "systemone":
            body = {
                "model": "test-model",
                "state": "evidence",
                "questions": {"q": {"type": "noul"}},
            }
            response["answers"] = {"q": {"type": "noul", "noul": 0.8}}
        if malformed:
            response["answers"] = {} if dialect == "systemone" else []
        record = RequestRecord(
            timestamp_ns=1, start_perf_ns=1, end_perf_ns=2, status=200
        )
        record.request_info = create_request_info(endpoint.model_endpoint)
        record.request_info.payload_bytes = orjson.dumps(body)
        record.responses = [
            TextResponse(perf_ns=2, text=orjson.dumps(response).decode())
        ]
        monkeypatch.setattr(mock_worker.inference_client, "endpoint", endpoint)
        monkeypatch.setattr(
            mock_worker.inference_client, "send_request", AsyncMock(return_value=record)
        )
        monkeypatch.setattr(
            mock_worker.session_manager,
            "get",
            Mock(return_value=self._chaining_session()),
        )
        monkeypatch.setattr(
            mock_worker, "_create_request_info", Mock(return_value=record.request_info)
        )
        process_responses = Mock(wraps=endpoint.process_responses)
        monkeypatch.setattr(endpoint, "process_responses", process_responses)
        send_record = mock_worker._send_inference_result_message
        emitted_errors: list[tuple[str | None, str] | None] = []
        emitted_parsed_responses: list[tuple[ParsedResponse, ...] | None] = []

        async def capture_emitted_error(record: RequestRecord) -> None:
            error = record.error
            emitted_errors.append(
                (error.type, error.message) if error is not None else None
            )
            emitted_parsed_responses.append(
                None
                if record._parsed_responses_cache is None
                else tuple(record._parsed_responses_cache)
            )
            await send_record(record)

        monkeypatch.setattr(
            mock_worker, "_send_inference_result_message", capture_emitted_error
        )
        monkeypatch.setattr(
            mock_worker.inference_results_push_client, "push", AsyncMock()
        )
        send_return = AsyncMock()
        monkeypatch.setattr(mock_worker.credit_return_push_client, "send", send_return)

        await mock_worker._process_credit_with_session(
            sample_credit_context, "x-req", "test-corr", None
        )
        await mock_worker._send_ordered_credit_return(sample_credit_context)
        returned = send_return.call_args.args[0]

        assert mock_worker.task_stats.total == 1
        assert mock_worker.task_stats.completed == int(not malformed)
        assert mock_worker.task_stats.failed == int(malformed)
        assert sample_credit_context.record_emitted is True
        process_responses.assert_called_once_with(record, capture_assistant_turn=True)
        if malformed:
            (error,) = emitted_errors
            assert error is not None
            assert error[0] == "ValueError"
            assert "Missing decision answers" in error[1]
            assert emitted_parsed_responses == [()]
            assert record.error is not None
            assert sample_credit_context.error is record.error
            assert record._parsed_responses_cache == []
            assert returned.error is not None
            assert "Missing decision answers" in returned.error
        else:
            assert emitted_errors == [None]
            (parsed_responses,) = emitted_parsed_responses
            assert parsed_responses is not None
            assert len(parsed_responses) == 1
            assert isinstance(parsed_responses[0], ParsedResponse)
            assert record.error is None
            assert sample_credit_context.error is None
            assert len(record._parsed_responses_cache) == 1
            assert returned.error is None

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
class TestMakeFirstTokenCallback:
    """Coverage for the REAL Worker._make_first_token_callback factory."""

    async def test_returns_none_when_prefill_concurrency_disabled(
        self, mock_worker, sample_credit_context
    ):
        mock_worker._prefill_concurrency_enabled = False
        assert mock_worker._make_first_token_callback(sample_credit_context) is None

    async def test_callback_skips_meaningless_content(
        self, monkeypatch, mock_worker, sample_credit_context
    ):
        mock_worker._prefill_concurrency_enabled = True
        mock_worker.credit_return_push_client = AsyncMock()
        setup_mock_endpoint(mock_worker, monkeypatch, None)

        callback = mock_worker._make_first_token_callback(sample_credit_context)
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

        callback = mock_worker._make_first_token_callback(sample_credit_context)
        assert callback is not None

        result = await callback(50_000_000, SSEMessage(perf_ns=100_000_000))

        assert result is True
        assert sample_credit_context.first_token_sent is True
        sent = mock_worker.credit_return_push_client.send.call_args.args[0]
        assert sent.credit_id == sample_credit_context.credit.id
        assert sent.phase_index == sample_credit_context.credit.phase_index
        assert sent.ttft_ns == 50_000_000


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
