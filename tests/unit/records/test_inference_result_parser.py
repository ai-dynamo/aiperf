# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import orjson
import pytest
from pytest import param
from tokenizers import Tokenizer as NativeTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from aiperf.common.environment import Environment
from aiperf.common.exceptions import TokenizerError
from aiperf.common.models import (
    ErrorDetails,
    ParsedResponse,
    ReasoningResponseData,
    RequestInfo,
    RequestRecord,
    SpecDecodeAcceptanceRecord,
    Text,
    TextResponse,
    TextResponseData,
    Turn,
    Usage,
)
from aiperf.common.tokenizer import AmbiguousTokenizerNameError
from aiperf.config.tokenizer import TokenizerConfig
from aiperf.endpoints.anthropic_messages import MessagesEndpoint
from aiperf.endpoints.openai_chat import ChatEndpoint
from aiperf.endpoints.openai_completions import CompletionsEndpoint
from aiperf.plugin.enums import EndpointType, PluginType, TransportType
from aiperf.records.inference_result_parser import InferenceResultParser
from aiperf.workers.inference_client import InferenceClient
from tests.harness import mock_plugin
from tests.unit.endpoints.conftest import create_model_endpoint
from tests.unit.records.conftest import (
    create_invalid_record,
    create_test_request_info,
    rebuild_payload_bytes,
)


@pytest.fixture
def request_record(sample_turn):
    """Basic request record for testing with sample turn included."""
    return RequestRecord(
        request_info=create_test_request_info(turns=[sample_turn]),
        model_name="test-model",
    )


@pytest.fixture
def spy_tokenizer():
    """Tokenizer spy that tracks encode() calls and returns word-based counts."""
    tokenizer = MagicMock()
    tokenizer.encode.side_effect = lambda x: list(range(len(x.split())))
    return tokenizer


@pytest.fixture
def server_token_parser(setup_inference_parser):
    """Parser with server token count enabled."""
    setup_inference_parser.run.cfg.endpoint.use_server_token_count = True
    return setup_inference_parser


@pytest.fixture
def per_chunk_usage_parser(setup_inference_parser):
    """Parser with server token count AND per-chunk usage enabled."""
    setup_inference_parser.run.cfg.endpoint.use_server_token_count = True
    setup_inference_parser.run.cfg.endpoint.per_chunk_usage = True
    return setup_inference_parser


def make_parsed_response(
    text: str = "output",
    perf_ns: int = 1000,
    *,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    include_usage: bool = True,
) -> ParsedResponse:
    """Create a ParsedResponse with optional usage data."""
    usage = None
    if include_usage and (prompt_tokens is not None or completion_tokens is not None):
        usage_data: dict = {}
        if prompt_tokens is not None:
            usage_data["prompt_tokens"] = prompt_tokens
        if completion_tokens is not None:
            usage_data["completion_tokens"] = completion_tokens
        if reasoning_tokens is not None:
            usage_data["completion_tokens_details"] = {
                "reasoning_tokens": reasoning_tokens
            }
        usage = Usage(usage_data) if usage_data else None

    return ParsedResponse(
        perf_ns=perf_ns,
        data=TextResponseData(text=text) if text else None,
        usage=usage,
    )


def setup_parser_responses(parser, responses: list[ParsedResponse]) -> None:
    """Configure parser to return specific responses."""
    parser.endpoint.extract_response_data = MagicMock(return_value=responses)


@pytest.mark.asyncio
@pytest.mark.parametrize("apply_chat_template", [False, True])
@pytest.mark.parametrize(
    "source_kind,tokenizer_model,explicit_name,resolved_names,expected_source",
    [
        param("inputs_json", None, None, None, None, id="raw-serving-alias-reuses-configured-tokenizer"),
        param("inputs_json", None, None, {"configured-model": "canonical-configured"}, None, id="raw-unmapped-alias-with-configured-resolution"),
        param("inputs_json", None, None, {"fleet/internal-gpt2": "mapped-tokenizer"}, "mapped-tokenizer", id="explicit-alias-map"),
        param("inputs_json", None, "global-tokenizer", None, "global-tokenizer", id="explicit-global-tokenizer"),
        param("inputs_json", None, "global-tokenizer", {"fleet/internal-gpt2": "mapped-tokenizer"}, "mapped-tokenizer", id="alias-map-before-global-tokenizer"),
        param(None, None, None, None, "fleet/internal-gpt2", id="structured-per-turn-model"),
        param("coding", None, None, None, "fleet/internal-gpt2", id="other-loader-model"),
        param("coding", "configured-model", None, None, None, id="preformatted-hint-with-loadable-alias"),
        param("coding", "configured-model", "global-tokenizer", None, "global-tokenizer", id="explicit-tokenizer-before-hint"),
        param("coding", "configured-model", None, {"fleet/internal-gpt2": "mapped-tokenizer"}, "mapped-tokenizer", id="explicit-alias-map-before-hint"),
    ],
)  # fmt: skip
async def test_requested_model_attribution_is_separate_from_tokenizer_selection(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str | None,
    tokenizer_model: str | None,
    explicit_name: str | None,
    resolved_names: dict[str, str] | None,
    expected_source: str | None,
    apply_chat_template: bool,
) -> None:
    parser = inference_result_parser
    parser.model_endpoint = create_model_endpoint(
        EndpointType.CHAT, model_name="configured-model"
    )
    parser.run.cfg.tokenizer = TokenizerConfig(
        name=explicit_name,
        resolved_names=resolved_names,
        apply_chat_template=apply_chat_template,
    )
    parser.disable_tokenization = False
    cached = MagicMock()
    cached.encode.return_value = [1]
    cached._tokenizer.apply_chat_template.return_value = [1, 2]
    loaded = MagicMock()
    loaded.encode.return_value = [1, 2, 3]
    loaded._tokenizer.apply_chat_template.return_value = [1, 2, 3, 4, 5]
    parser.tokenizers = {"configured-model": cached}
    factory = MagicMock(return_value=loaded)
    if expected_source is None and tokenizer_model is None:
        factory.side_effect = AssertionError(
            "A serving alias is not a tokenizer repository"
        )
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    info = create_test_request_info()
    info.source_kind = source_kind
    info.tokenizer_model_name = tokenizer_model
    info.payload_bytes = orjson.dumps(
        {
            "model": "fleet/internal-gpt2",
            "messages": [{"role": "user", "content": "input"}],
        }
    )
    record = RequestRecord(
        request_info=info,
        model_name="fleet/internal-gpt2",
        status=200,
        timestamp_ns=1,
        start_perf_ns=10,
        end_perf_ns=30,
        responses=[
            TextResponse(
                perf_ns=20,
                text=orjson.dumps(
                    {
                        "object": "chat.completion",
                        "choices": [
                            {"message": {"content": "answer"}, "finish_reason": "stop"}
                        ],
                    }
                ).decode(),
            )
        ],
    )

    record = RequestRecord.model_validate_json(record.model_dump_json())
    result = await parser.parse_request_record(record)

    assert result.request.error is None
    assert result.request.model_name == "fleet/internal-gpt2"
    expected_input, expected_output = (
        (2 if apply_chat_template else 1, 1)
        if expected_source is None
        else (5 if apply_chat_template else 3, 3)
    )
    assert result.token_counts.input == expected_input
    assert result.token_counts.output == expected_output
    selected, unused = (cached, loaded) if expected_source is None else (loaded, cached)
    selected.encode.assert_any_call("answer")
    if apply_chat_template:
        selected._tokenizer.apply_chat_template.assert_called_once()
    else:
        selected.encode.assert_any_call("input")
    unused.encode.assert_not_called()
    unused._tokenizer.apply_chat_template.assert_not_called()
    if expected_source is None:
        factory.assert_not_called()
    else:
        factory.assert_called_once()
        assert factory.call_args.args[0] == expected_source


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "explicit_name,resolved_names,expected_source,expected_count",
    [
        param(None, None, "primary", 1, id="sent-model-before-replay-hint"),
        param("explicit-tokenizer", None, "explicit-tokenizer", 5, id="explicit-tokenizer"),
        param(None, {"primary": "mapped-tokenizer"}, "mapped-tokenizer", 7, id="mapped-tokenizer"),
    ],
)  # fmt: skip
async def test_sent_model_controls_all_token_counts_independent_of_replay_hint(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    explicit_name: str | None,
    resolved_names: dict[str, str] | None,
    expected_source: str,
    expected_count: int,
) -> None:
    parser = inference_result_parser
    parser.model_endpoint = create_model_endpoint(
        EndpointType.CHAT, model_name="primary"
    )
    parser.run.cfg.tokenizer = TokenizerConfig(
        name=explicit_name, resolved_names=resolved_names
    )
    selected = MagicMock()
    selected.encode.return_value = list(range(expected_count))
    factory = MagicMock(return_value=selected)
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    info = create_test_request_info()
    info.tokenizer_model_name = "secondary"
    info.payload_bytes = (
        b'{"model":"primary","messages":[{"role":"user","content":"input"}]}'
    )
    record = RequestRecord(request_info=info, model_name="primary")
    responses = [
        ParsedResponse(
            perf_ns=10,
            data=ReasoningResponseData(content="answer", reasoning="thinking"),
        )
    ]

    counts = await parser._compute_client_side_token_counts(record, responses)

    assert (counts.input, counts.output, counts.reasoning) == (expected_count,) * 3
    factory.assert_called_once()
    assert factory.call_args.args[0] == expected_source


@pytest.mark.asyncio
async def test_raw_wire_alias_uses_replay_tokenizer_not_indexed_secondary(
    inference_result_parser: InferenceResultParser,
) -> None:
    parser = inference_result_parser
    parser.model_endpoint = create_model_endpoint(
        EndpointType.CHAT, model_name="configured-primary"
    )
    secondary = parser.model_endpoint.models.models[0].model_copy(
        update={"name": "indexed-secondary"}
    )
    parser.model_endpoint.models.models = [
        *parser.model_endpoint.models.models,
        secondary,
    ]
    parser.run.cfg.tokenizer = TokenizerConfig()
    primary_tokenizer = MagicMock()
    primary_tokenizer.encode.return_value = [1, 2, 3]
    secondary_tokenizer = MagicMock()
    parser.tokenizers = {
        "configured-primary": primary_tokenizer,
        "indexed-secondary": secondary_tokenizer,
    }
    info = create_test_request_info(turns=[Turn(model="indexed-secondary")])
    info.source_kind = "inputs_json"
    info.tokenizer_model_name = "configured-primary"
    info.payload_bytes = (
        b'{"model":"wire-model-alias","messages":[{"role":"user","content":"input"}]}'
    )
    record = RequestRecord(request_info=info, model_name="wire-model-alias")

    assert await parser.compute_input_token_count(record) == 3

    primary_tokenizer.encode.assert_called_once_with("input")
    secondary_tokenizer.encode.assert_not_called()
    assert record.model_name == "wire-model-alias"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replay_path", ["session", "inputs_json", "preformatted", "inputs_json_bytes"]
)
@pytest.mark.parametrize("tokenizer_kind", ["default", "global", "mapping", "both"])
@pytest.mark.parametrize(
    "requested_model", ["configured-secondary", "mapped-alias", "unmapped-alias"]
)
async def test_request_id_model_override_matches_unmodified_tokenizer_selection(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    replay_path: str,
    tokenizer_kind: str,
    requested_model: str,
) -> None:
    parser = inference_result_parser
    parser.model_endpoint = create_model_endpoint(
        EndpointType.CHAT, model_name="configured-primary"
    )
    parser.model_endpoint.models.models = [
        *parser.model_endpoint.models.models,
        parser.model_endpoint.models.models[0].model_copy(
            update={"name": "configured-secondary"}
        ),
    ]
    parser.model_endpoint.transport = TransportType.HTTP
    request_ids = [f"00000000-0000-4000-8000-{index:012d}" for index in range(3)]
    mappings = {
        "configured-primary": "mapped-primary",
        "configured-secondary": "mapped-secondary",
        "mapped-alias": "explicit-alias-tokenizer",
        **dict.fromkeys(request_ids, "not-the-requested-tokenizer"),
    }
    parser.run.cfg.tokenizer = TokenizerConfig(
        name="global-tokenizer" if tokenizer_kind in ("global", "both") else None,
        resolved_names=mappings if tokenizer_kind in ("mapping", "both") else None,
    )
    parser.disable_tokenization = False
    loaded_sources: dict[str, MagicMock] = {}

    def load_tokenizer(source: str, **_: object) -> MagicMock:
        tokenizer = MagicMock()
        tokenizer.encode.return_value = list(range(len(loaded_sources) + 1))
        loaded_sources[source] = tokenizer
        return tokenizer

    factory = MagicMock(side_effect=load_tokenizer)
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    await parser.configure()
    transport = MagicMock()
    transport.send_request = AsyncMock(side_effect=lambda *_, **__: RequestRecord())
    with patch(
        "aiperf.workers.inference_client.plugins.get_class",
        side_effect=lambda kind, _: (
            ChatEndpoint if kind == PluginType.ENDPOINT else lambda **__: transport
        ),
    ):
        monkeypatch.setattr(Environment.ENDPOINT, "REQUEST_ID_FIELD", None)
        baseline_client = InferenceClient(
            model_endpoint=parser.model_endpoint, service_id="tokenizer-baseline-test"
        )
        monkeypatch.setattr(Environment.ENDPOINT, "REQUEST_ID_FIELD", "model")
        override_client = InferenceClient(
            model_endpoint=parser.model_endpoint, service_id="tokenizer-override-test"
        )
    payload = {
        "model": requested_model,
        "messages": [{"role": "user", "content": "input"}],
    }
    preformatted = replay_path in ("preformatted", "inputs_json_bytes")
    inputs_json = replay_path.startswith("inputs_json")
    fallback_hint = "configured-primary" if preformatted else None
    template = create_test_request_info(
        turns=[
            Turn(
                model=requested_model,
                texts=[Text(contents=["input"])],
                raw_payload=payload if inputs_json else None,
            )
        ]
    )
    template.model_endpoint = parser.model_endpoint
    template.payload_bytes = orjson.dumps(payload) if preformatted else None
    template.source_kind = "inputs_json" if inputs_json else None
    template.tokenizer_model_name = fallback_hint
    responses = [
        ParsedResponse(
            perf_ns=10,
            data=ReasoningResponseData(content="answer", reasoning="thinking"),
        )
    ]
    baseline = await baseline_client.send_request(template.model_copy(deep=True))
    baseline_counts = await parser._compute_client_side_token_counts(
        baseline, responses
    )
    baseline_identity = parser._tokenizer_model_for_record(baseline)
    baseline_keys = set(parser.tokenizers)
    factory.reset_mock()
    for request_id in request_ids:
        info = template.model_copy(deep=True, update={"x_request_id": request_id})
        record = await override_client.send_request(info)
        record = RequestRecord.model_validate_json(record.model_dump_json())

        counts = await parser._compute_client_side_token_counts(record, responses)

        assert record.model_name == request_id
        assert parser._tokenizer_model_for_record(record) == baseline_identity
        assert counts == baseline_counts
        assert set(parser.tokenizers) == baseline_keys
        assert record.request_info.tokenizer_model_name == fallback_hint
        assert record.request_info.pre_override_model_name == requested_model
    factory.assert_not_called()


@pytest.mark.asyncio
async def test_structured_model_fails_closed_when_tokenizer_unavailable(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = inference_result_parser
    parser.model_endpoint = create_model_endpoint(
        EndpointType.CHAT, model_name="configured-model"
    )
    parser.run.cfg.tokenizer = TokenizerConfig()
    configured = MagicMock()
    parser.tokenizers = {"configured-model": configured}
    factory = MagicMock(side_effect=TokenizerError("repository unavailable"))
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    info = create_test_request_info()
    info.source_kind = "coding"
    info.payload_bytes = b'{"messages":[{"role":"user","content":"input"}]}'
    record = RequestRecord(request_info=info, model_name="fleet/serving-alias")

    with pytest.raises(TokenizerError, match="repository unavailable"):
        await parser.compute_input_token_count(record)

    configured.encode.assert_not_called()
    assert record.model_name == "fleet/serving-alias"
    factory.assert_called_once()
    assert factory.call_args.args[0] == "fleet/serving-alias"


@pytest.mark.asyncio
async def test_structured_serving_alias_retries_tokenizer_after_temporary_failure(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = inference_result_parser
    parser.model_endpoint = create_model_endpoint(
        EndpointType.CHAT, model_name="configured-model"
    )
    parser.run.cfg.tokenizer = TokenizerConfig()
    configured = MagicMock()
    recovered = MagicMock()
    recovered.encode.return_value = [1, 2, 3]
    parser.tokenizers = {"configured-model": configured}
    factory = MagicMock(
        side_effect=[
            TokenizerError("temporarily unavailable"),
            recovered,
        ]
    )
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    clock = MagicMock(return_value=100.0)
    monkeypatch.setattr("aiperf.records.inference_result_parser.monotonic", clock)
    records = [
        RequestRecord(
            request_info=create_test_request_info(), model_name="fleet/serving-alias"
        )
        for _ in range(3)
    ]
    for record in records:
        record.request_info.source_kind = "coding"
        record.request_info.payload_bytes = (
            b'{"messages":[{"role":"user","content":"input"}]}'
        )

    for index, record in enumerate(records[:2]):
        clock.return_value = 100.0 + 0.9 * index
        with pytest.raises(TokenizerError, match="temporarily unavailable"):
            await parser.compute_input_token_count(record)
    assert factory.call_count == 1
    parser.warning.assert_called_once()
    warning = parser.warning.call_args.args[0]
    assert "--tokenizer" in warning
    assert "mapping" in warning
    assert "fleet/serving-alias" not in warning
    assert "temporarily unavailable" not in warning
    clock.return_value = 101.0
    assert await parser.compute_input_token_count(records[2]) == 3
    configured.encode.assert_not_called()
    recovered.encode.assert_called_once_with("input")
    assert factory.call_count == 2
    assert [call.args[0] for call in factory.call_args_list] == [
        "fleet/serving-alias",
        "fleet/serving-alias",
    ]
    assert await parser.get_tokenizer("fleet/serving-alias") is recovered
    parser.warning.assert_called_once()


@pytest.mark.asyncio
async def test_tokenizer_load_failure_does_not_reload_within_same_parse(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = inference_result_parser
    parser.disable_tokenization = False
    parser.run.cfg.tokenizer = TokenizerConfig()
    parser.endpoint.extract_response_data = MagicMock(
        return_value=[make_parsed_response()]
    )
    factory = MagicMock(side_effect=TokenizerError("repository unavailable"))
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.monotonic", lambda: 100.0
    )
    info = create_test_request_info()
    info.source_kind = "coding"
    info.payload_bytes = b'{"messages":[{"role":"user","content":"input"}]}'
    record = RequestRecord(
        request_info=info,
        model_name="fleet/serving-alias",
        status=200,
        timestamp_ns=1,
        start_perf_ns=10,
        end_perf_ns=30,
        responses=[TextResponse(perf_ns=20, text="answer")],
    )

    with patch.object(
        parser, "compute_input_token_count", wraps=parser.compute_input_token_count
    ) as compute:
        result = await parser.parse_request_record(record)

    assert result.request.error.type == "TokenizerError"
    assert result.token_counts.input is None
    assert result.responses == []
    assert compute.await_count == 1
    factory.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_stage",
    ["output-load", "output-encode", "output-value-error", "unknown-input"],
)
async def test_output_tokenizer_failure_preserves_completed_input_count(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    parser = inference_result_parser
    parser.model_endpoint = create_model_endpoint(EndpointType.COMPLETIONS)
    parser.endpoint = CompletionsEndpoint(model_endpoint=parser.model_endpoint)
    parser.disable_tokenization = False
    parser.run.cfg.endpoint.use_server_token_count = False
    parser.run.cfg.tokenizer = TokenizerConfig()
    tokenizer = MagicMock()
    tokenizer.encode.side_effect = [
        [11, 12, 13],
        ValueError("output encode failed")
        if failure_stage == "output-value-error"
        else TokenizerError("output encode failed"),
        [99],
    ]
    factory = (
        MagicMock(side_effect=TokenizerError("output tokenizer unavailable"))
        if failure_stage == "output-load"
        else MagicMock(return_value=tokenizer)
    )
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    prompt = [11, 12, 13] if failure_stage == "output-load" else "input text"
    if failure_stage == "unknown-input":
        tokenizer.encode.side_effect = ValueError("output encode failed")
    record = RequestRecord(
        request_info=create_test_request_info().model_copy(
            update={
                "model_endpoint": parser.model_endpoint,
                "payload_bytes": None
                if failure_stage == "unknown-input"
                else orjson.dumps({"prompt": prompt}),
            }
        ),
        model_name="test-model",
        status=200,
        timestamp_ns=1,
        start_perf_ns=10,
        end_perf_ns=30,
        responses=[
            TextResponse(
                perf_ns=20,
                text='{"object":"text_completion","choices":[{"text":"answer"}]}',
            )
        ],
    )

    with patch.object(
        parser, "compute_input_token_count", wraps=parser.compute_input_token_count
    ) as compute:
        result = await parser.parse_request_record(record)

    assert result.request.error.type == (
        "ValueError"
        if failure_stage in ("output-value-error", "unknown-input")
        else "TokenizerError"
    )
    assert result.token_counts.input == (
        None if failure_stage == "unknown-input" else 3
    )
    assert result.token_counts.output is None
    assert compute.await_count == 1
    factory.assert_called_once()


@pytest.mark.asyncio
async def test_failed_record_does_not_retry_after_queued_lookup_expires_cooldown(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = inference_result_parser
    parser.disable_tokenization = False
    parser.run.cfg.endpoint.use_server_token_count = False
    parser.run.cfg.tokenizer = TokenizerConfig()
    parser.endpoint.extract_response_data = MagicMock(
        return_value=[make_parsed_response(perf_ns=20)]
    )
    recovered = MagicMock()
    recovered.encode.return_value = [1, 2, 3]
    factory = MagicMock(
        side_effect=[TokenizerError("unavailable"), MagicMock(), recovered]
    )
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    clock = MagicMock(return_value=100.0)
    monkeypatch.setattr("aiperf.records.inference_result_parser.monotonic", clock)
    first_load_started, release_failure, queued_started = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def wait_for_stage(awaitable: Awaitable[Any], stage: str) -> Any:
        try:
            return await asyncio.wait_for(awaitable, timeout=5.0)
        except TimeoutError:
            pytest.fail(f"Timed out during tokenizer test stage: {stage}")

    async def controlled_to_thread(
        function: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        if function is factory and not factory.called:
            first_load_started.set()
            await wait_for_stage(release_failure.wait(), "release tokenizer failure")
        if function is factory and args[0] == "queued-model":
            clock.return_value = 102.0
        return function(*args, **kwargs)

    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.asyncio.to_thread", controlled_to_thread
    )
    records = [
        RequestRecord(
            request_info=create_test_request_info().model_copy(
                update={
                    "payload_bytes": b'{"messages":[{"role":"user","content":"input"}]}',
                    "source_kind": "coding",
                }
            ),
            model_name="fleet/serving-alias",
            status=200,
            timestamp_ns=1,
            start_perf_ns=10,
            end_perf_ns=30,
            responses=[TextResponse(perf_ns=20, text="answer")],
        )
        for _ in range(2)
    ]

    async def queued_lookup() -> None:
        queued_started.set()
        await parser.get_tokenizer("queued-model")

    tasks = [asyncio.create_task(parser.parse_request_record(records[0]))]
    try:
        await wait_for_stage(first_load_started.wait(), "first tokenizer load")
        tasks.append(asyncio.create_task(queued_lookup()))
        await wait_for_stage(queued_started.wait(), "queued tokenizer lookup")
        release_failure.set()
        result, _ = await wait_for_stage(asyncio.gather(*tasks), "parse completion")
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await wait_for_stage(
            asyncio.gather(*tasks, return_exceptions=True), "task cleanup"
        )

    assert result.request.error.type == "TokenizerError"
    assert result.token_counts.input is None
    assert [call.args[0] for call in factory.call_args_list] == [
        "fleet/serving-alias",
        "queued-model",
    ]
    later = await parser.parse_request_record(records[1])
    assert later.request.error is None
    assert later.token_counts.input == 3
    assert later.token_counts.output == 3
    assert factory.call_count == 3


@pytest.mark.asyncio
async def test_non_tokenizer_parse_error_still_counts_input(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = inference_result_parser
    parser.disable_tokenization = False
    processor = AsyncMock(side_effect=ValueError("response parsing failed"))
    compute = AsyncMock(return_value=7)
    monkeypatch.setattr(parser, "process_valid_record", processor)
    monkeypatch.setattr(parser, "compute_input_token_count", compute)
    record = RequestRecord(
        request_info=create_test_request_info(),
        model_name="test-model",
        status=200,
        timestamp_ns=1,
        start_perf_ns=10,
        end_perf_ns=30,
        responses=[TextResponse(perf_ns=20, text="answer")],
    )

    result = await parser.parse_request_record(record)

    processor.assert_awaited_once()
    compute.assert_awaited_once()
    assert result.request.error.type == "ValueError"
    assert result.token_counts.input == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_cause", [False, True])
async def test_tokenizer_cooldown_preserves_first_record_cause_details(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    explicit_cause: bool,
) -> None:
    parser = inference_result_parser
    parser.disable_tokenization = False
    parser.run.cfg.tokenizer = TokenizerConfig()
    parser.endpoint.extract_response_data = MagicMock(
        return_value=[make_parsed_response()]
    )

    def fail_load(source: str, **_: object) -> None:
        try:
            raise OSError("repository unavailable")
        except OSError as cause:
            if explicit_cause:
                raise TokenizerError("load failed", tokenizer_name=source) from cause
            raise TokenizerError("load failed", tokenizer_name=source)  # noqa: B904

    factory = MagicMock(side_effect=fail_load)
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    clock = MagicMock(return_value=100.0)
    monkeypatch.setattr("aiperf.records.inference_result_parser.monotonic", clock)

    async def parse_failure() -> ErrorDetails:
        info = create_test_request_info()
        info.payload_bytes = b'{"messages":[{"role":"user","content":"input"}]}'
        result = await parser.parse_request_record(
            RequestRecord(
                request_info=info,
                model_name="fleet/serving-alias",
                status=200,
                timestamp_ns=1,
                start_perf_ns=10,
                end_perf_ns=30,
                responses=[TextResponse(perf_ns=20, text="answer")],
            )
        )
        assert result.request.error is not None
        return result.request.error

    initial = await parse_failure()
    expected = initial.model_dump()
    initial.cause_chain.append("mutated")
    cooled = await parse_failure()

    assert cooled.model_dump() == expected
    assert cooled.cause_chain == ["TokenizerError", "OSError"]
    factory.assert_called_once()
    clock.return_value = 101.0
    retried = await parse_failure()
    assert retried.model_dump() == expected
    assert factory.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config_update,second_source,expected_loads",
    [
        param({}, "shared-tokenizer", 1, id="shared-source"),
        param({"name": "other-tokenizer"}, "other-tokenizer", 2, id="distinct-source"),
        param({"revision": "pinned"}, "shared-tokenizer", 2, id="revision"),
        param({"trust_remote_code": True}, "shared-tokenizer", 2, id="remote-code"),
        param({"resolved_names": {}}, "shared-tokenizer", 2, id="alias-resolution"),
    ],
)  # fmt: skip
async def test_tokenizer_failure_cooldown_uses_effective_source_and_load_options(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    config_update: dict[str, object],
    second_source: str,
    expected_loads: int,
) -> None:
    parser = inference_result_parser
    parser.run.cfg.tokenizer = TokenizerConfig(name="shared-tokenizer")

    def fail_load(source: str, **_: object) -> None:
        raise TokenizerError("repository unavailable", tokenizer_name=source)

    factory = MagicMock(side_effect=fail_load)
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.monotonic", lambda: 100.0
    )

    with pytest.raises(TokenizerError, match="repository unavailable"):
        await parser.get_tokenizer("fleet/a")
    parser.run.cfg.tokenizer = parser.run.cfg.tokenizer.model_copy(update=config_update)
    with pytest.raises(TokenizerError, match="repository unavailable") as error:
        await parser.get_tokenizer("fleet/b")

    assert error.value.tokenizer_name == second_source
    assert factory.call_count == expected_loads
    assert parser.tokenizers == {}
    parser.warning.assert_not_called()


@pytest.mark.asyncio
async def test_tokenizer_failure_cooldown_starts_after_failed_load_completes(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = inference_result_parser
    clock = MagicMock(return_value=100.0)
    monkeypatch.setattr("aiperf.records.inference_result_parser.monotonic", clock)
    recovered = MagicMock()

    def slow_failure(*_: object, **__: object) -> None:
        clock.return_value = 200.0
        raise TokenizerError("temporarily unavailable")

    factory = MagicMock(side_effect=slow_failure)
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    with pytest.raises(TokenizerError):
        await parser.get_tokenizer("fleet/a")

    factory.side_effect = None
    factory.return_value = recovered
    clock.return_value = 200.9
    with pytest.raises(TokenizerError):
        await parser.get_tokenizer("fleet/a")
    factory.assert_called_once()
    clock.return_value = 201.0

    assert await parser.get_tokenizer("fleet/a") is recovered
    assert parser._tokenizer_failures == {}
    assert factory.call_count == 2


@pytest.mark.asyncio
async def test_tokenizer_failure_cache_is_bounded_and_retains_only_error_data(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = inference_result_parser
    parser.run.cfg.tokenizer = TokenizerConfig()
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.monotonic", lambda: 100.0
    )

    def fail_load(source: str, **_: object) -> None:
        raise TokenizerError("repository unavailable", tokenizer_name=source)

    factory = MagicMock(side_effect=fail_load)
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    for index in range(129):
        with pytest.raises(TokenizerError):
            await parser.get_tokenizer(f"fleet/{index}")

    assert len(parser._tokenizer_failures) == 128
    assert all(
        expires_at == 101.0
        and message == "repository unavailable"
        and isinstance(name, str)
        and isinstance(details, ErrorDetails)
        and details.cause_chain == ["TokenizerError"]
        for expires_at, message, name, details in parser._tokenizer_failures.values()
    )
    with pytest.raises(TokenizerError):
        await parser.get_tokenizer("fleet/0")
    assert factory.call_count == 130
    parser.warning.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [asyncio.CancelledError, RuntimeError])
async def test_non_tokenizer_failure_is_not_cached(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    parser = inference_result_parser
    recovered = MagicMock()
    loader = AsyncMock(side_effect=[error_type(), recovered])
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.asyncio.to_thread", loader
    )

    with pytest.raises(error_type):
        await parser.get_tokenizer("fleet/a")

    assert parser._tokenizer_failures == {}
    assert await parser.get_tokenizer("fleet/a") is recovered
    assert loader.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("ambiguous", [False, True])
async def test_input_lookup_failure_runs_once_per_record_without_caching(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    ambiguous: bool,
) -> None:
    parser = inference_result_parser
    parser.disable_tokenization = False
    parser.run.cfg.endpoint.use_server_token_count = False
    parser.run.cfg.tokenizer = TokenizerConfig()
    parser.endpoint.extract_response_data = MagicMock(
        return_value=[make_parsed_response(perf_ns=20)]
    )
    suggestions = [("org/tokenizer-a", 10), ("org/tokenizer-b", 5)]
    failure = (
        AmbiguousTokenizerNameError("fleet/serving-alias", suggestions)
        if ambiguous
        else RuntimeError("tokenizer lookup failed")
    )
    factory = MagicMock(side_effect=failure)
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )

    for _ in range(2):
        record = RequestRecord(
            request_info=create_test_request_info().model_copy(
                update={
                    "source_kind": "coding",
                    "payload_bytes": b'{"messages":[{"role":"user","content":"input"}]}',
                }
            ),
            model_name="fleet/serving-alias",
            status=200,
            timestamp_ns=1,
            start_perf_ns=10,
            end_perf_ns=30,
            responses=[TextResponse(perf_ns=20, text="answer")],
        )
        result = await parser.parse_request_record(record)
        assert result.request.error.type == type(failure).__name__
        assert result.token_counts.input is None
        if ambiguous:
            assert "fleet/serving-alias" in result.request.error.message
            assert "org/tokenizer-a, org/tokenizer-b" in result.request.error.message
            assert failure.name == "fleet/serving-alias"
            assert failure.suggestions == suggestions

    assert factory.call_count == 2
    assert parser._tokenizer_failures == {}
    assert parser._tokenizers_by_source == {}
    assert parser.tokenizers == {}


@pytest.mark.asyncio
async def test_ambiguous_tokenizer_name_preserves_diagnostics_without_caching(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = inference_result_parser
    suggestions = [("org/tokenizer-a", 10), ("org/tokenizer-b", 5)]

    def fail_load(*_: object, **__: object) -> None:
        raise AmbiguousTokenizerNameError("ambiguous-tokenizer", suggestions)

    factory = MagicMock(side_effect=fail_load)
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )

    for _ in range(2):
        with pytest.raises(AmbiguousTokenizerNameError) as error:
            await parser.get_tokenizer("ambiguous-tokenizer")
        assert error.value.name == "ambiguous-tokenizer"
        assert error.value.suggestions == suggestions
        assert "org/tokenizer-a, org/tokenizer-b" in str(error.value)

    assert factory.call_count == 2
    assert parser._tokenizer_failures == {}
    assert parser.tokenizers == {}


@pytest.mark.asyncio
async def test_configure_clears_tokenizer_failure_cooldown(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = inference_result_parser
    parser.run.cfg.tokenizer = TokenizerConfig(name="shared-tokenizer")
    parser.disable_tokenization = False
    recovered = MagicMock()
    factory = MagicMock(side_effect=[TokenizerError("unavailable"), recovered])
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.monotonic", lambda: 100.0
    )
    with pytest.raises(TokenizerError):
        await parser.get_tokenizer("fleet/a")

    await parser.configure()

    assert await parser.get_tokenizer("fleet/a") is recovered
    assert parser._tokenizer_failures == {}
    assert factory.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config,model_name,expected_source",
    [
        param(TokenizerConfig(name="explicit-tokenizer"), "fleet/serving-alias", "explicit-tokenizer", id="explicit"),
        param(TokenizerConfig(resolved_names={"fleet/serving-alias": "mapped-tokenizer"}), "fleet/serving-alias", "mapped-tokenizer", id="mapped"),
        param(TokenizerConfig(), "configured-model", "configured-model", id="registered-model"),
    ],
)  # fmt: skip
async def test_explicit_tokenizer_failure_does_not_fall_back(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    config: TokenizerConfig,
    model_name: str,
    expected_source: str,
) -> None:
    parser = inference_result_parser
    parser.model_endpoint = create_model_endpoint(
        EndpointType.CHAT, model_name="configured-model"
    )
    parser.run.cfg.tokenizer = config
    parser.tokenizers = {}
    factory = MagicMock(side_effect=TokenizerError("repository unavailable"))
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained",
        factory,
    )
    record = RequestRecord(
        request_info=create_test_request_info(), model_name=model_name
    )

    with pytest.raises(TokenizerError, match="repository unavailable"):
        await parser.get_tokenizer(parser._tokenizer_model_for_record(record))
    factory.assert_called_once()
    assert factory.call_args.args[0] == expected_source
    parser.warning.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "explicit_name,resolved_names,expected_sources",
    [
        param("shared-tokenizer", None, ["shared-tokenizer"], id="global-source"),
        param(None, {"test-model": "shared-tokenizer", "fleet/a": "shared-tokenizer", "fleet/b": "shared-tokenizer"}, ["shared-tokenizer"], id="resolved-source"),
        param("shared-tokenizer", {"fleet/b": "other-tokenizer"}, ["shared-tokenizer", "other-tokenizer"], id="distinct-override"),
    ],
)  # fmt: skip
async def test_tokenizer_aliases_reuse_effective_source(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    explicit_name: str | None,
    resolved_names: dict[str, str] | None,
    expected_sources: list[str],
) -> None:
    parser = inference_result_parser
    parser.model_endpoint = create_model_endpoint(
        EndpointType.CHAT, model_name="test-model"
    )
    parser.run.cfg.tokenizer = TokenizerConfig(
        name=explicit_name, resolved_names=resolved_names
    )
    parser.disable_tokenization = False
    factory = MagicMock(side_effect=lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )

    await parser.configure()
    configured = await parser.get_tokenizer("test-model")
    first = await parser.get_tokenizer("fleet/a")
    second = await parser.get_tokenizer("fleet/b")

    assert first is configured
    assert (second is configured) == (len(expected_sources) == 1)
    assert [call.args[0] for call in factory.call_args_list] == expected_sources


@pytest.mark.asyncio
@pytest.mark.parametrize("use_bundles", [False, True])
async def test_dynamic_aliases_reuse_sources_without_growing_model_index(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    use_bundles: bool,
) -> None:
    parser = inference_result_parser
    parser.model_endpoint = create_model_endpoint(
        EndpointType.CHAT, model_name="test-model"
    )
    parser.run.cfg.tokenizer = TokenizerConfig(
        name="shared-tokenizer", resolved_names={"fleet/pinned": "mapped-tokenizer"}
    )
    parser.disable_tokenization = False
    if use_bundles:
        parser._tokenizer_bundles = {
            "shared-tokenizer": "bundled-shared",
            "mapped-tokenizer": "bundled-mapped",
        }
    factory = MagicMock(side_effect=lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )
    await parser.configure()
    configured = parser.tokenizers["test-model"]

    for index in range(256):
        assert await parser.get_tokenizer(f"fleet/{index}") is configured

    assert len(parser.tokenizers) == 1
    mapped = await parser.get_tokenizer("fleet/pinned")
    assert mapped is not configured
    assert await parser.get_tokenizer("fleet/pinned") is mapped
    assert parser.tokenizers == {"test-model": configured}
    assert len(parser._tokenizers_by_source) == 2
    assert [call.args[0] for call in factory.call_args_list] == (
        ["bundled-shared", "bundled-mapped"]
        if use_bundles
        else ["shared-tokenizer", "mapped-tokenizer"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config_update",
    [
        param({"revision": "pinned"}, id="revision"),
        param({"trust_remote_code": True}, id="remote-code"),
        param({"resolved_names": {}}, id="alias-resolution"),
    ],
)  # fmt: skip
async def test_tokenizer_cache_separates_load_options(
    inference_result_parser: InferenceResultParser,
    monkeypatch: pytest.MonkeyPatch,
    config_update: dict[str, object],
) -> None:
    parser = inference_result_parser
    parser.run.cfg.tokenizer = TokenizerConfig(name="shared-tokenizer")
    factory = MagicMock(side_effect=lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(
        "aiperf.records.inference_result_parser.Tokenizer.from_pretrained", factory
    )

    first = await parser.get_tokenizer("fleet/a")
    parser.run.cfg.tokenizer = parser.run.cfg.tokenizer.model_copy(update=config_update)
    second = await parser.get_tokenizer("fleet/b")

    assert first is not second
    assert factory.call_count == 2
    assert [call.args[0] for call in factory.call_args_list] == ["shared-tokenizer"] * 2
    assert factory.call_args_list[0].kwargs != factory.call_args_list[1].kwargs


def test_raw_payload_preserves_configured_secondary_tokenizer(
    inference_result_parser: InferenceResultParser,
) -> None:
    parser = inference_result_parser
    secondary = parser.model_endpoint.models.models[0].model_copy(
        update={"name": "secondary-model"}
    )
    parser.model_endpoint = parser.model_endpoint.model_copy(
        update={
            "models": parser.model_endpoint.models.model_copy(
                update={"models": [*parser.model_endpoint.models.models, secondary]}
            )
        }
    )
    info = create_test_request_info()
    info.source_kind = "inputs_json"
    info.tokenizer_model_name = parser.model_endpoint.primary_model_name
    record = RequestRecord(request_info=info, model_name="secondary-model")

    assert parser._tokenizer_model_for_record(record) == "secondary-model"


@pytest.mark.asyncio
class TestInvalidRecords:
    """Tests for invalid record handling and error conversion."""

    @pytest.mark.parametrize(
        "invalid_config,expected_notes",
        [
            ({"no_responses": True}, ["No responses were received"]),
            ({"bad_start_timestamp": True}, ["Start perf ns timestamp is invalid: -1"]),
            ({"bad_response_timestamps": [-1]}, ["Response 0 perf ns timestamp is invalid: -1"]),
            (
                {"bad_start_timestamp": True, "bad_response_timestamps": [-100, 0]},
                [
                    "Start perf ns timestamp is invalid: -1",
                    "Response 0 perf ns timestamp is invalid: -100",
                    "Response 1 perf ns timestamp is invalid: 0",
                ],
            ),
        ],
        ids=["no_responses", "bad_start", "bad_response_ts", "multiple_errors"],
    )  # fmt: skip
    async def test_converted_to_errors(
        self, setup_inference_parser, sample_turn, invalid_config, expected_notes
    ):
        """Invalid records are converted to error records with appropriate notes."""
        record = create_invalid_record(**invalid_config, turns=[sample_turn])

        result = await setup_inference_parser.parse_request_record(record)

        assert record.has_error
        assert record.error.type == "InvalidInferenceResultError"
        assert "Invalid inference result" in record.error.message

        error_str = str(record.error)
        for note in expected_notes:
            assert note in error_str, (
                f"Expected note '{note}' not found in error: {error_str}"
            )

        assert result.request == record
        assert result.token_counts.input == 8
        assert result.responses == []

    async def test_no_content_responses_converted_to_error(
        self, inference_result_parser, mock_tokenizer, sample_turn
    ):
        """Records with responses but no content are converted to error records."""
        record = create_invalid_record(no_content_responses=True, turns=[sample_turn])

        inference_result_parser.get_tokenizer = AsyncMock(return_value=mock_tokenizer)
        inference_result_parser.get_turn = AsyncMock(return_value=sample_turn)
        # Stub only the response-extraction side; leave ``extract_payload_inputs``
        # untouched so ISL tokenisation still goes through the real
        # ChatEndpoint installed by the fixture.
        inference_result_parser.endpoint.extract_response_data = MagicMock(
            return_value=[
                ParsedResponse(perf_ns=1000, data=None),
                ParsedResponse(perf_ns=2000, data=None),
            ]
        )

        result = await inference_result_parser.parse_request_record(record)

        assert record.has_error
        assert record.error.type == "InvalidInferenceResultError"
        assert "No parsed content responses" in record.error.message
        assert result.token_counts.input == 8
        assert result.responses == []

    async def test_existing_errors_not_overwritten(
        self, setup_inference_parser, sample_turn
    ):
        """Records with existing errors are not overwritten by create_error_from_invalid."""
        record = create_invalid_record(
            has_error=True, no_responses=True, turns=[sample_turn]
        )

        result = await setup_inference_parser.parse_request_record(record)

        assert record.error.message == "Original error"
        assert record.error.type == "ServerError"
        assert record.error.code == 500
        assert result.token_counts.input == 8
        assert result.responses == []

    @pytest.mark.parametrize(
        "record_type", ["error", "invalid", "processing_exception"]
    )
    async def test_compute_input_tokens(
        self, inference_result_parser, mock_tokenizer, sample_turn, record_type
    ):
        """Input token count is computed for all error scenarios."""
        if record_type == "error":
            record = RequestRecord(
                request_info=create_test_request_info(turns=[sample_turn]),
                model_name="test-model",
                error=ErrorDetails(
                    code=500, message="Server error", type="ServerError"
                ),
            )
        elif record_type == "invalid":
            record = create_invalid_record(no_responses=True, turns=[sample_turn])
        else:
            record = RequestRecord(
                request_info=create_test_request_info(turns=[sample_turn]),
                model_name="test-model",
            )

        inference_result_parser.get_tokenizer = AsyncMock(return_value=mock_tokenizer)
        inference_result_parser.get_turn = AsyncMock(return_value=sample_turn)
        inference_result_parser.extractor = MagicMock()

        if record_type == "processing_exception":
            inference_result_parser.extractor.extract_response_data = AsyncMock(
                side_effect=ValueError("Processing failed")
            )

        result = await inference_result_parser.parse_request_record(record)

        assert result.request == record
        assert result.token_counts.input == 8
        assert result.responses == []
        assert record.error is not None


@pytest.mark.asyncio
class TestAsyncTokenizerEncode:
    """Tests for async _compute_token_count using asyncio.to_thread."""

    async def test_compute_token_count_returns_correct_count(
        self, setup_inference_parser, spy_tokenizer
    ):
        """_compute_token_count returns the token count via async encode."""
        result = await setup_inference_parser._compute_token_count(
            spy_tokenizer, ["Hello world test"]
        )
        assert result == 3
        spy_tokenizer.encode.assert_called_once_with("Hello world test")

    async def test_compute_token_count_with_separator(
        self, setup_inference_parser, spy_tokenizer
    ):
        """Texts are joined with the separator before encoding."""
        result = await setup_inference_parser._compute_token_count(
            spy_tokenizer, ["Hello", "world", "test"], separator=" "
        )
        assert result == 3
        spy_tokenizer.encode.assert_called_once_with("Hello world test")

    async def test_compute_token_count_empty_texts(
        self, setup_inference_parser, spy_tokenizer
    ):
        """Empty text list returns None without calling encode."""
        result = await setup_inference_parser._compute_token_count(spy_tokenizer, [])
        assert result is None
        spy_tokenizer.encode.assert_not_called()

    async def test_compute_token_count_single_text(
        self, setup_inference_parser, spy_tokenizer
    ):
        """Single text with no separator works correctly."""
        result = await setup_inference_parser._compute_token_count(
            spy_tokenizer, ["one"]
        )
        assert result == 1

    async def test_compute_token_count_called_via_compute_input(
        self, setup_inference_parser, spy_tokenizer, sample_turn
    ):
        """compute_input_token_count delegates to async _compute_token_count."""
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=spy_tokenizer)
        record = RequestRecord(
            request_info=create_test_request_info(turns=[sample_turn]),
            model_name="test-model",
        )

        result = await setup_inference_parser.compute_input_token_count(record)

        assert result == 8
        assert spy_tokenizer.encode.call_count == 1

    async def test_client_side_token_counts_uses_async(
        self, setup_inference_parser, spy_tokenizer
    ):
        """_compute_client_side_token_counts calls async _compute_token_count for output/reasoning."""
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=spy_tokenizer)
        record = RequestRecord(
            request_info=create_test_request_info(turns=[]),
            model_name="test-model",
        )

        setup_parser_responses(
            setup_inference_parser,
            [make_parsed_response(text="output tokens here")],
        )

        result = await setup_inference_parser._compute_client_side_token_counts(
            record, [make_parsed_response(text="output tokens here")]
        )

        assert result.output == 3
        assert spy_tokenizer.encode.called

    async def test_empty_strings_do_not_change_client_output_token_count(
        self, setup_inference_parser: InferenceResultParser, spy_tokenizer: MagicMock
    ) -> None:
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=spy_tokenizer)
        baseline = [ParsedResponse(perf_ns=200, data=TextResponseData(text="hello"))]
        with_empty = [
            ParsedResponse(perf_ns=100, data=TextResponseData(text="")),
            baseline[0],
            ParsedResponse(
                perf_ns=300,
                data=ReasoningResponseData(reasoning="", content=None),
            ),
            ParsedResponse(perf_ns=400, data=TextResponseData(text="")),
        ]

        baseline_counts = (
            await setup_inference_parser._compute_client_side_token_counts(
                RequestRecord(model_name="test-model"), baseline
            )
        )
        empty_counts = await setup_inference_parser._compute_client_side_token_counts(
            RequestRecord(model_name="test-model"), with_empty
        )

        assert baseline_counts.output == empty_counts.output == 1
        assert baseline_counts.reasoning is None
        assert empty_counts.reasoning is None


@pytest.mark.asyncio
class TestServerTokenCount:
    """Tests for --use-server-token-count flag functionality."""

    async def test_empty_responses_do_not_change_server_reported_token_count(
        self, server_token_parser: InferenceResultParser
    ) -> None:
        responses = [
            ParsedResponse(perf_ns=100, data=TextResponseData(text="")),
            ParsedResponse(
                perf_ns=200,
                data=TextResponseData(text="hello"),
                usage={"prompt_tokens": 10, "completion_tokens": 7},
            ),
            ParsedResponse(perf_ns=300, data=TextResponseData(text="")),
        ]

        counts = await server_token_parser._compute_server_token_counts(responses)

        assert counts.input == 10
        assert counts.output == 7

    async def test_uses_server_values(
        self, server_token_parser, request_record, spy_tokenizer
    ):
        """Server token counts are used when flag is enabled."""
        server_token_parser.get_tokenizer = AsyncMock(return_value=spy_tokenizer)
        setup_parser_responses(
            server_token_parser,
            [
                make_parsed_response(
                    prompt_tokens=150, completion_tokens=50, reasoning_tokens=10
                )
            ],
        )

        result = await server_token_parser.process_valid_record(request_record)

        assert result.token_counts.input == 150
        assert result.token_counts.output == 40  # 50 - 10
        assert result.token_counts.reasoning == 10
        spy_tokenizer.encode.assert_not_called()

    async def test_missing_usage_returns_none(
        self, server_token_parser, request_record
    ):
        """None is returned when server doesn't provide usage."""
        setup_parser_responses(
            server_token_parser, [make_parsed_response(include_usage=False)]
        )

        result = await server_token_parser.process_valid_record(request_record)

        assert result.token_counts.input is None
        assert result.token_counts.output is None
        assert result.token_counts.reasoning is None

    async def test_first_content_chunk_from_per_chunk_usage(
        self, per_chunk_usage_parser, request_record
    ):
        """With --per-chunk-usage, first_content_chunk_tokens is the cumulative
        output-token count on the first content chunk -- the real bundled-first-chunk
        count ITL subtracts."""
        setup_parser_responses(
            per_chunk_usage_parser,
            [
                make_parsed_response(text="hello world", completion_tokens=20),
                make_parsed_response(text=" more", completion_tokens=50),
            ],
        )

        result = await per_chunk_usage_parser.process_valid_record(request_record)

        assert result.token_counts.first_content_chunk_tokens == 20
        assert result.token_counts.output == 50  # final total, unchanged

    async def test_first_content_chunk_is_completion_unit_for_reasoning(
        self, per_chunk_usage_parser, request_record
    ):
        """The first-chunk count is raw completion_tokens (reasoning included),
        matching OSL (= output + reasoning = completion). For a reasoning model this
        keeps the ITL operands in the same unit: OSL = output(20) + reasoning(32) =
        52 = final completion, first chunk = 32, decode = 52 - 32 = 20 (positive)."""
        setup_parser_responses(
            per_chunk_usage_parser,
            [
                make_parsed_response(
                    text="answer", completion_tokens=32, reasoning_tokens=32
                ),
                make_parsed_response(
                    text=" more", completion_tokens=52, reasoning_tokens=32
                ),
            ],
        )

        result = await per_chunk_usage_parser.process_valid_record(request_record)

        # Raw completion (reasoning included), same unit as OSL. Not 0.
        assert result.token_counts.first_content_chunk_tokens == 32
        # OSL = output + reasoning = 20 + 32 = 52; first chunk (32) < OSL, decode = 20.
        assert result.token_counts.output == 20
        assert result.token_counts.reasoning == 32

    @pytest.mark.parametrize("empty_chunk_usage", [0, None])
    async def test_first_content_chunk_is_zero_for_explicit_empty_chunk(
        self, per_chunk_usage_parser, request_record, empty_chunk_usage
    ):
        """An explicit empty first chunk (--allow-empty-content) sets TTFT without a
        token, so the count is 0 whether it reports zero usage or none."""
        setup_parser_responses(
            per_chunk_usage_parser,
            [
                ParsedResponse(
                    perf_ns=1000,
                    data=TextResponseData(text=""),
                    usage=None
                    if empty_chunk_usage is None
                    else Usage({"completion_tokens": empty_chunk_usage}),
                ),
                make_parsed_response(text="hello", completion_tokens=4),
                make_parsed_response(text=" world", completion_tokens=8),
            ],
        )

        result = await per_chunk_usage_parser.process_valid_record(request_record)

        assert result.token_counts.first_content_chunk_tokens == 0
        assert result.token_counts.output == 8

    async def test_first_content_chunk_not_read_without_per_chunk_usage(
        self, server_token_parser, request_record
    ):
        """The read path is gated: with --use-server-token-count but NOT
        --per-chunk-usage, first_content_chunk_tokens stays None even when the
        server volunteers usage on a content chunk, so ITL is unchanged from main."""
        setup_parser_responses(
            server_token_parser,
            [
                make_parsed_response(text="hello world", completion_tokens=20),
                make_parsed_response(text=" more", completion_tokens=50),
            ],
        )

        result = await server_token_parser.process_valid_record(request_record)

        assert result.token_counts.first_content_chunk_tokens is None
        assert result.token_counts.output == 50

    async def test_first_content_chunk_none_when_only_final_usage(
        self, per_chunk_usage_parser, request_record
    ):
        """Even with --per-chunk-usage, if only the final chunk carries usage,
        first_content_chunk_tokens is None so ITL falls back to subtracting one."""
        setup_parser_responses(
            per_chunk_usage_parser,
            [
                make_parsed_response(text="hello", include_usage=False),
                make_parsed_response(text="", completion_tokens=50),  # final usage-only
            ],
        )

        result = await per_chunk_usage_parser.process_valid_record(request_record)

        assert result.token_counts.first_content_chunk_tokens is None
        assert result.token_counts.output == 50

    async def test_partial_usage(self, server_token_parser, request_record):
        """Partial usage information is handled correctly."""
        setup_parser_responses(
            server_token_parser, [make_parsed_response(prompt_tokens=150)]
        )

        result = await server_token_parser.process_valid_record(request_record)

        assert result.token_counts.input == 150
        assert result.token_counts.output is None
        assert result.token_counts.reasoning is None

    async def test_streaming_uses_last_value(self, server_token_parser, request_record):
        """Last non-None usage value is used for streaming responses."""
        setup_parser_responses(
            server_token_parser,
            [
                make_parsed_response(text="chunk1", perf_ns=1000, include_usage=False),
                make_parsed_response(
                    text="chunk2", perf_ns=2000, prompt_tokens=150, completion_tokens=20
                ),
                make_parsed_response(
                    text="chunk3", perf_ns=3000, prompt_tokens=150, completion_tokens=50
                ),
            ],
        )

        result = await server_token_parser.process_valid_record(request_record)

        assert result.token_counts.input == 150
        assert result.token_counts.output == 50

    async def test_client_tokenization_when_disabled(
        self, setup_inference_parser, request_record, spy_tokenizer
    ):
        """Client-side tokenization works when flag is disabled."""
        assert not setup_inference_parser.run.cfg.endpoint.use_server_token_count

        setup_inference_parser.get_tokenizer = AsyncMock(return_value=spy_tokenizer)
        setup_parser_responses(
            setup_inference_parser,
            [
                make_parsed_response(
                    text="Hello world test", prompt_tokens=999, completion_tokens=999
                )
            ],
        )

        result = await setup_inference_parser.process_valid_record(request_record)

        assert result.token_counts.input == 8
        assert result.token_counts.output == 3
        assert spy_tokenizer.encode.called

    @pytest.mark.parametrize(
        "completion_tokens,reasoning_tokens,expected_output",
        [
            (50, 10, 40),
            (50, None, 50),
            (50, 0, 50),
            (10, 20, 0),
        ],
        ids=["with_reasoning", "no_reasoning", "zero_reasoning", "negative_clamped"],
    )  # fmt: skip
    async def test_output_excludes_reasoning_tokens(
        self,
        setup_inference_parser,
        completion_tokens,
        reasoning_tokens,
        expected_output,
    ):
        """Output count excludes reasoning tokens."""
        responses = [
            make_parsed_response(
                completion_tokens=completion_tokens, reasoning_tokens=reasoning_tokens
            )
        ]
        token_counts = await setup_inference_parser._compute_server_token_counts(
            responses
        )

        assert token_counts.output == expected_output

    async def test_warning_when_no_usage_provided(
        self, server_token_parser, request_record
    ):
        """Warning is logged when server provides no usage information."""
        setup_parser_responses(
            server_token_parser, [make_parsed_response(include_usage=False)]
        )

        with patch.object(server_token_parser, "warning") as mock_warning:
            await server_token_parser.process_valid_record(request_record)

            mock_warning.assert_called_once()
            call_args = mock_warning.call_args[0][0]
            assert "Server did not provide token usage information" in call_args


@pytest.mark.asyncio
class TestContextPromptISL:
    """Tests for ISL computation including context prompts."""

    @pytest.mark.parametrize(
        "system_message,user_context_message,expected_tokens",
        [
            ("You are a helpful assistant", None, 13),
            (None, "This is user context for session", 14),
            ("You are a helpful assistant", "This is user context for session", 19),
            (None, None, 8),
            ("", "", 8),
        ],
        ids=[
            "system_only",
            "user_context_only",
            "both_context_messages",
            "no_context",
            "empty_context",
        ],
    )  # fmt: skip
    async def test_isl_with_context_messages(
        self,
        setup_inference_parser,
        sample_turn,
        spy_tokenizer,
        sample_request_info,
        system_message,
        user_context_message,
        expected_tokens,
    ):
        """ISL computation includes context prompts correctly."""
        if system_message is not None:
            sample_request_info.system_message = system_message
        if user_context_message is not None:
            sample_request_info.user_context_message = user_context_message
        sample_request_info.turns = [sample_turn]
        # Tokeniser reads payload_bytes only; rebuild after mutations so
        # the wire body reflects the new system/user_context/turns.
        rebuild_payload_bytes(sample_request_info)

        record = RequestRecord(
            model_name="test-model",
            request_info=sample_request_info,
        )
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=spy_tokenizer)

        result = await setup_inference_parser.compute_input_token_count(record)

        assert result == expected_tokens
        assert spy_tokenizer.encode.call_count == 1

    async def test_isl_context_prompts_for_error_records(
        self, setup_inference_parser, sample_turn, spy_tokenizer, sample_request_info
    ):
        """ISL computation includes context prompts even for error records."""
        sample_request_info.system_message = "You are a helpful assistant"
        sample_request_info.user_context_message = "This is user context for session"
        sample_request_info.turns = [sample_turn]
        rebuild_payload_bytes(sample_request_info)

        record = RequestRecord(
            model_name="test-model",
            request_info=sample_request_info,
            error=ErrorDetails(code=500, message="Server error", type="ServerError"),
        )
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=spy_tokenizer)

        parsed_record = await setup_inference_parser.parse_request_record(record)

        assert parsed_record.token_counts.input == 19
        assert parsed_record.responses == []


@pytest.mark.asyncio
class TestMultimodalMediaCountsEndToEnd:
    """End-to-end: ``payload_bytes`` → ``InferenceResultParser`` →
    ``ParsedResponseRecord.media_counts``.

    Gap in the existing coverage: ``test_image_metrics.py`` hoists
    ``record.media_counts.images`` directly, bypassing the parser.
    If ``extract_payload_inputs`` miscounts or
    ``inference_result_parser.py``'s media-count wiring (line ~145)
    regresses, the old tests pass while downstream metrics silently
    report zero. These tests drive the real parser.
    """

    @pytest.mark.parametrize(
        "images_in_payload,audios_in_payload,videos_in_payload",
        [
            (0, 0, 0),
            (1, 0, 0),
            (3, 0, 0),
            (2, 1, 1),
            (0, 2, 0),
        ],
        ids=["text_only", "one_image", "three_images", "mixed", "audio_only"],
    )
    async def test_media_counts_from_wire_payload(
        self,
        setup_inference_parser,
        mock_tokenizer,
        sample_request_info,
        images_in_payload,
        audios_in_payload,
        videos_in_payload,
    ):
        """Build a chat-shape payload with a known part count, stash the
        bytes on ``request_info.payload_bytes``, and assert the parsed
        record carries the matching counts."""
        content: list[dict] = [{"type": "text", "text": "describe"}]
        for i in range(images_in_payload):
            content.append({"type": "image_url", "image_url": {"url": f"data:img-{i}"}})
        for i in range(audios_in_payload):
            content.append({"type": "input_audio", "input_audio": {"data": f"a{i}"}})
        for i in range(videos_in_payload):
            content.append({"type": "video_url", "video_url": {"url": f"v{i}"}})
        payload = {
            "model": "test-model",
            "messages": [{"role": "user", "content": content}],
        }

        sample_request_info.payload_bytes = orjson.dumps(payload)
        record = RequestRecord(
            model_name="test-model",
            request_info=sample_request_info,
            start_perf_ns=1000,
            timestamp_ns=1000,
            end_perf_ns=2000,
            status=200,
            responses=[],
        )
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=mock_tokenizer)
        setup_inference_parser.endpoint.extract_response_data = MagicMock(
            return_value=[
                ParsedResponse(perf_ns=1500, data=TextResponseData(text="ok"))
            ]
        )

        parsed_record = await setup_inference_parser.parse_request_record(record)

        assert parsed_record.media_counts.images == images_in_payload
        assert parsed_record.media_counts.audios == audios_in_payload
        assert parsed_record.media_counts.videos == videos_in_payload

    @pytest.mark.parametrize(
        "nested_images,direct_images",
        [
            param(1, 0, id="nested-only"),
            param(2, 1, id="nested-and-direct"),
        ],
    )  # fmt: skip
    async def test_anthropic_tool_result_images_counted_in_parsed_record(
        self,
        *,
        setup_inference_parser: InferenceResultParser,
        sample_request_info: RequestInfo,
        nested_images: int,
        direct_images: int,
    ) -> None:
        image = {
            "type": "image",
            "source": {"type": "url", "url": "https://example.com/image.png"},
        }
        sample_request_info.payload_bytes = orjson.dumps(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "tool_1",
                                "content": [
                                    {"type": "text", "text": "screenshot"},
                                    *[image] * nested_images,
                                ],
                            },
                            *[image] * direct_images,
                        ],
                    }
                ]
            }
        )
        setup_inference_parser.endpoint = MessagesEndpoint(
            model_endpoint=create_model_endpoint(EndpointType.MESSAGES)
        )
        record = RequestRecord(
            model_name="test-model",
            request_info=sample_request_info,
            start_perf_ns=1000,
            end_perf_ns=2000,
            responses=[
                TextResponse(
                    perf_ns=1500,
                    text=orjson.dumps(
                        {"type": "message", "content": [{"type": "text", "text": "ok"}]}
                    ).decode(),
                )
            ],
        )

        parsed_record = await setup_inference_parser.parse_request_record(record)

        assert not record.has_error
        assert parsed_record.media_counts.images == nested_images + direct_images
        assert parsed_record.media_counts.audios == 0
        assert parsed_record.media_counts.videos == 0

    async def test_media_counts_zero_when_payload_bytes_missing(
        self,
        setup_inference_parser,
        mock_tokenizer,
        sample_request_info,
    ):
        """Pre-transport error records (payload_bytes is None) still
        produce a ParsedResponseRecord, with zero media counts — no
        media metric should fire for them."""
        sample_request_info.payload_bytes = None
        record = RequestRecord(
            model_name="test-model",
            request_info=sample_request_info,
            start_perf_ns=1000,
            timestamp_ns=1000,
            end_perf_ns=2000,
            status=200,
            responses=[],
        )
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=mock_tokenizer)
        setup_inference_parser.endpoint.extract_response_data = MagicMock(
            return_value=[
                ParsedResponse(perf_ns=1500, data=TextResponseData(text="ok"))
            ]
        )

        parsed_record = await setup_inference_parser.parse_request_record(record)

        assert parsed_record.media_counts.images == 0
        assert parsed_record.media_counts.audios == 0
        assert parsed_record.media_counts.videos == 0


@pytest.mark.asyncio
class TestMalformedResponseEndToEnd:
    """End-to-end: a malformed/error response body (server crash, proxy error)
    must flow through the parser as a clean failed record, not crash the parser
    or get mislabeled as a parser bug."""

    @pytest.mark.parametrize(
        "body",
        [
            param({"choices": [{"message": {"content": "hi"}}]}, id="missing-object"),
            param(
                {"object": "error", "message": "backend died", "code": 500},
                id="vllm-error-object",
            ),
            param({"error": {"message": "Internal Server Error"}}, id="error-body"),
        ],
    )  # fmt: skip
    async def test_malformed_response_recorded_as_failure_not_parser_crash(
        self, inference_result_parser, sample_turn, body
    ):
        # Real ChatEndpoint (not a MagicMock) so the actual extraction path runs.
        inference_result_parser.endpoint = ChatEndpoint(
            model_endpoint=create_test_request_info().model_endpoint
        )
        inference_result_parser.disable_tokenization = True

        record = RequestRecord(
            model_name="test-model",
            request_info=create_test_request_info(turns=[sample_turn]),
            responses=[TextResponse(perf_ns=1000, text=orjson.dumps(body).decode())],
        )

        # Must not raise (pre-fix this crashed with ValueError in extraction).
        result = await inference_result_parser.parse_request_record(record)

        assert record.has_error
        # Honest cause: "no content from server", NOT a parser-internal ValueError.
        assert record.error.type == "InvalidInferenceResultError"
        assert "No parsed content responses" in str(record.error)
        assert "Unsupported OpenAI object type" not in str(record.error)
        assert result.responses == []


@pytest.mark.asyncio
class TestChatTemplateAwareTokenization:
    """``compute_input_token_count`` prefers the HF chat-template path
    when the payload is chat-shape AND the underlying tokenizer has a
    template configured AND ``--apply-chat-template`` was passed. Falls
    back to bare-text encoding otherwise so completions/embeddings/non-HF
    tokenizers and opt-out runs keep working unchanged.
    """

    @pytest.fixture(autouse=True)
    def _enable_apply_chat_template(self, setup_inference_parser):
        """Enable opt-in flag for every test in this class.

        The chat-template path is gated behind ``--apply-chat-template``;
        these tests exercise that path so they need the flag on. A
        separate test class covers the opt-out (flag-off) behavior.
        """
        setup_inference_parser.run.cfg.tokenizer.apply_chat_template = True

    async def test_chat_template_used_when_available(
        self, setup_inference_parser, sample_turn
    ):
        """When ``apply_chat_template`` returns a token list, its length
        is the reported ISL — not the bare text encode."""
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda x: list(range(len(x.split())))
        # 17 templated tokens (overhead + role markers + prompt content +
        # generation prompt). Distinct from the bare-text encode of 8 so
        # we can prove the template path was taken.
        tokenizer._tokenizer.apply_chat_template.return_value = list(range(17))
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=tokenizer)

        record = RequestRecord(
            request_info=create_test_request_info(turns=[sample_turn]),
            model_name="test-model",
        )
        result = await setup_inference_parser.compute_input_token_count(record)

        assert result == 17
        tokenizer._tokenizer.apply_chat_template.assert_called_once()
        kwargs = tokenizer._tokenizer.apply_chat_template.call_args.kwargs
        assert kwargs["tokenize"] is True
        assert kwargs["add_generation_prompt"] is True
        # Bare encode is NOT called when the template path succeeds.
        tokenizer.encode.assert_not_called()

    async def test_real_tool_result_template_preserves_templated_isl(
        self,
        setup_inference_parser: InferenceResultParser,
        sample_turn: Turn,
    ) -> None:
        native = NativeTokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        native.pre_tokenizer = WhitespaceSplit()
        inner = PreTrainedTokenizerFast(
            tokenizer_object=native,
            unk_token="[UNK]",
            chat_template=(
                "{% for message in messages %}"
                "{% if message.role == 'tool' %}"
                "{% if message.tool_call_id is not defined %}"
                "{{ raise_exception('Tool results require tool_call_id') }}"
                "{% endif %}{{ message.tool_call_id }} "
                "{% endif %}{{ message.role }} {{ message.content }} "
                "{% endfor %}assistant"
            ),
        )
        tokenizer = MagicMock()
        tokenizer._tokenizer = inner
        tokenizer.encode.side_effect = inner.encode
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=tokenizer)
        messages = [
            {"role": "user", "content": "Weather?"},
            {"role": "tool", "content": "Sunny", "tool_call_id": "abc123def"},
        ]
        info = create_test_request_info(turns=[sample_turn])
        info.payload_bytes = orjson.dumps({"messages": messages})
        record = RequestRecord(request_info=info, model_name="test-model")

        result = await setup_inference_parser.compute_input_token_count(record)

        expected = inner.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        assert result == len(expected)
        tokenizer.encode.assert_not_called()

    async def test_chat_template_messages_passed_with_role_and_content(
        self, setup_inference_parser, sample_turn
    ):
        """The messages list passed to ``apply_chat_template`` carries
        ``role`` + ``content`` for each message in the wire payload."""
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda x: list(range(len(x.split())))
        tokenizer._tokenizer.apply_chat_template.return_value = [0, 1, 2]
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=tokenizer)

        record = RequestRecord(
            request_info=create_test_request_info(turns=[sample_turn]),
            model_name="test-model",
        )
        await setup_inference_parser.compute_input_token_count(record)

        messages_arg = tokenizer._tokenizer.apply_chat_template.call_args.args[0]
        assert isinstance(messages_arg, list)
        assert all(isinstance(m, dict) for m in messages_arg)
        assert all("role" in m and "content" in m for m in messages_arg)
        assert any(m["role"] == "user" for m in messages_arg)

    async def test_chat_template_counts_tool_text_on_top(
        self, setup_inference_parser, sample_turn
    ):
        """Top-level ``tools`` schemas are absent from the role/content
        messages view, so the templated ISL tokenises them separately and adds
        them on top. Assistant ``tool_calls`` ride in ``messages`` (rendered by
        the template), so they are NOT re-counted via ``tool_texts``."""
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda x: list(range(len(x.split())))
        tokenizer._tokenizer.apply_chat_template.return_value = list(range(17))
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=tokenizer)

        info = create_test_request_info(turns=[sample_turn])
        payload = orjson.loads(info.payload_bytes)
        payload["messages"].append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Paris"}',
                        },
                    }
                ],
            }
        )
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "weather lookup",
                    "parameters": {"type": "object"},
                },
            }
        ]
        info.payload_bytes = orjson.dumps(payload)

        record = RequestRecord(request_info=info, model_name="test-model")
        result = await setup_inference_parser.compute_input_token_count(record)

        # Only the top-level tools schema lands in tool_texts; the assistant
        # tool_calls ride in messages and are counted by the template.
        expected_tool_texts = [
            "get_weather",
            "weather lookup",
            '{"type":"object"}',
        ]
        expected_tool_tokens = len(" ".join(expected_tool_texts).split())
        assert result == 17 + expected_tool_tokens
        tokenizer._tokenizer.apply_chat_template.assert_called_once()

    async def test_chat_template_without_tools_adds_nothing(
        self, setup_inference_parser, sample_turn
    ):
        """No tool text in the payload: the templated count stands alone and
        the bare encoder is never invoked."""
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda x: list(range(len(x.split())))
        tokenizer._tokenizer.apply_chat_template.return_value = list(range(17))
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=tokenizer)

        record = RequestRecord(
            request_info=create_test_request_info(turns=[sample_turn]),
            model_name="test-model",
        )
        result = await setup_inference_parser.compute_input_token_count(record)

        assert result == 17
        tokenizer.encode.assert_not_called()

    async def test_falls_back_when_apply_chat_template_raises(
        self, setup_inference_parser, sample_turn
    ):
        """Models without a chat template configured raise from
        ``apply_chat_template``; the parser must catch and fall back to
        bare-text encoding rather than surface ``None``."""
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda x: list(range(len(x.split())))
        tokenizer._tokenizer.apply_chat_template.side_effect = ValueError(
            "Cannot use apply_chat_template() because tokenizer.chat_template is not set"
        )
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=tokenizer)

        record = RequestRecord(
            request_info=create_test_request_info(turns=[sample_turn]),
            model_name="test-model",
        )
        result = await setup_inference_parser.compute_input_token_count(record)

        # Falls back to bare-text encode of 4 joined texts (8 words).
        assert result == 8
        tokenizer.encode.assert_called_once()

    async def test_falls_back_when_no_apply_chat_template_attribute(
        self, setup_inference_parser, sample_turn
    ):
        """Tiktoken / non-HF tokenizers don't expose ``apply_chat_template``
        — must fall back silently to bare-text encode."""
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda x: list(range(len(x.split())))
        # Replace the auto-MagicMock attribute with a real object that
        # genuinely lacks ``apply_chat_template``.

        class TiktokenLike:
            def encode(self, text):
                return list(range(len(text.split())))

        tokenizer._tokenizer = TiktokenLike()
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=tokenizer)

        record = RequestRecord(
            request_info=create_test_request_info(turns=[sample_turn]),
            model_name="test-model",
        )
        result = await setup_inference_parser.compute_input_token_count(record)

        assert result == 8
        tokenizer.encode.assert_called_once()

    async def test_falls_back_when_template_returns_non_list(
        self, setup_inference_parser, sample_turn
    ):
        """Defensive: if ``apply_chat_template`` returns something other
        than a token-list (string when tokenize=False, mock-by-accident),
        fall back rather than report a meaningless count."""
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda x: list(range(len(x.split())))
        tokenizer._tokenizer.apply_chat_template.return_value = "not a list"
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=tokenizer)

        record = RequestRecord(
            request_info=create_test_request_info(turns=[sample_turn]),
            model_name="test-model",
        )
        result = await setup_inference_parser.compute_input_token_count(record)

        assert result == 8
        tokenizer.encode.assert_called_once()

    async def test_chat_template_none_short_circuits_no_raise(
        self, setup_inference_parser, sample_turn
    ):
        """HF tokenizers with no chat template carry ``chat_template = None``.
        Skip the call entirely (avoids a per-record raise + format on the
        bare-text fallback path) and go straight to text encoding."""
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda x: list(range(len(x.split())))
        tokenizer._tokenizer.chat_template = None
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=tokenizer)

        record = RequestRecord(
            request_info=create_test_request_info(turns=[sample_turn]),
            model_name="test-model",
        )
        result = await setup_inference_parser.compute_input_token_count(record)

        assert result == 8
        tokenizer._tokenizer.apply_chat_template.assert_not_called()
        tokenizer.encode.assert_called_once()


@pytest.mark.asyncio
class TestChatTemplateOptOutDefault:
    """Without ``--apply-chat-template`` (the default), the parser must
    skip the chat-template path entirely even when the payload is
    chat-shape AND the tokenizer has a template configured. ISL falls
    back to bare-text encoding so reported counts match the user's
    ``--isl`` rather than the wrapped wire payload.
    """

    async def test_apply_chat_template_off_falls_back_to_bare_encode(
        self, setup_inference_parser, sample_turn
    ):
        """Default config has ``apply_chat_template=False``. Templated
        ISL must NOT be reported even when the tokenizer would happily
        produce one."""
        # Default config has apply_chat_template=False.
        assert setup_inference_parser.run.cfg.tokenizer.apply_chat_template is False

        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda x: list(range(len(x.split())))
        # Tokenizer is fully capable of templating, but we shouldn't call it.
        tokenizer._tokenizer.apply_chat_template.return_value = list(range(17))
        setup_inference_parser.get_tokenizer = AsyncMock(return_value=tokenizer)

        record = RequestRecord(
            request_info=create_test_request_info(turns=[sample_turn]),
            model_name="test-model",
        )
        result = await setup_inference_parser.compute_input_token_count(record)

        # Bare-text encode of 4 joined texts (8 words), NOT the 17 templated tokens.
        assert result == 8
        tokenizer._tokenizer.apply_chat_template.assert_not_called()
        tokenizer.encode.assert_called_once()


@pytest.mark.asyncio
class TestSpecDecodeDetectionWarnings:
    """A detection problem is reported once per run, not once per record.

    Ambiguity and a raising adapter are properties of the installed adapters,
    not of any one response, so they recur on every record of a run. One
    warning carries the signal; repeats are kept at debug for diagnosis.
    """

    LOGGER = "aiperf.records.inference_result_parser"

    class _GreedyAdapter:
        """Claims any payload, so it collides with the vLLM adapter."""

        @classmethod
        def can_adapt(cls, responses: list[ParsedResponse]) -> bool:
            return any(r.spec_decode_stats for r in responses)

        @classmethod
        def adapt(cls, responses: list[ParsedResponse]) -> None:
            raise AssertionError("an ambiguous payload must never be adapted")

    class _ExplodingAdapter:
        @classmethod
        def can_adapt(cls, responses: list[ParsedResponse]) -> bool:
            raise RuntimeError("third-party adapter blew up")

        @classmethod
        def adapt(cls, responses: list[ParsedResponse]) -> None:
            raise AssertionError("must never be reached")

    @staticmethod
    def _responses() -> list[ParsedResponse]:
        from tests.unit.spec_decode.test_vllm_adapter import SUMMARY_PAYLOAD

        return [
            ParsedResponse(perf_ns=1, spec_decode_stats=SUMMARY_PAYLOAD),
            make_parsed_response(prompt_tokens=10, completion_tokens=7),
        ]

    async def _parse_twice(self, parser, request_record, caplog, adapter, name):
        from aiperf.plugin.enums import PluginType
        from tests.harness import mock_plugin

        setup_parser_responses(parser, self._responses())
        with (
            mock_plugin(PluginType.SPEC_DECODE_ADAPTER, name, adapter),
            caplog.at_level(logging.DEBUG, logger=self.LOGGER),
        ):
            await parser.process_valid_record(request_record)
            await parser.process_valid_record(request_record)
        return [r for r in caplog.records if r.name == self.LOGGER]

    async def test_ambiguity_warns_once_per_run(
        self, server_token_parser, request_record, caplog
    ):
        records = await self._parse_twice(
            server_token_parser, request_record, caplog, self._GreedyAdapter, "greedy"
        )
        ambiguous = [r for r in records if "Ambiguous" in r.getMessage()]
        assert [r.levelno for r in ambiguous] == [logging.WARNING, logging.DEBUG]

    async def test_raising_adapter_warns_once_per_run(
        self, server_token_parser, request_record, caplog
    ):
        records = await self._parse_twice(
            server_token_parser,
            request_record,
            caplog,
            self._ExplodingAdapter,
            "exploding",
        )
        raised = [r for r in records if "raised during detection" in r.getMessage()]
        assert [r.levelno for r in raised] == [logging.WARNING, logging.DEBUG]


@pytest.mark.asyncio
class TestSpecDecodeRequestCardinality:
    """An ``n > 1`` request never yields a single-sequence acceptance record.

    Counting payloads alone is not enough: a sibling sequence that never
    drafted carries no payload, so an ``n = 2`` stream can arrive with exactly
    one, beside request-level usage covering both sequences. The request's own
    ``n`` is the ground truth for how many sequences the usage spans.
    """

    @staticmethod
    def _with_n(request_record, n: int | None):
        payload = orjson.loads(request_record.request_info.payload_bytes)
        if n is None:
            payload.pop("n", None)
        else:
            payload["n"] = n
        request_record.request_info.payload_bytes = orjson.dumps(payload)
        return request_record

    async def _parse(self, parser, request_record, spy_tokenizer):
        from tests.unit.spec_decode.test_vllm_adapter import SUMMARY_PAYLOAD

        parser.get_tokenizer = AsyncMock(return_value=spy_tokenizer)
        setup_parser_responses(
            parser,
            [
                ParsedResponse(perf_ns=1, spec_decode_stats=SUMMARY_PAYLOAD),
                make_parsed_response(prompt_tokens=10, completion_tokens=7),
            ],
        )
        # The same single decode parse_request_record hands to
        # process_valid_record.
        inputs = parser._extract_payload_inputs_for_record(request_record)
        return await parser.process_valid_record(request_record, inputs=inputs)

    async def test_single_sequence_request_yields_a_record(
        self, server_token_parser, request_record, spy_tokenizer
    ):
        result = await self._parse(
            server_token_parser, self._with_n(request_record, None), spy_tokenizer
        )
        assert result.spec_decode_acceptance is not None

    async def test_multi_sequence_request_with_one_payload_yields_none(
        self, server_token_parser, request_record, spy_tokenizer
    ):
        result = await self._parse(
            server_token_parser, self._with_n(request_record, 2), spy_tokenizer
        )
        assert result.spec_decode_acceptance is None

    async def test_multi_prompt_request_with_one_payload_yields_none(
        self, server_token_parser, request_record, spy_tokenizer
    ):
        """SGLang streams one prompt's details for a batched ``n=1`` request."""
        payload = orjson.loads(request_record.request_info.payload_bytes)
        payload.pop("n", None)
        payload["prompt"] = ["first prompt", "second prompt"]
        request_record.request_info.payload_bytes = orjson.dumps(payload)
        result = await self._parse(server_token_parser, request_record, spy_tokenizer)
        assert result.spec_decode_acceptance is None

    async def test_stripped_payload_uses_worker_sequence_count(
        self, server_token_parser, request_record, spy_tokenizer
    ):
        """The worker counts sequences before it strips the payload bytes."""
        request_record.request_info.payload_bytes = None
        request_record.request_info.num_choices = 2
        result = await self._parse(server_token_parser, request_record, spy_tokenizer)
        assert result.spec_decode_acceptance is None


@pytest.mark.asyncio
class TestSpecDecodeZeroStepRecords:
    """A record exists only for a request that speculated, on every engine.

    vLLM always serializes its per-request accumulator, so a request that never
    ran a verify step (``max_tokens: 1``, EOS first, an NGram drafter that never
    matched) arrives with a zero-step payload; TensorRT-LLM omits the payload in
    the same situation. The parser normalizes both to an absent record so the
    per-request means cover only requests that speculated, and flags the
    request so the run can still count it.
    """

    ZERO_STEP_VLLM_PAYLOAD = {
        "mean_acceptance_length": 1.0,
        "draft_acceptance_rate": 0.0,
        "acceptance_histogram": [0, 0, 0, 0],
        "num_spec_steps": 0,
        "num_accepted_draft_tokens": 0,
        "num_draft_tokens": 0,
        "num_spec_tokens": 3,
        "per_step_accepted": None,
        "per_step_drafted": None,
    }

    FULLY_REJECTED_VLLM_PAYLOAD = {
        "mean_acceptance_length": 1.0,
        "draft_acceptance_rate": 0.0,
        "acceptance_histogram": [5, 0, 0, 0],
        "num_spec_steps": 5,
        "num_accepted_draft_tokens": 0,
        "num_draft_tokens": 15,
        "num_spec_tokens": 3,
    }

    class _ZeroStepAdapter:
        """A non-vLLM engine that, like vLLM, reports requests that never drafted."""

        @classmethod
        def can_adapt(cls, responses: list[ParsedResponse]) -> bool:
            return any(
                (r.spec_decode_stats or {}).get("zero_step_engine") for r in responses
            )

        @classmethod
        def adapt(cls, responses: list[ParsedResponse]) -> SpecDecodeAcceptanceRecord:
            return SpecDecodeAcceptanceRecord(
                engine="zero_step_engine",
                mean_acceptance_length=1.0,
                draft_acceptance_rate=0.0,
                acceptance_histogram={},
                num_spec_steps=0,
                num_accepted_draft_tokens=0,
                num_draft_tokens=0,
                num_spec_tokens=3,
            )

    @staticmethod
    async def _parse(parser, request_record, payload: dict | None):
        setup_parser_responses(
            parser,
            [
                ParsedResponse(perf_ns=1, spec_decode_stats=payload),
                make_parsed_response(prompt_tokens=10, completion_tokens=1),
            ],
        )
        return await parser.process_valid_record(request_record)

    async def test_process_valid_record_zero_step_payload_drops_record_and_flags(
        self, server_token_parser, request_record
    ):
        result = await self._parse(
            server_token_parser, request_record, self.ZERO_STEP_VLLM_PAYLOAD
        )

        assert result.spec_decode_acceptance is None
        assert result.spec_decode_zero_step is True

    async def test_process_valid_record_zero_step_from_any_adapter_drops_record(
        self, server_token_parser, request_record
    ):
        """The drop lives in the parser, so an adapter need not repeat the rule."""
        with mock_plugin(
            PluginType.SPEC_DECODE_ADAPTER, "zero_step_engine", self._ZeroStepAdapter
        ):
            result = await self._parse(
                server_token_parser, request_record, {"zero_step_engine": True}
            )

        assert result.spec_decode_acceptance is None
        assert result.spec_decode_zero_step is True

    async def test_process_valid_record_fully_rejected_payload_keeps_record(
        self, server_token_parser, request_record
    ):
        result = await self._parse(
            server_token_parser, request_record, self.FULLY_REJECTED_VLLM_PAYLOAD
        )

        record = result.spec_decode_acceptance
        assert record is not None
        assert record.num_spec_steps == 5
        assert record.acceptance_histogram == {0: 5}
        assert record.mean_acceptance_length == 1.0
        assert record.draft_acceptance_rate == 0.0
        assert result.spec_decode_zero_step is False

    @pytest.mark.parametrize(
        "payload",
        [
            param(None, id="spec_decode_off"),
            param({**ZERO_STEP_VLLM_PAYLOAD, "num_draft_tokens": 3}, id="drafts_without_steps"),
        ],
    )  # fmt: skip
    async def test_process_valid_record_without_clean_zero_step_is_not_flagged(
        self, server_token_parser, request_record, payload
    ):
        """Only a clean zero-step payload counts as "never speculated": spec
        decode off has no payload, and drafts without steps is malformed."""
        result = await self._parse(server_token_parser, request_record, payload)

        assert result.spec_decode_acceptance is None
        assert result.spec_decode_zero_step is False

    async def test_process_valid_record_drafts_without_steps_warns(
        self, server_token_parser, request_record, caplog
    ):
        payload = {**self.ZERO_STEP_VLLM_PAYLOAD, "num_draft_tokens": 3}
        with caplog.at_level(logging.WARNING):
            await self._parse(server_token_parser, request_record, payload)

        assert any(
            r.levelno == logging.WARNING and "malformed" in r.getMessage()
            for r in caplog.records
        )

    async def test_process_valid_record_zero_step_drop_logs_below_warning(
        self, server_token_parser, request_record, caplog
    ):
        # The fixture mocks the parser's own log methods; adapters and the
        # detection path log through module loggers, which caplog sees.
        with caplog.at_level(logging.WARNING):
            await self._parse(
                server_token_parser, request_record, self.ZERO_STEP_VLLM_PAYLOAD
            )

        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        server_token_parser.warning.assert_not_called()
        server_token_parser.error.assert_not_called()
        messages = [
            arg() if callable(arg) else arg
            for arg in (c.args[0] for c in server_token_parser.debug.call_args_list)
        ]
        assert any("zero-step" in m for m in messages)
