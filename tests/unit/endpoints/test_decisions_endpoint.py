# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import sys
import traceback
from copy import deepcopy
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import orjson
import pytest
from pytest import param

from aiperf.common.models import (
    AwsEventStreamMessage,
    BinaryResponse,
    ErrorDetails,
    SSEMessage,
    TextResponse,
    Turn,
)
from aiperf.endpoints.decisions import OpenAIDecisionsEndpoint, SystemOneEndpoint
from aiperf.plugin import plugins
from aiperf.plugin.enums import PluginType
from aiperf.workers.inference_client import InferenceClient
from tests.unit.endpoints.conftest import (
    create_mock_response,
    create_model_endpoint,
    create_request_info,
)

DecisionCase = tuple[
    OpenAIDecisionsEndpoint | SystemOneEndpoint, dict[str, Any], dict[str, Any]
]


@pytest.fixture(params=["decisions", "systemone"])
def case(request: pytest.FixtureRequest) -> DecisionCase:
    dialect = request.param
    endpoint_type = (
        OpenAIDecisionsEndpoint if dialect == "decisions" else SystemOneEndpoint
    )
    endpoint = endpoint_type(create_model_endpoint(dialect))
    question = {"type": "predicate", "instructions": "Is it useful?"}
    answer = {"type": "predicate", "name": None, "probability": 0.8}
    body = {"model": "test-model", "input": "evidence", "questions": [question]}
    response = {"model": "test-model", "answers": [answer]}
    if dialect == "systemone":
        body = {
            "model": "test-model",
            "state": "evidence",
            "questions": {"q": {"type": "noul", "instructions": "Is it useful?"}},
        }
        response = {
            "model": "test-model",
            "answers": {"q": {"type": "noul", "noul": 0.8}},
        }
    return endpoint, body, response


def create_record(body: dict, response: dict) -> Mock:
    record = Mock(error=None, status=200, _parsed_responses_cache=None)
    record.request_info.payload_bytes = orjson.dumps(body)
    record.responses = [create_mock_response(json_data=response)]
    return record


def test_exact_raw_payload_and_no_mutation(case: DecisionCase) -> None:
    endpoint, body, _ = case
    original = deepcopy(body)
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    assert endpoint.format_payload(info) == original
    assert body == original


def test_raw_header_validation_does_not_copy_payload(case: DecisionCase) -> None:
    endpoint, body, _ = case
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    with patch(
        "aiperf.endpoints.decisions.deepcopy",
        side_effect=AssertionError("Unexpected payload copy"),
    ):
        assert endpoint.get_endpoint_headers(info) == {}
    copied = endpoint.format_payload(info)
    assert copied == body
    assert copied is not body
    assert copied["questions"] is not body["questions"]


@pytest.mark.parametrize("valid_current", [True, False])
def test_raw_header_validation_uses_current_turn(
    case: DecisionCase, valid_current: bool
) -> None:
    endpoint, body, _ = case
    invalid = {**body, "model": ""}
    info = create_request_info(
        endpoint.model_endpoint,
        turns=[
            Turn(raw_payload=invalid if valid_current else body),
            Turn(raw_payload=body if valid_current else invalid),
        ],
    )
    if valid_current:
        assert endpoint.get_endpoint_headers(info) == {}
    else:
        with pytest.raises(ValueError, match="Explicit model is required"):
            endpoint.get_endpoint_headers(info)
    with pytest.raises(ValueError, match="exactly one raw payload"):
        endpoint.format_payload(info)


def test_structured_response_is_not_text_and_usage_unknown(case: DecisionCase) -> None:
    endpoint, _, body = case
    parsed = endpoint.parse_response(create_mock_response(json_data=body))
    assert parsed.data.body == body
    assert parsed.data.get_text() == ""
    assert parsed.usage is None
    assert parsed.metadata["decision_question_count"] == 1
    assert parsed.metadata["decision_refusal_count"] == 0


def test_measured_generated_usage_is_not_forced_to_zero(case: DecisionCase) -> None:
    endpoint, _, body = case
    body["usage"] = {"input_tokens": 10, "output_tokens": 1}
    parsed = endpoint.parse_response(create_mock_response(json_data=body))
    assert parsed.usage.prompt_tokens == 10
    assert parsed.usage.completion_tokens == 1


def test_validated_cache_writes_are_included_in_input_total(case: DecisionCase) -> None:
    endpoint, body, response = case
    response["usage"] = {
        "input_tokens": 2048,
        "input_tokens_details": {"cached_tokens": 512, "cache_write_tokens": 1024},
    }
    original = deepcopy(response)
    record = create_record(body, response)
    parsed = endpoint.extract_response_data(record)[0]
    assert record.error is None
    assert parsed.usage.prompt_tokens == 2048
    assert parsed.usage.prompt_cache_read_tokens == 512
    assert parsed.usage.prompt_cache_write_tokens == 1024
    assert "cache_creation_input_tokens" not in parsed.usage
    assert parsed.data.body == response == original


@pytest.mark.parametrize(
    "selector", [{}, {"format": "oai"}, {"format": "sglang_native"}]
)
def test_rejects_all_nvext_envelopes(
    case: DecisionCase, selector: dict[str, Any]
) -> None:
    endpoint, body, _ = case
    body["nvext"] = selector
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    with pytest.raises(ValueError, match="nvext"):
        endpoint.get_endpoint_headers(info)


@pytest.mark.parametrize(
    "bad", [None, {}, {"error": "failure"}, {"model": "x", "answers": []}]
)
def test_malformed_http_success_rejected(case: DecisionCase, bad: Any) -> None:
    endpoint, _, _ = case
    with pytest.raises(ValueError):
        endpoint.parse_response(create_mock_response(json_data=bad))


def test_malformed_decision_json_keeps_response_private(
    case: DecisionCase, caplog: pytest.LogCaptureFixture
) -> None:
    endpoint, body, response = case
    marker = "SYNTHETIC_PRIVATE_DECISION_PAYLOAD_1644_QUIET_DECODE"
    raw = '{"sensitive":"' + marker + '","unfinished":'
    wire = TextResponse(perf_ns=123, text=raw, content_type="application/json")
    record = create_record(body, response)
    record.responses = [wire]
    with caplog.at_level(logging.WARNING):
        assert endpoint.extract_response_data(record) == []
        with pytest.raises(ValueError) as error:
            endpoint.parse_response(wire)
    assert record.error is not None
    assert marker not in record.error.model_dump_json()
    assert marker not in str(error.value)
    assert marker not in "".join(traceback.format_exception(error.value))
    assert error.value.__cause__ is None
    assert error.value.__context__ is None
    assert not caplog.records
    assert record._parsed_responses_cache == []
    assert endpoint.extract_response_data(record) == []
    assert record.responses == [wire]
    assert record.responses[0] is wire
    assert wire.get_raw() == raw


def test_non_text_decision_response_is_record_error(case: DecisionCase) -> None:
    endpoint, body, response = case
    wire = BinaryResponse(
        perf_ns=123,
        raw_bytes=orjson.dumps(response),
        content_type="application/octet-stream",
    )
    record = create_record(body, response)
    record.responses = [wire]
    assert endpoint.extract_response_data(record) == []
    assert record.error is not None
    assert record.responses == [wire]
    assert wire.get_raw() == orjson.dumps(response)


@pytest.mark.parametrize(
    "error", [None, False, 0, "", {}, [], "failure", {"message": "failure"}]
)
def test_nullable_decision_error_requires_null_for_success(
    case: DecisionCase, error: Any
) -> None:
    endpoint, body, response = case
    response["error"] = error
    record = create_record(body, response)
    wire = TextResponse(
        perf_ns=123,
        text=orjson.dumps(response).decode(),
        content_type="application/json",
    )
    record.responses = [wire]
    parsed = endpoint.extract_response_data(record)
    if error is None:
        assert record.error is None
        assert parsed[0].data.body == response
    else:
        assert parsed == []
        assert "Expected successful decision JSON" in record.error.message
    assert record.responses == [wire]


@pytest.mark.parametrize("value", [-0.1, 1.1, True, "0.8", float("inf"), float("nan")])
def test_invalid_probability_rejected(case: DecisionCase, value: Any) -> None:
    endpoint, _, body = case
    answers = body["answers"]
    answer = answers[0] if isinstance(answers, list) else answers["q"]
    answer["probability" if isinstance(answers, list) else "noul"] = value
    with pytest.raises(ValueError):
        endpoint.parse_response(create_mock_response(json_data=body))


def test_question_count_mismatch_becomes_record_error(case: DecisionCase) -> None:
    endpoint, body, response = case
    if isinstance(body["questions"], list):
        body["questions"].append(deepcopy(body["questions"][0]))
    else:
        body["questions"]["q2"] = deepcopy(body["questions"]["q"])
    record = create_record(body, response)
    assert endpoint.extract_response_data(record) == []
    assert record.error is not None


@pytest.mark.parametrize("name", ["decisions", "systemone"])
def test_registry_non_generating_non_streaming(name):
    entry = plugins.get_entry(PluginType.ENDPOINT, name)
    assert entry.metadata["supports_streaming"] is False
    assert entry.metadata["produces_tokens"] is False
    assert entry.metadata["tokenizes_input"] is False
    assert entry.metadata["requires_request_payload"] is True


def test_complete_choice_and_score_correlation(case: DecisionCase) -> None:
    endpoint, body, response = case
    questions = [
        {
            "type": "choice",
            "instructions": "Choose",
            "choices": [{"value": True}, {"value": "true"}],
        },
        {
            "type": "score",
            "instructions": "Rate",
            "levels": [{"label": "low"}, {"label": "high"}],
        },
    ]
    answers = [
        {
            "type": "choice",
            "name": "",
            "choice": True,
            "confidence": 0.4,
            "probabilities": [
                {"value": True, "probability": 0.8},
                {"value": "true", "probability": 0.2},
            ],
        },
        {
            "type": "score",
            "name": "",
            "score": 0.2,
            "confidence": 0.3,
            "probabilities": [
                {"value": 0, "label": "low", "probability": 0.8},
                {"value": 1, "label": "high", "probability": 0.2},
            ],
        },
    ]
    for question in questions:
        question["name"] = ""
    if endpoint.systemone:
        questions = {
            "q1": {"type": "choice", "criteria": {"true": "yes", "other": "no"}},
            "q2": {"type": "score", "criteria": ["low", "high"]},
        }
        answers = {
            "q1": {
                "type": "choice",
                "choice": "true",
                "confidence": 0.4,
                "probabilities": {"true": 0.8, "other": 0.2},
            },
            "q2": {
                "type": "score",
                "score": 0.2,
                "confidence": 0.3,
                "probabilities": {"0": 0.8, "1": 0.2},
                "legend": {"0": "low", "1": "high"},
            },
        }
    body["questions"], response["answers"] = questions, answers
    record = create_record(body, response)
    parsed = endpoint.extract_response_data(record)
    assert record.error is None
    assert len(parsed) == 1
    assert parsed[0].metadata["decision_question_count"] == 2
    assert endpoint.extract_response_data(record) is parsed
    assert endpoint.build_assistant_turn(record) is None
    assert parsed[0].data.get_text() == ""


def test_refusal_and_names_are_not_invented():
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    parsed = endpoint.parse_response(
        create_mock_response(
            json_data={
                "model": "test-model",
                "answers": [{"name": None, "type": "refusal"}],
            }
        )
    )
    assert parsed.metadata["decision_refusal_count"] == 1


def test_mmap_payload_and_user_text_messages():
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "evidence"}]}
        ],
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    info = create_request_info(endpoint.model_endpoint)
    info.payload_bytes = orjson.dumps(body)
    assert endpoint.format_payload(info) == body
    assert endpoint.get_endpoint_headers(info) == {}


@pytest.mark.parametrize(
    "message_type",
    ["function_call", "function_call_output", None, 1, {}, []],
)
def test_openai_rejects_non_message_input_item_type(message_type: Any) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": [{"type": message_type, "role": "user", "content": "evidence"}],
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    info = create_request_info(endpoint.model_endpoint)
    info.payload_bytes = orjson.dumps(body)
    with pytest.raises(ValueError, match="Only user text messages"):
        endpoint.get_endpoint_headers(info)


@pytest.mark.parametrize("explicit_type", [False, True])
def test_openai_accepts_user_message_with_optional_type(explicit_type: bool) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    message = {"role": "user", "content": "evidence"}
    if explicit_type:
        message["type"] = "message"
    body = {
        "model": "test-model",
        "input": [message],
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    info = create_request_info(endpoint.model_endpoint)
    info.payload_bytes = orjson.dumps(body)
    assert endpoint.format_payload(info) == body


@pytest.mark.parametrize("status", [None, 201, 202, 204, 400, 500])
def test_non_200_decision_response_is_record_error_before_decode(
    case: DecisionCase, status: int | None
) -> None:
    endpoint, body, response = case
    record = create_record(body, response)
    record.status = status
    wire = record.responses[0]
    assert endpoint.extract_response_data(record) == []
    assert "HTTP 200" in record.error.message
    assert record._parsed_responses_cache == []
    assert record.responses == [wire]
    wire.get_json.assert_not_called()


def test_decision_transport_error_is_preserved_without_decode(
    case: DecisionCase,
) -> None:
    endpoint, body, response = case
    record = create_record(body, response)
    error = ErrorDetails.from_exception(RuntimeError("transport failure"))
    record.error = error
    record.status = 503
    wire = record.responses[0]
    assert endpoint.extract_response_data(record) == []
    assert record.error is error
    assert record.responses == [wire]
    wire.get_json.assert_not_called()


@pytest.mark.parametrize("stream_type", [SSEMessage, AwsEventStreamMessage])
def test_single_streamed_decision_response_is_record_error(
    case: DecisionCase, stream_type: type[SSEMessage | AwsEventStreamMessage]
) -> None:
    endpoint, body, response = case
    record = create_record(body, response)
    payload = orjson.dumps(response)
    wire = (
        SSEMessage.parse(f"data: {payload.decode()}\n\n", perf_ns=123)
        if stream_type is SSEMessage
        else AwsEventStreamMessage(perf_ns=123, line=payload.decode(), raw_line=payload)
    )
    record.responses = [wire]
    assert wire.get_json() == response
    with patch.object(
        stream_type, "get_json", side_effect=AssertionError("Unexpected decode")
    ):
        assert endpoint.extract_response_data(record) == []
    assert "non-streaming" in record.error.message
    assert record._parsed_responses_cache == []
    assert record.responses == [wire]


def test_single_json_decision_response_is_accepted(case: DecisionCase) -> None:
    endpoint, body, response = case
    record = create_record(body, response)
    wire = TextResponse(
        perf_ns=123,
        text=orjson.dumps(response).decode(),
        content_type="application/json",
    )
    record.responses = [wire]
    assert endpoint.extract_response_data(record)[0].data.body == response
    assert record.error is None
    assert record.responses == [wire]


@pytest.mark.parametrize(
    "key,value", [("input_tokens", -1), ("output_tokens", True), ("total_tokens", 12)]
)
def test_invalid_measured_usage_is_unknown(
    case: DecisionCase, key: str, value: Any
) -> None:
    endpoint, _, body = case
    body["usage"] = {
        "input_tokens": 10,
        "output_tokens": 1,
        "total_tokens": 11,
        key: value,
    }
    parsed = endpoint.parse_response(create_mock_response(json_data=body))
    assert key not in parsed.usage
    assert parsed.data.body == body


@pytest.mark.parametrize("wrong", [False, True])
def test_missing_or_wrong_score_labels_rejected(
    case: DecisionCase, wrong: bool
) -> None:
    endpoint, body, response = case
    if endpoint.systemone:
        body["questions"] = {"q": {"type": "score", "criteria": ["low", "high"]}}
        answer = {
            "type": "score",
            "score": 0.2,
            "confidence": 0.5,
            "probabilities": {"0": 0.8, "1": 0.2},
        }
        if wrong:
            answer["legend"] = {"0": "wrong", "1": "high"}
        response["answers"] = {"q": answer}
    else:
        body["questions"] = [
            {
                "type": "score",
                "instructions": "Rate",
                "levels": [{"label": "low"}, {"label": "high"}],
            }
        ]
        answer = {
            "type": "score",
            "name": None,
            "score": 0.2,
            "confidence": 0.5,
            "probabilities": [
                {"value": 0, "probability": 0.8},
                {"value": 1, "label": "high", "probability": 0.2},
            ],
        }
        if wrong:
            answer["probabilities"][0]["label"] = "wrong"
        response["answers"] = [answer]
    record = create_record(body, response)
    assert endpoint.extract_response_data(record) == []
    assert record.error is not None


def test_omitted_optional_answer_name_is_valid():
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    parsed = endpoint.parse_response(
        create_mock_response(
            json_data={
                "model": "test-model",
                "answers": [{"type": "predicate", "probability": 0.8}],
            }
        )
    )
    assert "name" not in parsed.data.body["answers"][0]


@pytest.mark.parametrize(
    "details",
    [
        {"input_tokens_details": {"cached_tokens": -1}},
        {"input_tokens_details": {"cached_tokens": True}},
        {"input_tokens_details": {"cache_write_tokens": 11}},
        {"output_tokens_details": {"reasoning_tokens": 2}},
    ],
)
def test_invalid_nested_token_usage_is_unknown(
    case: DecisionCase, details: dict[str, Any]
) -> None:
    endpoint, _, body = case
    body["usage"] = {"input_tokens": 10, "output_tokens": 1, **details}
    parsed = endpoint.parse_response(create_mock_response(json_data=body))
    assert not set(details).intersection(parsed.usage)
    assert parsed.usage.prompt_tokens == 10
    assert parsed.usage.completion_tokens == 1
    assert parsed.data.body == body


@pytest.mark.parametrize("score", [1.3, 0.65, float("nan"), float("inf")])
def test_three_level_score_is_expected_zero_based_ordinal(
    case: DecisionCase, score: float
) -> None:
    endpoint, _, response = case
    labels = ["low", "medium", "high"]
    probabilities = [0.2, 0.3, 0.5]
    answer = {
        "type": "score",
        "score": score,
        "confidence": 0.5,
        "probabilities": [
            {"value": i, "label": label, "probability": probability}
            for i, (label, probability) in enumerate(
                zip(labels, probabilities, strict=True)
            )
        ],
    }
    if endpoint.systemone:
        answer["probabilities"] = {str(i): p for i, p in enumerate(probabilities)}
        answer["legend"] = {str(i): label for i, label in enumerate(labels)}
    response["answers"] = {"q": answer} if endpoint.systemone else [answer]
    wire = create_mock_response(json_data=response)
    if score == 1.3:
        assert endpoint.parse_response(wire).data.body == response
    else:
        with pytest.raises(ValueError, match="expected ordinal"):
            endpoint.parse_response(wire)


@pytest.mark.parametrize(
    "values,choice,error",
    [
        param([1, "true"], True, "Choice values must be strings or booleans", id="numeric-value"),
        param(["true", "false"], "true", "Candidate types/values differ", id="wrong-values"),
        param([True, "true"], 1, "Choice values must be strings or booleans", id="numeric-choice"),
        param([True, True], True, "Invalid typed decision choice", id="duplicate-value"),
        param([True], True, "Candidate types/values differ", id="missing-candidate"),
        param([True, "true", "extra"], True, "Candidate types/values differ", id="extra-candidate"),
    ],
)  # fmt: skip
def test_openai_choice_candidate_mismatch_is_record_error(
    values: list[str | bool | int], choice: str | bool | int, error: str
) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": "evidence",
        "questions": [
            {
                "type": "choice",
                "instructions": "Choose",
                "choices": [{"value": True}, {"value": "true"}],
            }
        ],
    }
    response = {
        "model": "test-model",
        "answers": [
            {
                "type": "choice",
                "choice": choice,
                "confidence": 0.5,
                "probabilities": [
                    {"value": value, "probability": 1 / len(values)} for value in values
                ],
            }
        ],
    }
    record = create_record(body, response)
    assert endpoint.extract_response_data(record) == []
    assert error in record.error.message


@pytest.mark.parametrize(
    "fault,error",
    [
        param(None, None, id="reordered"),
        param("position_score", "expected ordinal", id="position-score"),
        param("label", "Score labels", id="wrong-label"),
        param("duplicate", "zero-based score ordinals", id="duplicate"),
        param("gap", "zero-based score ordinals", id="missing-ordinal"),
        param("boolean", "zero-based score ordinals", id="boolean"),
        param("float", "zero-based score ordinals", id="float"),
        param("negative", "zero-based score ordinals", id="negative"),
    ],
)  # fmt: skip
def test_openai_score_distribution_binds_values_to_ordinals(
    fault: str | None, error: str | None
) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    labels = ["low", "medium", "high"]
    probabilities = [0.2, 0.3, 0.5]
    values = [
        {"value": i, "label": labels[i], "probability": probabilities[i]}
        for i in (2, 0, 1)
    ]
    body = {
        "model": "test-model",
        "input": "evidence",
        "questions": [
            {
                "type": "score",
                "instructions": "Rate",
                "levels": [{"label": label} for label in labels],
            }
        ],
    }
    answer = {
        "type": "score",
        "score": 0.8 if fault == "position_score" else 1.3,
        "confidence": 0.5,
        "probabilities": values,
    }
    if fault == "label":
        values[0]["label"] = "low"
    elif fault in ("duplicate", "gap", "boolean", "float", "negative"):
        values[1]["value"] = {
            "duplicate": 2,
            "gap": 3,
            "boolean": False,
            "float": 0.0,
            "negative": -1,
        }[fault]
    record = create_record(body, {"model": "test-model", "answers": [answer]})
    parsed = endpoint.extract_response_data(record)
    if error is None:
        assert record.error is None
        assert parsed[0].data.body["answers"][0]["probabilities"] == values
    else:
        assert parsed == []
        assert error in record.error.message


def test_refusal_cannot_contain_manufactured_answer_data():
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    with pytest.raises(ValueError, match="manufactured answer"):
        endpoint.parse_response(
            create_mock_response(
                json_data={
                    "model": "test-model",
                    "answers": [{"type": "refusal", "probability": 0.0}],
                }
            )
        )


def test_refusal_name_must_match_request():
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": "evidence",
        "questions": [
            {"type": "predicate", "name": "expected", "instructions": "Useful?"}
        ],
    }
    response = {
        "model": "test-model",
        "answers": [{"type": "refusal", "name": "wrong"}],
    }
    record = create_record(body, response)
    assert endpoint.extract_response_data(record) == []
    assert "names/order" in record.error.message


@pytest.mark.parametrize(
    "kind", [param("predicate", id="answer"), param("refusal", id="refusal")],
)  # fmt: skip
def test_named_questions_require_echoed_answer_names(kind: str) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    request = {
        "model": "test-model",
        "input": "evidence",
        "questions": [
            {"type": "predicate", "name": "department", "instructions": "Useful?"}
        ],
    }
    answer: dict[str, Any] = {"type": kind}
    if kind == "predicate":
        answer["probability"] = 0.8
    record = create_record(request, {"model": "test-model", "answers": [answer]})
    assert endpoint.extract_response_data(record) == []
    assert "names/order" in record.error.message


def test_decisions_refusal_does_not_accept_chat_refusal_text() -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    with pytest.raises(ValueError, match="Refusal contains"):
        endpoint.parse_response(
            create_mock_response(
                json_data={
                    "model": "test-model",
                    "answers": [
                        {"type": "refusal", "name": None, "refusal": "Declined"}
                    ],
                }
            )
        )


@pytest.mark.parametrize("field", ["images", "assets"])
def test_image_request_fields_rejected_before_dispatch(
    case: DecisionCase, field: str
) -> None:
    endpoint, body, _ = case
    body[field] = {"photo": {"type": "image", "format": "png", "data_base64": "AA=="}}
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    with pytest.raises(ValueError, match="text inputs only"):
        endpoint.get_endpoint_headers(info)


@pytest.mark.parametrize("kind", ["predicate", "choice", "score"])
@pytest.mark.parametrize(
    "instructions,valid",
    [
        param("Useful?", True, id="string"),
        param([{"type": "input_text", "text": "Useful?"}], True, id="text-parts"),
        param([{"text": "Useful?"}], True, id="default-text-part"),
        param([{"type": None, "text": "Useful?"}], False, id="null-part-type"),
        param([{"type": "unknown", "text": "Useful?"}], False, id="unknown-part-type"),
        param([{"type": "input_json", "data": {"urgent": True}}], True, id="json-object"),
        param([{"type": "input_json", "data": [{"urgent": True}]}], True, id="json-objects"),
        param([{"type": "input_json", "data": []}], True, id="empty-json-objects"),
        param([{"data": {"urgent": True}}], True, id="default-json-object"),
        param([{"data": [{"urgent": True}]}], True, id="default-json-objects"),
        param([{"type": None, "data": {}}], False, id="null-json-part-type"),
        param([{"type": "unknown", "data": {}}], False, id="unknown-json-part-type"),
        param([{"type": "input_json", "data": [True]}], False, id="json-scalar-array"),
        param([{"type": "input_json", "data": True}], False, id="json-scalar"),
        param([{"type": "input_json"}], False, id="missing-json-data"),
        param([], False, id="empty-instruction-parts"),
        param([{"type": "input_image", "image_url": "data:image/png;base64,AA=="}], False, id="image"),
        param([{"type": "input_text", "text": "Useful?"}, {"type": "input_image", "image_url": "https://example.com/image.png"}], False, id="mixed"),
    ],
)  # fmt: skip
def test_question_instructions_remain_text_only(
    kind: str, instructions: Any, valid: bool
) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": "evidence",
        "questions": [{"type": kind, "instructions": instructions}],
    }
    if kind == "choice":
        body["questions"][0]["choices"] = [{"value": True}, {"value": "true"}]
    elif kind == "score":
        body["questions"][0]["levels"] = [{"label": "low"}, {"label": "high"}]
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
        assert endpoint.format_payload(info) == body
    else:
        with pytest.raises(ValueError, match="text content"):
            endpoint.get_endpoint_headers(info)


@pytest.mark.parametrize("preformatted", [False, True])
@pytest.mark.parametrize("explicit_type", [False, True])
@pytest.mark.parametrize(
    "shape,limit,valid",
    [
        param("object-depth", 32, True, id="object-depth-limit"),
        param("object-depth", 33, False, id="object-depth-overflow"),
        param("array-depth", 32, True, id="array-depth-limit"),
        param("array-depth", 33, False, id="array-depth-overflow"),
        param("values", 10_000, True, id="value-count-limit"),
        param("values", 10_001, False, id="value-count-overflow"),
        param("bytes", 256 * 1024, True, id="compact-byte-limit"),
        param("bytes", 256 * 1024 + 1, False, id="compact-byte-overflow"),
        param("utf8-bytes", 256 * 1024, True, id="compact-utf8-byte-limit"),
        param("utf8-bytes", 256 * 1024 + 1, False, id="compact-utf8-byte-overflow"),
        param("escaped-bytes", 256 * 1024, True, id="compact-escaped-byte-limit"),
        param("escaped-bytes", 256 * 1024 + 1, False, id="compact-escaped-byte-overflow"),
    ],
)  # fmt: skip
def test_openai_input_json_data_limits(
    shape: str, limit: int, valid: bool, preformatted: bool, explicit_type: bool
) -> None:
    if shape.endswith("depth"):
        array_root = shape == "array-depth"
        data: Any = {}
        for _ in range(limit - 1 - int(array_root)):
            data = {"child": data}
        if array_root:
            data = [data]
    elif shape == "values":
        data = {"items": list(range(limit - 2))}
    else:
        empty_size = len(orjson.dumps({"text": ""}))
        size = limit - empty_size
        if shape == "utf8-bytes":
            text = "é" * (size // 2) + "a" * (size % 2)
        elif shape == "escaped-bytes":
            text = "\n" * (size // 2) + "a" * (size % 2)
        else:
            text = "a" * size
        data = {"text": text}
        assert len(orjson.dumps(data)) == limit
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    part = {**({"type": "input_json"} if explicit_type else {}), "data": data}
    body = {
        "model": "test-model",
        "input": [{"role": "user", "content": [part]}],
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if preformatted:
        info.payload_bytes = orjson.dumps(body)
    before = orjson.dumps(body)
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
    else:
        with pytest.raises(ValueError, match="text content"):
            endpoint.get_endpoint_headers(info)
    assert orjson.dumps(body) == before


@pytest.mark.parametrize(
    "shape", ["value", "key", "multiple-values", "keys-and-values"]
)
@pytest.mark.parametrize("explicit_type", [False, True])
def test_openai_input_json_obviously_oversized_data_rejected_before_encoding(
    shape: str,
    explicit_type: bool,
) -> None:
    large = "a" * (256 * 1024 + 1)
    if shape == "value":
        data = {"text": large}
    elif shape == "key":
        data = {large: None}
    elif shape == "multiple-values":
        data = {"nested": [{"a": large[:150_000]}, {"b": large[150_000:]}]}
    else:
        data = {large[:150_000]: large[150_000:]}
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    part = {**({"type": "input_json"} if explicit_type else {}), "data": data}
    body = {
        "model": "test-model",
        "input": [{"role": "user", "content": [part]}],
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    with (
        patch(
            "aiperf.endpoints.decisions.orjson.dumps",
            side_effect=AssertionError("Oversized data must not be encoded"),
        ),
        pytest.raises(ValueError, match="text content"),
    ):
        endpoint.get_endpoint_headers(info)


@pytest.mark.parametrize("kind", ["predicate", "choice", "score"])
@pytest.mark.parametrize("breakpoint", [None, {}, {"mode": "explicit"}])
@pytest.mark.parametrize("preformatted", [False, True])
def test_openai_question_cache_breakpoints_rejected_before_dispatch(
    kind: str, breakpoint: Any, preformatted: bool
) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    question: dict[str, Any] = {
        "type": kind,
        "instructions": [
            {
                "type": "input_text",
                "text": "Useful?",
                "prompt_cache_breakpoint": breakpoint,
            }
        ],
    }
    if kind == "choice":
        question["choices"] = [{"value": True}, {"value": False}]
    elif kind == "score":
        question["levels"] = [{"label": "low"}, {"label": "high"}]
    body = {"model": "test-model", "input": "evidence", "questions": [question]}
    original = deepcopy(body)
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if preformatted:
        info.payload_bytes = orjson.dumps(body)
    with pytest.raises(ValueError, match="breakpoints"):
        endpoint.get_endpoint_headers(info)
    assert body == original


@pytest.mark.parametrize("preformatted", [False, True])
@pytest.mark.parametrize("explicit_type", [False, True])
@pytest.mark.parametrize(
    "marker,valid",
    [
        param(None, True, id="null"),
        param({"mode": "explicit"}, True, id="explicit"),
        param({}, True, id="default-explicit-mode"),
        param({"mode": "implicit"}, False, id="request-options-mode"),
        param({"mode": None}, False, id="null-mode"),
        param({"mode": True}, False, id="boolean-mode"),
        param({"mode": "explicit", "ttl": "1h"}, False, id="request-options-ttl"),
        param(True, False, id="boolean"),
        param("explicit", False, id="string"),
        param([], False, id="array"),
    ],
)  # fmt: skip
def test_openai_shared_input_cache_breakpoint_validation(
    marker: Any, valid: bool, preformatted: bool, explicit_type: bool
) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        **({"type": "input_text"} if explicit_type else {}),
                        "text": "evidence",
                        "prompt_cache_breakpoint": marker,
                    }
                ],
            }
        ],
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    original = deepcopy(body)
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if preformatted:
        info.payload_bytes = orjson.dumps(body)
    wire = info.payload_bytes
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
        assert endpoint.format_payload(info) == body
    else:
        with pytest.raises(ValueError, match="cache breakpoint"):
            endpoint.get_endpoint_headers(info)
    assert body == original
    assert info.payload_bytes == wire


@pytest.mark.parametrize("marker", [None, {"mode": "explicit"}])
@pytest.mark.parametrize("explicit_type", [False, True])
@pytest.mark.parametrize("in_instructions", [False, True])
def test_openai_input_json_part_rejects_cache_breakpoint(
    marker: Any, explicit_type: bool, in_instructions: bool
) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        **({"type": "input_json"} if explicit_type else {}),
                        "data": {},
                        "prompt_cache_breakpoint": marker,
                    }
                ],
            }
        ],
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    if in_instructions:
        body["questions"][0]["instructions"] = body["input"][0]["content"]
        body["input"] = "evidence"
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    with pytest.raises(ValueError, match="[Cc]ache breakpoint"):
        endpoint.get_endpoint_headers(info)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "instructions",
    [
        "Explain prompt_cache_breakpoint usage.",
        [{"type": "input_text", "text": "Useful?"}],
        [
            {
                "type": "input_json",
                "data": {"prompt_cache_breakpoint": {"mode": "explicit"}},
            }
        ],
        [{"type": "input_json", "data": [{"prompt_cache_breakpoint": True}]}],
        [{"data": {"prompt_cache_breakpoint": {"mode": "explicit"}}}],
    ],
)
async def test_openai_shared_input_cache_breakpoint_preserves_wire(
    instructions: Any,
) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "evidence",
                        "prompt_cache_breakpoint": {"mode": "explicit"},
                    }
                ],
            }
        ],
        "questions": [{"type": "predicate", "instructions": instructions}],
    }
    wire = orjson.dumps(body)
    info = create_request_info(endpoint.model_endpoint)
    info.payload_bytes = wire
    client = Mock(spec=InferenceClient)
    client.endpoint = endpoint
    client._request_id_field = None
    client._is_multipart = False
    client.transport = Mock(send_request=AsyncMock())
    await InferenceClient._send_request_to_transport(client, info)
    client.transport.send_request.assert_awaited_once()
    assert client.transport.send_request.call_args.kwargs["payload"] is wire
    assert info.payload_bytes is wire
    assert orjson.loads(wire) == body


@pytest.mark.parametrize(
    "kind", [param("predicate", id="predicate"), param("choice", id="choice"), param("score", id="score")],
)  # fmt: skip
def test_question_instructions_required_only_for_openai(
    case: DecisionCase, kind: str
) -> None:
    endpoint, body, _ = case
    question: dict[str, Any] = {
        "type": "noul" if endpoint.systemone and kind == "predicate" else kind,
    }
    if kind == "choice":
        if endpoint.systemone:
            question["criteria"] = {"yes": "Yes", "no": "No"}
        else:
            question["choices"] = [{"value": True}, {"value": False}]
    elif kind == "score":
        question["criteria" if endpoint.systemone else "levels"] = (
            ["low", "high"]
            if endpoint.systemone
            else [{"label": "low"}, {"label": "high"}]
        )
    body["questions"] = {"q": question} if endpoint.systemone else [question]
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if endpoint.systemone:
        assert endpoint.get_endpoint_headers(info) == {}
    else:
        with pytest.raises(ValueError, match="text content"):
            endpoint.get_endpoint_headers(info)


@pytest.mark.parametrize("content", [
    param([], id="empty-parts"),
    param("", id="empty-string"),
])  # fmt: skip
def test_openai_user_message_allows_empty_text_content(content: Any) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": [{"role": "user", "content": content}],
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    original = deepcopy(body)
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    assert endpoint.get_endpoint_headers(info) == {}
    assert body == original


@pytest.mark.parametrize("content,valid", [
    param([{"type": "input_json", "data": {"department": "billing"}}], True, id="json-object"),
    param([{"type": "input_json", "data": [{"department": "billing"}]}], True, id="json-objects"),
    param([{"type": "input_json", "data": []}], True, id="empty-json-objects"),
    param([{"data": {"department": "billing"}}], True, id="default-json-object"),
    param([{"data": [{"department": "billing"}]}], True, id="default-json-objects"),
    param([{"data": []}], True, id="default-empty-json-objects"),
    param([{"data": True}], False, id="default-json-scalar"),
    param([{"text": "evidence", "data": True}], True, id="text-default-preserved"),
    param([{"text": None, "data": {}}], False, id="ambiguous-part-not-inferred"),
    param([{"type": None, "data": {}}], False, id="null-json-part-type"),
    param([{"type": "unknown", "data": {}}], False, id="unknown-json-part-type"),
    param([{"type": "input_json", "data": [True]}], False, id="json-scalar-array"),
    param([{"type": "input_json", "data": "billing"}], False, id="json-string"),
    param([{"type": "input_json", "data": None}], False, id="json-null"),
    param([{"type": "input_json"}], False, id="missing-json-data"),
])  # fmt: skip
def test_openai_user_message_json_content(content: Any, valid: bool) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": [{"role": "user", "content": content}],
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    original = deepcopy(body)
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
        assert endpoint.format_payload(info) == original
    else:
        with pytest.raises(ValueError, match="text content"):
            endpoint.get_endpoint_headers(info)
    assert body == original


def test_openai_empty_input_list() -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": [],
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    assert endpoint.get_endpoint_headers(info) == {}


@pytest.mark.parametrize("instructions,valid", [
    param(True, False, id="boolean"),
    param(False, False, id="false"),
    param(1, False, id="integer"),
    param(1.5, False, id="float"),
    param(None, True, id="null"),
    param("Useful?", True, id="string"),
    param({"urgent": True}, True, id="object"),
    param([False, {"urgent": True}], True, id="array"),
])  # fmt: skip
def test_systemone_instruction_types(instructions: Any, valid: bool) -> None:
    endpoint = SystemOneEndpoint(create_model_endpoint("systemone"))
    body = {
        "model": "test-model",
        "state": "evidence",
        "questions": {"q": {"type": "noul", "instructions": instructions}},
    }
    original = deepcopy(body)
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
    else:
        with pytest.raises(ValueError, match="Invalid decision instructions"):
            endpoint.get_endpoint_headers(info)
    assert body == original


@pytest.mark.parametrize("outcome", ["true", "false"])
@pytest.mark.parametrize("description,valid", [
    param(True, False, id="boolean"),
    param(False, False, id="false"),
    param(1, False, id="integer"),
    param(1.5, False, id="float"),
    param(None, True, id="null"),
    param("Useful evidence", True, id="string"),
    param({"urgent": True}, True, id="nested-object"),
    param([False, {"urgent": True}], True, id="nested-array"),
])  # fmt: skip
def test_systemone_noul_criteria_description_types(
    outcome: str, description: Any, valid: bool
) -> None:
    endpoint = SystemOneEndpoint(create_model_endpoint("systemone"))
    body = {
        "model": "test-model",
        "state": "evidence",
        "questions": {"q": {"type": "noul", "criteria": {outcome: description}}},
    }
    original = deepcopy(body)
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
    else:
        with pytest.raises(ValueError, match="Invalid decision noul criteria"):
            endpoint.get_endpoint_headers(info)
    assert body == original


@pytest.mark.parametrize("criteria,valid", [
    param(None, True, id="null"),
    param({}, True, id="empty"),
    param({"extra": True}, True, id="additional-property"),
    param(True, False, id="boolean"),
    param(1, False, id="number"),
    param("Useful", False, id="string"),
    param(["Useful"], False, id="array"),
])  # fmt: skip
def test_systemone_noul_criteria_container(criteria: Any, valid: bool) -> None:
    endpoint = SystemOneEndpoint(create_model_endpoint("systemone"))
    body = {
        "model": "test-model",
        "state": "evidence",
        "questions": {"q": {"type": "noul", "criteria": criteria}},
    }
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
    else:
        with pytest.raises(ValueError, match="Invalid decision noul criteria"):
            endpoint.get_endpoint_headers(info)


@pytest.mark.parametrize(
    "kind", [param("choice", id="choice"), param("score", id="score")],
)  # fmt: skip
@pytest.mark.parametrize(
    "invalid",
    [
        param("missing", id="missing"),
        param("null", id="null"),
        param("empty", id="empty"),
        param("malformed", id="malformed"),
    ],
)  # fmt: skip
def test_missing_or_malformed_options_rejected_before_dispatch(
    case: DecisionCase, kind: str, invalid: str
) -> None:
    endpoint, body, _ = case
    question: dict[str, Any] = {"type": kind, "instructions": "Check"}
    field = (
        "criteria"
        if endpoint.systemone
        else "choices"
        if kind == "choice"
        else "levels"
    )
    if invalid == "null":
        question[field] = None
    elif invalid == "empty":
        question[field] = {} if endpoint.systemone and kind == "choice" else []
    elif invalid == "malformed":
        question[field] = [True, False]
        if endpoint.systemone and kind == "score":
            question[field] = {"low": "Low", "high": "High"}
    body["questions"] = {"q": question} if endpoint.systemone else [question]
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    with pytest.raises(ValueError):
        endpoint.get_endpoint_headers(info)


@pytest.mark.parametrize(
    "kind", [param("choice", id="choice"), param("score", id="score")],
)  # fmt: skip
def test_single_option_only_supported_by_systemone(
    case: DecisionCase, kind: str
) -> None:
    endpoint, body, response = case
    question = {"type": kind, "instructions": "Check"}
    answer = {"type": kind, "confidence": 1.0}
    if kind == "choice":
        question["criteria" if endpoint.systemone else "choices"] = (
            {"only": "Only"} if endpoint.systemone else [{"value": "only"}]
        )
        answer["choice"] = "only"
        answer["probabilities"] = (
            {"only": 1.0}
            if endpoint.systemone
            else [{"value": "only", "probability": 1.0}]
        )
    else:
        question["criteria" if endpoint.systemone else "levels"] = (
            ["only"] if endpoint.systemone else [{"label": "only"}]
        )
        answer["score"] = 0.0
        answer["probabilities"] = (
            {"0": 1.0}
            if endpoint.systemone
            else [{"value": 0, "label": "only", "probability": 1.0}]
        )
        if endpoint.systemone:
            answer["legend"] = {"0": "only"}
    body["questions"] = {"q": question} if endpoint.systemone else [question]
    response["answers"] = {"q": answer} if endpoint.systemone else [answer]
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if endpoint.systemone:
        assert endpoint.get_endpoint_headers(info) == {}
        record = create_record(body, response)
        assert endpoint.extract_response_data(record)[0].data.body == response
        assert record.error is None
    else:
        with pytest.raises(ValueError):
            endpoint.get_endpoint_headers(info)


@pytest.mark.parametrize("kind", ["choice", "score"])
@pytest.mark.parametrize("mmap_payload", [False, True], ids=["raw", "mmap"])
@pytest.mark.parametrize("description_fields,valid", [
    param({}, True, id="omitted"),
    param({"description": "Useful evidence"}, True, id="string"),
    param({"description": ""}, True, id="empty-string"),
    param({"description": None}, False, id="null"),
    param({"description": True}, False, id="boolean"),
    param({"description": False}, False, id="false"),
    param({"description": 1}, False, id="integer"),
    param({"description": 1.5}, False, id="float"),
    param({"description": {}}, False, id="object"),
    param({"description": []}, False, id="array"),
])  # fmt: skip
def test_openai_option_description_types(
    kind: str, mmap_payload: bool, description_fields: dict[str, Any], valid: bool
) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    field = "choices" if kind == "choice" else "levels"
    identity_field = "value" if kind == "choice" else "label"
    body = {
        "model": "test-model",
        "input": "evidence",
        "questions": [
            {
                "type": kind,
                "instructions": "Check",
                field: [
                    {identity_field: "low"},
                    {identity_field: "high", **description_fields},
                ],
            }
        ],
    }
    original = deepcopy(body)
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if mmap_payload:
        info.payload_bytes = orjson.dumps(body)
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
        assert endpoint.format_payload(info) == original
    else:
        with pytest.raises(ValueError):
            endpoint.get_endpoint_headers(info)
        with pytest.raises(ValueError):
            endpoint.format_payload(info)
    assert body == original


@pytest.mark.parametrize("kind,count", [
    param("choice", 0, id="choice-empty"),
    param("choice", 1, id="choice-single"),
    param("choice", 2, id="choice-minimum"),
    param("choice", 255, id="choice-maximum"),
    param("choice", 256, id="choice-over-maximum"),
    param("score", 0, id="score-empty"),
    param("score", 1, id="score-single"),
    param("score", 2, id="score-minimum"),
    param("score", 10, id="score-maximum"),
    param("score", 11, id="score-over-maximum"),
])  # fmt: skip
def test_option_count_limits_are_dialect_specific(
    case: DecisionCase, kind: str, count: int
) -> None:
    endpoint, body, _ = case
    question: dict[str, Any] = {"type": kind, "instructions": "Check"}
    if endpoint.systemone:
        question["criteria"] = (
            {str(i): None for i in range(count)}
            if kind == "choice"
            else [str(i) for i in range(count)]
        )
    else:
        field = "choices" if kind == "choice" else "levels"
        identity_field = "value" if kind == "choice" else "label"
        question[field] = [{identity_field: str(i)} for i in range(count)]
    body["questions"] = {"q": question} if endpoint.systemone else [question]
    original = deepcopy(body)
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    valid = (
        (1 if endpoint.systemone else 2) <= count <= (255 if kind == "choice" else 10)
    )
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
        assert endpoint.format_payload(info) == original
    else:
        with pytest.raises(ValueError):
            endpoint.get_endpoint_headers(info)
        with pytest.raises(ValueError):
            endpoint.format_payload(info)
    assert body == original


@pytest.mark.parametrize("count", [0, 1, 400, 401])
@pytest.mark.parametrize("mmap_payload", [False, True], ids=["raw", "mmap"])
def test_question_count_limits_are_dialect_specific(
    case: DecisionCase, count: int, mmap_payload: bool
) -> None:
    endpoint, body, _ = case
    if endpoint.systemone:
        question = body["questions"]["q"]
        body["questions"] = {f"q{i}": deepcopy(question) for i in range(count)}
    else:
        question = body["questions"][0]
        body["questions"] = [deepcopy(question) for _ in range(count)]
    original = deepcopy(body)
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if mmap_payload:
        info.payload_bytes = orjson.dumps(body)
    valid = count >= 1 and (endpoint.systemone or count <= 400)
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
        assert endpoint.format_payload(info) == original
    else:
        with pytest.raises(ValueError):
            endpoint.get_endpoint_headers(info)
        with pytest.raises(ValueError):
            endpoint.format_payload(info)
    assert body == original


@pytest.mark.parametrize(
    "level,valid",
    [
        param(True, False, id="boolean"),
        param(None, False, id="null"),
        param(1, False, id="integer"),
        param(1.5, False, id="float"),
        param("high", True, id="string"),
        param({"blocked": True}, True, id="object-nested-boolean"),
        param([False, {"blocked": True}], True, id="array-nested-boolean"),
    ],
)  # fmt: skip
def test_systemone_score_rubric_level_types(level: Any, valid: bool) -> None:
    endpoint = SystemOneEndpoint(create_model_endpoint("systemone"))
    body = {
        "model": "test-model",
        "state": "evidence",
        "questions": {"q": {"type": "score", "criteria": ["low", level]}},
    }
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
    else:
        with pytest.raises(ValueError, match="Invalid score levels"):
            endpoint.get_endpoint_headers(info)


@pytest.mark.parametrize("description,valid", [
    param(True, False, id="boolean"),
    param(False, False, id="false"),
    param(1, False, id="integer"),
    param(1.5, False, id="float"),
    param(None, True, id="null"),
    param("Billing requests", True, id="string"),
    param({"urgent": True}, True, id="object"),
    param([False, {"urgent": True}], True, id="array"),
])  # fmt: skip
def test_systemone_choice_description_types(description: Any, valid: bool) -> None:
    endpoint = SystemOneEndpoint(create_model_endpoint("systemone"))
    body = {
        "model": "test-model",
        "state": "evidence",
        "questions": {"q": {"type": "choice", "criteria": {"billing": description}}},
    }
    original = deepcopy(body)
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    if valid:
        assert endpoint.get_endpoint_headers(info) == {}
    else:
        with pytest.raises(ValueError, match="Invalid decision choice descriptions"):
            endpoint.get_endpoint_headers(info)
    assert body == original


@pytest.mark.parametrize("usage", [None, [], "unknown", 0])
def test_explicit_non_object_usage_is_unknown(case: DecisionCase, usage: Any) -> None:
    endpoint, body, response = case
    response["usage"] = usage
    record = create_record(body, response)
    parsed = endpoint.extract_response_data(record)
    assert record.error is None
    assert parsed[0].usage is None
    assert parsed[0].data.body == response


@pytest.mark.parametrize(
    "usage,expected",
    [
        param({}, None, id="empty"),
        param({"input_tokens": 10}, {"input_tokens": 10}, id="input-only"),
        param({"output_tokens": 0}, {"output_tokens": 0}, id="measured-output-zero"),
        param({"input_tokens": 10, "total_tokens": 5}, {"input_tokens": 10}, id="total-below-known-input"),
        param({"output_tokens": 10, "total_tokens": 5}, {"output_tokens": 10}, id="total-below-known-output"),
        param({"input_tokens": True, "output_tokens": 10, "total_tokens": 5}, {"output_tokens": 10}, id="total-with-invalid-component"),
        param({"input_tokens": 10, "total_tokens": 15}, {"input_tokens": 10, "total_tokens": 15}, id="consistent-partial-total"),
        param({"input_tokens": 10, "input_tokens_details": None}, {"input_tokens": 10}, id="null-details"),
        param({"input_tokens": 10, "input_tokens_details": {"cached_tokens": None}}, {"input_tokens": 10}, id="null-detail-counter"),
        param({"input_tokens": 10, "input_tokens_details": {"cached_tokens": 1.5}}, {"input_tokens": 10}, id="float-detail-counter"),
        param({"input_tokens": 10, "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": None}}, {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 2}}, id="partial-details"),
        param({"input_tokens": 10, "input_tokens_details": {"cached_tokens": 11, "cache_write_tokens": 2}}, {"input_tokens": 10, "input_tokens_details": {"cache_write_tokens": 2}}, id="discard-invalid-cache-read-retain-valid-write"),
        param({"input_tokens": 10, "total_tokens": 10, "output_tokens_details": {"reasoning_tokens": 1}}, {"input_tokens": 10, "total_tokens": 10}, id="reasoning-exceeds-derived-output-bound"),
        param({"input_tokens": 10, "total_tokens": 11, "output_tokens_details": {"reasoning_tokens": 1}}, {"input_tokens": 10, "total_tokens": 11, "output_tokens_details": {"reasoning_tokens": 1}}, id="reasoning-within-derived-output-bound"),
        param({"input_tokens": 10, "total_tokens": 10, "output_tokens_details": {"reasoning_tokens": 0}}, {"input_tokens": 10, "total_tokens": 10, "output_tokens_details": {"reasoning_tokens": 0}}, id="measured-zero-reasoning-at-derived-bound"),
        param({"input_tokens": 10, "total_tokens": 5, "output_tokens_details": {"reasoning_tokens": 1}}, {"input_tokens": 10, "output_tokens_details": {"reasoning_tokens": 1}}, id="invalid-total-does-not-bound-reasoning"),
        param({"output_tokens": 1, "total_tokens": 1, "input_tokens_details": {"cached_tokens": 1, "cache_write_tokens": 2}}, {"output_tokens": 1, "total_tokens": 1}, id="cache-details-exceed-derived-input-bound"),
        param({"output_tokens": 1, "total_tokens": 3, "input_tokens_details": {"cached_tokens": 1, "cache_write_tokens": 1}}, {"output_tokens": 1, "total_tokens": 3, "input_tokens_details": {"cached_tokens": 1, "cache_write_tokens": 1}}, id="cache-details-within-derived-input-bound"),
        param({"total_tokens": 10, "input_tokens_details": {"cached_tokens": 6}, "output_tokens_details": {"reasoning_tokens": 6}}, {"total_tokens": 10, "input_tokens_details": {"cached_tokens": 6}}, id="contradictory-detail-only-lower-bounds"),
        param({"total_tokens": 10, "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 4}, "output_tokens_details": {"reasoning_tokens": 3}}, {"total_tokens": 10, "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 4}, "output_tokens_details": {"reasoning_tokens": 3}}, id="consistent-detail-only-lower-bounds"),
        param({"total_tokens": 10, "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 4}, "output_tokens_details": {"reasoning_tokens": 4}}, {"total_tokens": 10, "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 4}}, id="combined-input-detail-is-lower-bound"),
        param({"input_tokens": 2048, "input_tokens_details": {"cached_tokens": 1536, "cache_write_tokens": 1024}}, {"input_tokens": 2048}, id="combined-cache-counts-exceed-input"),
        param({"input_tokens": 2048, "input_tokens_details": {"cached_tokens": 1024, "cache_write_tokens": 1024}}, {"input_tokens": 2048, "input_tokens_details": {"cached_tokens": 1024, "cache_write_tokens": 1024}}, id="combined-cache-counts-equal-input"),
        param({"output_tokens": 512, "total_tokens": 2560, "input_tokens_details": {"cached_tokens": 1536, "cache_write_tokens": 1024}}, {"output_tokens": 512, "total_tokens": 2560}, id="combined-cache-counts-exceed-derived-input"),
        param({"total_tokens": 2048, "input_tokens_details": {"cached_tokens": 1536, "cache_write_tokens": 1024}}, {"total_tokens": 2048}, id="combined-cache-counts-exceed-total-only"),
        param({"total_tokens": 0, "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}, {"total_tokens": 0, "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}, id="zero-total-and-zero-details"),
        param({"total_tokens": 0, "input_tokens_details": {"cached_tokens": 1}, "output_tokens_details": {"reasoning_tokens": 0}}, {"total_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}}, id="input-detail-exceeds-total"),
        param({"total_tokens": 0, "output_tokens_details": {"reasoning_tokens": 1}}, {"total_tokens": 0}, id="output-detail-exceeds-total"),
        param({"input_tokens_details": {"cached_tokens": 6}, "output_tokens_details": {"reasoning_tokens": 6}}, {"input_tokens_details": {"cached_tokens": 6}, "output_tokens_details": {"reasoning_tokens": 6}}, id="unknown-total-retains-independent-details"),
    ],
)  # fmt: skip
def test_partial_usage_preserves_known_counts(
    case: DecisionCase, usage: dict[str, Any], expected: dict[str, Any] | None
) -> None:
    endpoint, body, response = case
    response["usage"] = usage
    original = deepcopy(response)
    record = create_record(body, response)
    parsed = endpoint.extract_response_data(record)
    assert record.error is None
    assert parsed[0].usage == expected
    if parsed[0].usage is not None and "output_tokens" not in expected:
        assert parsed[0].usage.completion_tokens is None
    if parsed[0].usage is not None and "input_tokens" not in expected:
        assert parsed[0].usage.prompt_tokens is None
    assert parsed[0].data.body == original
    assert response == original


@pytest.mark.parametrize(
    "probabilities,selected,valid",
    [
        param({"yes": 0.9, "no": 0.1}, "no", False, id="nonmodal-choice"),
        param({"yes": 0.9, "no": 0.1}, "yes", True, id="modal-choice"),
        param({"yes": 0.5, "no": 0.5}, "no", True, id="exact-tie"),
        param({"yes": 0.5000002, "no": 0.4999998}, "no", True, id="within-tolerance"),
        param({"yes": 0.500001, "no": 0.499999}, "no", False, id="outside-tolerance"),
    ],
)  # fmt: skip
def test_systemone_choice_must_be_highest_probability(
    probabilities: dict[str, float], selected: str, valid: bool
) -> None:
    endpoint = SystemOneEndpoint(create_model_endpoint("systemone"))
    response = {
        "model": "test-model",
        "answers": {
            "q": {
                "type": "choice",
                "choice": selected,
                "confidence": 0.5,
                "probabilities": probabilities,
            }
        },
    }
    wire = create_mock_response(json_data=response)
    if valid:
        assert endpoint.parse_response(wire).data.body == response
    else:
        with pytest.raises(ValueError, match="highest-probability"):
            endpoint.parse_response(wire)


@pytest.mark.parametrize(
    "probabilities,score,valid",
    [
        param([1.0, 0.0], -0.0000005, False, id="below-lower-bound"),
        param([0.0, 1.0], 1.0000005, False, id="above-upper-bound"),
        param([1.0, 0.0], 0.0, True, id="exact-lower-bound"),
        param([0.0, 1.0], 1.0, True, id="exact-upper-bound"),
        param([1.0, 0.0], 0.0000005, True, id="in-range-formula-tolerance"),
    ],
)  # fmt: skip
def test_score_range_is_independent_of_formula_tolerance(
    case: DecisionCase, probabilities: list[float], score: float, valid: bool
) -> None:
    endpoint, _, response = case
    answer = {
        "type": "score",
        "score": score,
        "confidence": 0.5,
        "probabilities": [
            {"value": i, "label": str(i), "probability": probability}
            for i, probability in enumerate(probabilities)
        ],
    }
    if endpoint.systemone:
        answer["probabilities"] = {
            str(i): probability for i, probability in enumerate(probabilities)
        }
        answer["legend"] = {"0": "0", "1": "1"}
    response["answers"] = {"q": answer} if endpoint.systemone else [answer]
    wire = create_mock_response(json_data=response)
    if valid:
        assert endpoint.parse_response(wire).data.body == response
    else:
        with pytest.raises(ValueError, match="expected ordinal"):
            endpoint.parse_response(wire)


def test_nested_response_json_is_accepted_without_changing_wire(
    case: DecisionCase,
) -> None:
    endpoint, body, response = case
    wire = orjson.dumps(response)
    wire = wire[:-1] + b',"extra":' + b"[" * 600 + b"0" + b"]" * 600 + b"}"
    record = create_record(body, response)
    raw_response = TextResponse(
        perf_ns=123, text=wire.decode(), content_type="application/json"
    )
    record.responses = [raw_response]
    parsed = endpoint.extract_response_data(record)
    assert record.error is None
    assert len(parsed) == 1
    assert parsed[0].data.body["model"] == response["model"]
    assert parsed[0].data.body["answers"] == response["answers"]
    nested = parsed[0].data.body["extra"]
    for _ in range(600):
        assert isinstance(nested, list) and len(nested) == 1
        nested = nested[0]
    assert nested == 0
    assert record.responses == [raw_response]
    assert raw_response.get_raw() == wire.decode()
    assert record._parsed_responses_cache is parsed


def test_openai_choice_probabilities_can_be_reordered() -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": "evidence",
        "questions": [
            {
                "type": "choice",
                "instructions": "Choose",
                "choices": [{"value": True}, {"value": "true"}],
            }
        ],
    }
    response = {
        "model": "test-model",
        "answers": [
            {
                "type": "choice",
                "choice": True,
                "confidence": 0.5,
                "probabilities": [
                    {"value": "true", "probability": 0.2},
                    {"value": True, "probability": 0.8},
                ],
            }
        ],
    }
    record = create_record(body, response)
    assert endpoint.extract_response_data(record)[0].data.body == response
    assert record.error is None


def test_explicit_zero_usage_remains_measured(case: DecisionCase) -> None:
    endpoint, _, response = case
    response["usage"] = {"input_tokens": 0, "output_tokens": 0}
    parsed = endpoint.parse_response(create_mock_response(json_data=response))
    assert parsed.usage.prompt_tokens == 0
    assert parsed.usage.completion_tokens == 0


@pytest.mark.parametrize("missing_context", [False, True])
def test_missing_request_context_or_payload_is_record_error(
    case: DecisionCase, missing_context: bool
) -> None:
    endpoint, _, response = case
    record = Mock(error=None, status=200, _parsed_responses_cache=None)
    record.request_info.payload_bytes = None
    if missing_context:
        record.request_info = None
    record.responses = [create_mock_response(json_data=response)]
    assert endpoint.extract_response_data(record) == []
    assert "retained request payload" in record.error.message
    assert record._parsed_responses_cache == []


@pytest.mark.parametrize(
    "aliases",
    [
        {"prompt_tokens": 100, "completion_tokens": 200},
        {"prompt_tokens": True, "completion_tokens": "wrong"},
        {"usageMetadata": {"prompt_tokens": 100, "completion_tokens": 200}},
        {"cache_read_input_tokens": 100},
        {
            "prompt_tokens_details": {"cached_tokens": 100},
            "completion_tokens_details": {"reasoning_tokens": 200},
        },
    ],
)
def test_only_validated_decision_usage_fields_feed_metrics(
    case: DecisionCase, aliases: dict[str, Any]
) -> None:
    endpoint, _, response = case
    response["usage"] = {
        "input_tokens": 10,
        "output_tokens": 1,
        "input_tokens_details": {"cached_tokens": 2},
        "output_tokens_details": {"reasoning_tokens": 1},
        **aliases,
    }
    original = deepcopy(response)
    parsed = endpoint.parse_response(create_mock_response(json_data=response))
    assert parsed.usage.prompt_tokens == 10
    assert parsed.usage.completion_tokens == 1
    assert parsed.usage.prompt_cache_read_tokens == 2
    assert parsed.usage.reasoning_tokens == 1
    assert parsed.data.body == original
    assert response == original


@pytest.fixture
def systemone_mixed_case() -> DecisionCase:
    endpoint = SystemOneEndpoint(create_model_endpoint("systemone"))
    body = {
        "model": "test-model",
        "state": "evidence",
        "questions": {
            "z": {"type": "noul", "instructions": "Useful?"},
            "a": {"type": "choice", "criteria": {"yes": "Yes", "no": "No"}},
            "score": {"type": "score", "criteria": ["low", "medium", "high"]},
        },
    }
    response = {
        "model": "test-model",
        "answers": {
            "z": {"type": "noul", "noul": 0.8},
            "a": {
                "type": "choice",
                "choice": "yes",
                "confidence": 0.6,
                "probabilities": {"yes": 0.8, "no": 0.2},
            },
            "score": {
                "type": "score",
                "score": 1.3,
                "confidence": 0.5,
                "probabilities": {"0": 0.2, "1": 0.3, "2": 0.5},
                "legend": {"0": "low", "1": "medium", "2": "high"},
            },
        },
    }
    return endpoint, body, response


@pytest.mark.parametrize(
    "reorder", ["answers", "choice", "probabilities", "legend", "all"]
)
def test_systemone_maps_are_correlated_by_key_not_order(
    systemone_mixed_case: DecisionCase, reorder: str
) -> None:
    endpoint, body, response = systemone_mixed_case
    answers = response["answers"]
    if reorder in ("answers", "all"):
        response["answers"] = dict(reversed(answers.items()))
    if reorder in ("choice", "all"):
        answers["a"]["probabilities"] = {"no": 0.2, "yes": 0.8}
    if reorder in ("probabilities", "all"):
        answers["score"]["probabilities"] = {"2": 0.5, "0": 0.2, "1": 0.3}
    if reorder in ("legend", "all"):
        answers["score"]["legend"] = {"1": "medium", "2": "high", "0": "low"}
    record = create_record(body, response)
    parsed = endpoint.extract_response_data(record)
    assert record.error is None
    assert parsed[0].data.body == response


@pytest.mark.parametrize("mismatch", [False, True])
def test_systemone_structured_score_legend_matches_criteria(
    systemone_mixed_case: DecisionCase, mismatch: bool
) -> None:
    endpoint, body, response = systemone_mixed_case
    levels = [
        "low",
        {"description": "medium", "examples": ["degraded"]},
        ["high", {"blocked": True}],
    ]
    body["questions"]["score"]["criteria"] = levels
    response["answers"]["score"]["legend"] = {
        str(i): level for i, level in enumerate(levels)
    }
    if mismatch:
        response["answers"]["score"]["legend"]["1"] = {"description": "wrong"}
    record = create_record(body, response)
    parsed = endpoint.extract_response_data(record)
    if mismatch:
        assert parsed == []
        assert "Score labels differ" in record.error.message
    else:
        assert record.error is None
        assert parsed[0].data.body == response


@pytest.mark.parametrize(
    ("expected", "actual", "matches"),
    [
        param({"blocked": True}, {"blocked": 1}, False, id="boolean-number"),
        param({"blocked": 1}, {"blocked": True}, False, id="number-boolean"),
        param([{"blocked": False}], [{"blocked": 0}], False, id="nested-array"),
        param({"a": True, "b": [1, None]}, {"b": [1.0, None], "a": True}, True, id="object-order"),
        param(["low", "high"], ["high", "low"], False, id="array-order"),
        param({"blocked": False}, {"blocked": True}, False, id="boolean-value"),
        param({"value": None}, {"value": 0}, False, id="null-number"),
    ],
)  # fmt: skip
def test_systemone_structured_score_labels_preserve_json_types(
    systemone_mixed_case: DecisionCase, expected: Any, actual: Any, matches: bool
) -> None:
    endpoint, body, response = systemone_mixed_case
    body["questions"]["score"]["criteria"] = ["low", expected, "high"]
    response["answers"]["score"]["legend"] = {"0": "low", "1": actual, "2": "high"}
    record = create_record(body, response)
    parsed = endpoint.extract_response_data(record)
    if matches:
        assert record.error is None
        assert parsed[0].data.body == response
    else:
        assert parsed == []
        assert "Score labels differ" in record.error.message
        assert record._parsed_responses_cache == []


@pytest.mark.parametrize(
    "expected,actual,matches",
    [
        param(b'{"a":true,"b":[1,null]}', b'{"b":[1.0,null],"a":true}', True, id="object-order"),
        param(b'["low","high"]', b'["high","low"]', False, id="array-order"),
        param(b'{"blocked":true}', b'{"blocked":1}', False, id="boolean-number"),
        param(b'{"blocked":1}', b'{"blocked":true}', False, id="number-boolean"),
        param(b'{"threshold":1}', b'{"threshold":1.0000000000000001}', True, id="decoded-binary64-number"),
        param(b'{"threshold":"1"}', b'{"threshold":"1.0000000000000001"}', False, id="exact-decimal-string"),
    ],
)  # fmt: skip
def test_systemone_deep_score_rubric_uses_iterative_json_comparison(
    expected: bytes, actual: bytes, matches: bool
) -> None:
    endpoint = SystemOneEndpoint(create_model_endpoint("systemone"))
    depth = 600
    request_bytes = (
        b'{"model":"test-model","state":"evidence","questions":'
        b'{"q":{"type":"score","criteria":['
        + b"[" * depth
        + expected
        + b"]" * depth
        + b"]}}}"
    )
    response_bytes = (
        b'{"model":"test-model","answers":{"q":{"type":"score",'
        b'"score":0,"confidence":1,"probabilities":{"0":1},"legend":{"0":'
        + b"[" * depth
        + actual
        + b"]" * depth
        + b"}}}}"
    )
    wire = TextResponse(
        perf_ns=123, text=response_bytes.decode(), content_type="application/json"
    )
    record = Mock(error=None, status=200, _parsed_responses_cache=None)
    record.request_info.payload_bytes = request_bytes
    record.responses = [wire]
    original_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(200)
        parsed = endpoint.extract_response_data(record)
    finally:
        sys.setrecursionlimit(original_limit)

    if matches:
        assert record.error is None
        assert len(parsed) == 1
        level = parsed[0].data.body["answers"]["q"]["legend"]["0"]
        for _ in range(depth):
            assert isinstance(level, list) and len(level) == 1
            level = level[0]
        assert level == orjson.loads(actual)
    else:
        assert parsed == []
        assert "Score labels differ from request" in record.error.message
    assert record._parsed_responses_cache is parsed
    assert record.request_info.payload_bytes == request_bytes
    assert record.responses == [wire]
    assert wire.get_raw() == response_bytes.decode()


@pytest.mark.parametrize(
    "invalid", ["missing", "extra", "ordinal", "legend", "candidate", "criteria"]
)
def test_systemone_map_changes_still_rejected(
    systemone_mixed_case: DecisionCase, invalid: str
) -> None:
    endpoint, body, response = systemone_mixed_case
    if invalid == "missing":
        del response["answers"]["a"]
    elif invalid == "extra":
        response["answers"]["extra"] = {"type": "noul", "noul": 0.5}
    elif invalid == "legend":
        response["answers"]["score"]["legend"]["3"] = response["answers"]["score"][
            "legend"
        ].pop("2")
    elif invalid == "candidate":
        response["answers"]["a"]["choice"] = "other"
        response["answers"]["a"]["probabilities"] = {"other": 0.8, "no": 0.2}
    elif invalid == "criteria":
        body["questions"]["a"]["criteria"] = []
    else:
        response["answers"]["score"]["probabilities"] = {"0": 0.2, "1": 0.3, "3": 0.5}
    record = create_record(body, response)
    assert endpoint.extract_response_data(record) == []
    assert record.error is not None
    if invalid == "ordinal":
        assert "Invalid zero-based score ordinals" in record.error.message


def test_openai_answer_arrays_remain_positional():
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": "evidence",
        "questions": [
            {"type": "predicate", "name": name, "instructions": "Useful?"}
            for name in ("z", "a")
        ],
    }
    response = {
        "model": "test-model",
        "answers": [
            {"type": "predicate", "name": name, "probability": 0.8}
            for name in ("a", "z")
        ],
    }
    record = create_record(body, response)
    assert endpoint.extract_response_data(record) == []
    assert "names/order" in record.error.message


@pytest.mark.parametrize("name", [None, True, 1, [], {}])
def test_openai_question_name_must_be_a_string_when_supplied(name: Any) -> None:
    endpoint = OpenAIDecisionsEndpoint(create_model_endpoint("decisions"))
    body = {
        "model": "test-model",
        "input": "evidence",
        "questions": [{"type": "predicate", "instructions": "Useful?", "name": name}],
    }
    info = create_request_info(endpoint.model_endpoint, turns=[Turn(raw_payload=body)])
    with pytest.raises(ValueError, match="Invalid decision question name"):
        endpoint.format_payload(info)
