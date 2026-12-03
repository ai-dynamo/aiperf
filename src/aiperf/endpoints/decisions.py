# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Non-generating, exact-payload text decision adapters (enhancement #1536)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, ClassVar

import orjson

from aiperf.common.finite import is_finite_value
from aiperf.common.models import (
    AwsEventStreamMessage,
    BaseResponseData,
    ErrorDetails,
    InferenceServerResponse,
    ParsedResponse,
    RequestInfo,
    RequestRecord,
    SSEMessage,
    TextResponse,
)
from aiperf.endpoints.base_endpoint import BaseEndpoint


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _probability(value: Any) -> None:
    _require(
        type(value) in (float, int) and is_finite_value(value) and 0 <= value <= 1,
        "Invalid decision probability",
    )


def _identity(value: Any) -> tuple[type, Any]:
    _require(type(value) in (str, bool), "Choice values must be strings or booleans")
    return type(value), value


def _is_input_json_data(data: Any) -> bool:
    if not (
        isinstance(data, dict)
        or (isinstance(data, list) and all(isinstance(item, dict) for item in data))
    ):
        return False
    pending = [(data, 1)]
    count = 0
    minimum_bytes = 0
    while pending:
        value, depth = pending.pop()
        count += 1
        if isinstance(value, (dict, list)):
            if depth > 32 or count + len(pending) + len(value) > 10_000:
                return False
            if isinstance(value, dict):
                minimum_bytes += sum(len(key) for key in value if isinstance(key, str))
            children = value.values() if isinstance(value, dict) else value
            pending.extend((child, depth + 1) for child in children)
        elif type(value) is str:
            minimum_bytes += len(value)
        elif type(value) not in (str, int, float, bool, type(None)) or (
            type(value) is float and not is_finite_value(value)
        ):
            return False
        # Code points are a lower bound; UTF-8, escaping, and syntax add bytes.
        if minimum_bytes > 256 * 1024:
            return False
    try:
        return len(orjson.dumps(data)) <= 256 * 1024
    except orjson.JSONEncodeError:
        return False


def _input_part_type(part: dict[str, Any]) -> Any:
    default = "input_json" if "data" in part and "text" not in part else "input_text"
    return part.get("type", default)


def _is_text_part(part: Any) -> bool:
    if not isinstance(part, dict):
        return False
    if _input_part_type(part) == "input_text":
        return isinstance(part.get("text"), str)
    return _input_part_type(part) == "input_json" and _is_input_json_data(
        part.get("data")
    )


def _require_text_content(
    content: Any, *, allow_empty: bool = False, allow_cache_breakpoints: bool = False
) -> None:
    _require(
        isinstance(content, str)
        or (
            isinstance(content, list)
            and (allow_empty or bool(content))
            and all(_is_text_part(part) for part in content)
        ),
        "Only text content is supported",
    )
    if isinstance(content, list):
        for part in content:
            if "prompt_cache_breakpoint" not in part:
                continue
            _require(
                allow_cache_breakpoints,
                "Cache breakpoints are not allowed in question instructions",
            )
            marker = part["prompt_cache_breakpoint"]
            _require(
                _input_part_type(part) == "input_text"
                and (
                    marker is None
                    or (
                        isinstance(marker, dict)
                        and marker.keys() <= {"mode"}
                        and marker.get("mode", "explicit") == "explicit"
                    )
                ),
                "Invalid shared-input cache breakpoint",
            )


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values iteratively without boolean/number coercion."""
    pending = [(left, right)]
    while pending:
        left, right = pending.pop()
        if isinstance(left, bool) or isinstance(right, bool):
            if type(left) is not type(right) or left != right:
                return False
        elif isinstance(left, dict):
            if not isinstance(right, dict) or left.keys() != right.keys():
                return False
            pending.extend((value, right[key]) for key, value in left.items())
        elif isinstance(left, list):
            if not isinstance(right, list) or len(left) != len(right):
                return False
            pending.extend(zip(left, right, strict=True))
        elif left != right:
            return False
    return True


@dataclass(slots=True)
class DecisionResponseData(BaseResponseData):
    """Structured decisions; never expose their JSON as generated text."""

    body: dict[str, Any]
    """Complete server response, including actual usage and distributions."""


class _DecisionEndpoint(BaseEndpoint):
    """Shared transport handling, without translating either public contract."""

    systemone: ClassVar[bool] = False

    def format_payload(self, request_info: RequestInfo) -> dict[str, Any]:
        """Replay a complete dataset payload without merging generation defaults."""
        if request_info.payload_bytes is not None:
            body = orjson.loads(request_info.payload_bytes)
        else:
            _require(
                len(request_info.turns) == 1
                and request_info.turns[0].raw_payload is not None,
                "Decisions requires exactly one raw payload",
            )
            body = deepcopy(request_info.turns[0].raw_payload)
        self._validate_request(body)
        return body

    def get_endpoint_headers(self, request_info: RequestInfo) -> dict[str, str]:
        """Validate mmap/raw requests too: these bypass format_payload on send."""
        if (
            request_info.payload_bytes is None
            and request_info.turns
            and request_info.turns[-1].raw_payload is not None
        ):
            self._validate_request(request_info.turns[-1].raw_payload)
        else:
            self.format_payload(request_info)
        return super().get_endpoint_headers(request_info)

    def _validate_request(self, body: Any) -> None:
        _require(isinstance(body, dict), "Decision payload must be an object")
        _require(
            "nvext" not in body, "nvext and native Decisions formats are not supported"
        )
        _require(
            isinstance(body.get("model"), str) and bool(body["model"]),
            "Explicit model is required",
        )
        _require(not body.get("stream", False), "Decisions must be non-streaming")
        _require(
            not body.get("images") and not body.get("assets"),
            "This adapter qualifies text inputs only",
        )
        evidence = body.get("state" if self.systemone else "input")
        _require(isinstance(evidence, (str, dict, list)), "Missing decision evidence")
        if not self.systemone and not isinstance(evidence, str):
            _require(
                isinstance(evidence, list),
                "OpenAI input must be text or user messages",
            )
            for message in evidence:
                _require(
                    isinstance(message, dict)
                    and message.get("type", "message") == "message"
                    and message.get("role") == "user",
                    "Only user text messages are supported",
                )
                _require_text_content(
                    message.get("content"),
                    allow_empty=True,
                    allow_cache_breakpoints=True,
                )
        questions = body.get("questions")
        _require(
            isinstance(questions, dict if self.systemone else list) and bool(questions),
            "Missing ordered decision questions",
        )
        _require(
            self.systemone or len(questions) <= 400,
            "At most 400 OpenAI decision questions are supported",
        )
        for question in questions.values() if self.systemone else questions:
            _require(
                isinstance(question, dict)
                and question.get("type")
                in ("noul" if self.systemone else "predicate", "choice", "score"),
                "Unsupported decision question",
            )
            instructions = question.get("instructions")
            if self.systemone:
                _require(
                    instructions is None or isinstance(instructions, (str, dict, list)),
                    "Invalid decision instructions",
                )
            else:
                _require(
                    "name" not in question or isinstance(question["name"], str),
                    "Invalid decision question name",
                )
                _require_text_content(instructions)
            if self.systemone and question["type"] == "noul":
                criteria = question.get("criteria")
                _require(
                    criteria is None
                    or (
                        isinstance(criteria, dict)
                        and all(
                            criteria.get(key) is None
                            or isinstance(criteria[key], (str, dict, list))
                            for key in ("true", "false")
                        )
                    ),
                    "Invalid decision noul criteria",
                )
            elif question["type"] == "choice":
                choices = question.get("criteria" if self.systemone else "choices")
                _require(
                    isinstance(choices, dict if self.systemone else list)
                    and len(choices) >= (1 if self.systemone else 2),
                    "Missing decision choices",
                )
                _require(len(choices) <= 255, "At most 255 choices are supported")
                if self.systemone:
                    _require(
                        all(
                            value is None or isinstance(value, (str, dict, list))
                            for value in choices.values()
                        ),
                        "Invalid decision choice descriptions",
                    )
                else:
                    _require(
                        all(
                            isinstance(choice, dict)
                            and (
                                "description" not in choice
                                or isinstance(choice["description"], str)
                            )
                            for choice in choices
                        ),
                        "Invalid decision choices",
                    )
                    values = [_identity(choice.get("value")) for choice in choices]
                    _require(
                        len(set(values)) == len(values), "Duplicate decision choices"
                    )
            elif question["type"] == "score":
                levels = question.get("criteria" if self.systemone else "levels")
                _require(
                    isinstance(levels, list)
                    and len(levels) >= (1 if self.systemone else 2),
                    "Missing score levels",
                )
                _require(len(levels) <= 10, "At most 10 score levels are supported")
                if self.systemone:
                    _require(
                        all(isinstance(level, (str, dict, list)) for level in levels),
                        "Invalid score levels",
                    )
                else:
                    _require(
                        all(
                            isinstance(level, dict)
                            and isinstance(level.get("label"), str)
                            and (
                                "description" not in level
                                or isinstance(level["description"], str)
                            )
                            for level in levels
                        ),
                        "Invalid score levels",
                    )

    def parse_response(self, response: InferenceServerResponse) -> ParsedResponse:
        """Validate the response envelope, typed outcomes, distributions and usage."""
        _require(
            not isinstance(response, (SSEMessage, AwsEventStreamMessage)),
            "Decisions must be non-streaming",
        )
        if isinstance(response, TextResponse):
            try:
                body = orjson.loads(response.text)
            except orjson.JSONDecodeError:
                body = None
        else:
            body = response.get_json()
        _require(
            isinstance(body, dict) and body.get("error") is None,
            "Expected successful decision JSON",
        )
        _require(
            isinstance(body.get("model"), str) and bool(body["model"]),
            "Missing decision model",
        )
        answers = body.get("answers")
        _require(
            isinstance(answers, dict if self.systemone else list) and bool(answers),
            "Missing decision answers",
        )
        refusals = 0
        for answer in answers.values() if self.systemone else answers:
            refusals += self._validate_answer(answer)
        reported_usage = body.get("usage")
        usage: dict[str, Any] = {}
        if isinstance(reported_usage, dict):
            usage = {
                key: count
                for key in ("input_tokens", "output_tokens", "total_tokens")
                if type(count := reported_usage.get(key)) is int and count >= 0
            }
            known_total = sum(
                usage.get(key, 0) for key in ("input_tokens", "output_tokens")
            )
            if "total_tokens" in usage and (
                usage["total_tokens"] < known_total
                or (
                    {"input_tokens", "output_tokens"} <= usage.keys()
                    and usage["total_tokens"] != known_total
                )
            ):
                del usage["total_tokens"]
            for detail_key, limit_key, fields in (
                (
                    "input_tokens_details",
                    "input_tokens",
                    ("cached_tokens", "cache_write_tokens"),
                ),
                ("output_tokens_details", "output_tokens", ("reasoning_tokens",)),
            ):
                details = reported_usage.get(detail_key)
                if isinstance(details, dict):
                    limit = usage.get(limit_key)
                    other_key = (
                        "output_tokens"
                        if limit_key == "input_tokens"
                        else "input_tokens"
                    )
                    if limit is None and "total_tokens" in usage:
                        other_minimum = usage.get(
                            other_key,
                            sum(
                                usage.get(f"{other_key}_details", {}).values(),
                            ),
                        )
                        limit = usage["total_tokens"] - other_minimum
                    measured = {
                        key: count
                        for key in fields
                        if type(count := details.get(key)) is int
                        and count >= 0
                        and (limit is None or count <= limit)
                    }
                    if measured and (limit is None or sum(measured.values()) <= limit):
                        usage[detail_key] = measured
        return ParsedResponse(
            perf_ns=response.perf_ns,
            data=DecisionResponseData(body=body),
            usage=usage or None,
            metadata={
                "decision_question_count": len(answers),
                "decision_refusal_count": refusals,
            },
        )

    def _validate_answer(self, answer: Any) -> int:
        _require(isinstance(answer, dict), "Invalid decision answer")
        kind = answer.get("type")
        if not self.systemone:
            _require(
                answer.get("name") is None or isinstance(answer["name"], str),
                "Invalid answer name",
            )
            if kind == "refusal":
                _require(
                    not set(answer) - {"type", "name"},
                    "Refusal contains manufactured answer data",
                )
                return 1
        predicate = "noul" if self.systemone else "predicate"
        _require(kind in (predicate, "choice", "score"), "Invalid decision answer type")
        if kind == predicate:
            _probability(answer.get("noul" if self.systemone else "probability"))
            return 0
        _probability(answer.get("confidence"))
        values = answer.get("probabilities")
        _require(
            isinstance(values, dict if self.systemone else list) and bool(values),
            "Missing decision distribution",
        )
        if self.systemone:
            keys = list(values)
            if kind == "score":
                keys = [str(i) for i in range(len(values))]
                _require(
                    values.keys() == set(keys), "Invalid zero-based score ordinals"
                )
            probabilities = [values[key] for key in keys]
        else:
            _require(
                all(isinstance(item, dict) for item in values),
                "Invalid probability entries",
            )
            keys = [item.get("value") for item in values]
            probabilities = [item.get("probability") for item in values]
        for probability in probabilities:
            _probability(probability)
        _require(
            abs(sum(probabilities) - 1) <= 1e-6,
            "Decision distribution is not normalized",
        )
        if kind == "choice":
            identities = [_identity(value) for value in keys]
            _require(
                len(set(identities)) == len(identities)
                and _identity(answer.get("choice")) in identities,
                "Invalid typed decision choice",
            )
            if self.systemone:
                _require(
                    values[answer["choice"]] >= max(probabilities) - 1e-6,
                    "System One choice is not the highest-probability option",
                )
        else:
            if self.systemone:
                legend = answer.get("legend")
                _require(
                    isinstance(legend, dict)
                    and legend.keys() == values.keys()
                    and all(
                        isinstance(label, (str, dict, list))
                        for label in legend.values()
                    ),
                    "Invalid score legend",
                )
            else:
                _require(
                    all(type(key) is int for key in keys)
                    and sorted(keys) == list(range(len(keys))),
                    "Invalid zero-based score ordinals",
                )
                _require(
                    all(isinstance(item.get("label"), str) for item in values),
                    "Missing score probability label",
                )
            score = answer.get("score")
            _require(
                type(score) in (int, float)
                and is_finite_value(score)
                and 0 <= score <= len(probabilities) - 1
                and abs(
                    score
                    - sum(
                        int(key) * probability
                        for key, probability in zip(keys, probabilities, strict=True)
                    )
                )
                <= 1e-6,
                "Score is not the expected ordinal",
            )
        return 0

    def extract_response_data(self, record: RequestRecord) -> list[ParsedResponse]:
        """Reconcile the actual request; retain malformed HTTP-200 wire evidence."""
        if record.error is not None:
            return []
        if record._parsed_responses_cache is not None:
            return record._parsed_responses_cache
        try:
            _require(record.status == 200, "Expected HTTP 200 decision response")
            _require(
                record.request_info is not None
                and record.request_info.payload_bytes is not None,
                "Decision validation requires retained request payload bytes",
            )
            request = orjson.loads(record.request_info.payload_bytes)
            self._validate_request(request)
            _require(
                len(record.responses) == 1, "Expected exactly one decision response"
            )
            parsed = self.parse_response(record.responses[0])
            self._correlate(request, parsed.data.body)
            record._parsed_responses_cache = [parsed]
        except (ValueError, TypeError, KeyError, RecursionError) as error:
            record.error = ErrorDetails.from_exception(error)
            record._parsed_responses_cache = []
        return record._parsed_responses_cache

    def _correlate(self, request: dict[str, Any], response: dict[str, Any]) -> None:
        questions, answers = request["questions"], response["answers"]
        _require(
            len(questions) == len(answers), "Decision answer count differs from request"
        )
        if self.systemone:
            _require(questions.keys() == answers.keys(), "Question identifiers differ")
            answers = [answers[identifier] for identifier in questions]
            questions = list(questions.values())
        for question, answer in zip(questions, answers, strict=True):
            if not self.systemone:
                _require(
                    answer.get("name") == question.get("name"),
                    "Question names/order differ",
                )
                if answer["type"] == "refusal":
                    continue
            _require(answer["type"] == question["type"], "Question type differs")
            if question["type"] == "choice":
                if self.systemone:
                    _require(
                        isinstance(question.get("criteria"), dict)
                        and question["criteria"].keys()
                        == answer["probabilities"].keys(),
                        "Candidates differ from request",
                    )
                else:
                    _require(
                        len(answer["probabilities"]) == len(question["choices"])
                        and {
                            _identity(item["value"]) for item in answer["probabilities"]
                        }
                        == {_identity(item["value"]) for item in question["choices"]},
                        "Candidate types/values differ",
                    )
            elif question["type"] == "score":
                levels = question["criteria" if self.systemone else "levels"]
                expected = (
                    levels if self.systemone else [level["label"] for level in levels]
                )
                actual = (
                    [answer["legend"][str(i)] for i in range(len(answer["legend"]))]
                    if self.systemone
                    else [
                        item["label"]
                        for item in sorted(
                            answer["probabilities"], key=lambda item: item["value"]
                        )
                    ]
                )
                _require(
                    _json_equal(actual, expected), "Score labels differ from request"
                )

    def build_assistant_turn(self, record: RequestRecord) -> None:
        """Decisions are not generated assistant conversation text."""
        return None


class OpenAIDecisionsEndpoint(_DecisionEndpoint):
    """OpenAI Decisions schema at /v1/decisions, independent of serving engine."""


class SystemOneEndpoint(_DecisionEndpoint):
    """Jev System One schema at /v1/systemone, independent of serving engine."""

    systemone = True
