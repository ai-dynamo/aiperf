# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for single-pass ChatEndpoint chunk extraction and spec-decode probing."""

from collections import OrderedDict

import orjson
import pytest
from pytest import param

from aiperf.common.enums import ModelSelectionStrategy
from aiperf.common.models import (
    EndpointInfo,
    ModelEndpointInfo,
    ModelListInfo,
    ParsedResponse,
    ReasoningResponseData,
    RequestRecord,
    SSEField,
    SSEMessage,
    TextResponse,
    TextResponseData,
    ToolCallResponseData,
)
from aiperf.common.utils import load_json_str
from aiperf.endpoints.base_endpoint import BaseEndpoint
from aiperf.endpoints.openai_chat import ChatEndpoint
from aiperf.plugin.enums import EndpointType


def _make_model_endpoint(*, allow_empty_content: bool = False) -> ModelEndpointInfo:
    return ModelEndpointInfo(
        models=ModelListInfo(
            models=[{"name": "test-model"}],
            model_selection_strategy=ModelSelectionStrategy.ROUND_ROBIN,
        ),
        endpoint=EndpointInfo(
            type=EndpointType.CHAT,
            base_url="http://localhost:8000",
            allow_empty_content=allow_empty_content,
        ),
    )


def _make_chat_endpoint(*, allow_empty_content: bool = False) -> ChatEndpoint:
    return ChatEndpoint(_make_model_endpoint(allow_empty_content=allow_empty_content))


def _sse(payload: dict | str, perf_ns: int = 12345) -> SSEMessage:
    raw = payload if isinstance(payload, str) else orjson.dumps(payload).decode()
    return SSEMessage(perf_ns=perf_ns, packets=[SSEField(name="data", value=raw)])


@pytest.mark.parametrize(
    ("payload", "allow_empty", "expected"),
    [
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": "hello"}}],
            },
            False,
            ParsedResponse(perf_ns=12345, data=TextResponseData(text="hello")),
            id="plain-text-chunk",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "hello",
                            "tool_calls": [],
                            "reasoning_content": "",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            },
            False,
            ParsedResponse(
                perf_ns=12345,
                data=TextResponseData(text="hello"),
                usage={"prompt_tokens": 5, "completion_tokens": 1},
            ),
            id="plain-text-with-empty-defaults-and-usage",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "hi", "reasoning_content": "think"},
                    }
                ],
            },
            False,
            ParsedResponse(
                perf_ns=12345,
                data=ReasoningResponseData(content="hi", reasoning="think"),
            ),
            id="reasoning-content-mixed",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"reasoning": "plan"}}],
            },
            False,
            ParsedResponse(
                perf_ns=12345,
                data=ReasoningResponseData(content=None, reasoning="plan"),
            ),
            id="reasoning-alias",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [
                    {"index": 0, "delta": {"content": "hi", "reasoning": "think"}}
                ],
            },
            False,
            ParsedResponse(
                perf_ns=12345,
                data=ReasoningResponseData(content="hi", reasoning="think"),
            ),
            id="reasoning-alias-mixed-with-content",
        ),
        param(
            {"object": "unknown", "choices": [{"index": 0, "delta": {"content": "hi"}}]},
            False,
            None,
            id="unrecognized-object-with-text-delta",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "calling",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"name": "f", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
            },
            False,
            ParsedResponse(
                perf_ns=12345,
                data=ToolCallResponseData(tool_call_text="f{}", content="calling"),
            ),
            id="mixed-content-and-tool-calls",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": ""}}],
            },
            False,
            None,
            id="empty-content-ignored-by-default",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": ""}}],
            },
            True,
            ParsedResponse(perf_ns=12345, data=TextResponseData(text="")),
            id="empty-content-allowed",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [
                    {"index": 0, "delta": {"content": "", "reasoning_content": ""}}
                ],
            },
            True,
            ParsedResponse(
                perf_ns=12345,
                data=ReasoningResponseData(content="", reasoning=""),
            ),
            id="empty-reasoning-and-content-allowed",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
            False,
            ParsedResponse(
                perf_ns=12345,
                data=None,
                usage={"prompt_tokens": 10, "completion_tokens": 4},
            ),
            id="trailing-usage-only-chunk",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "hi"},
                        "speculative_decoding": {"num_draft_tokens": 2},
                    }
                ],
            },
            False,
            ParsedResponse(
                perf_ns=12345,
                data=TextResponseData(text="hi"),
                spec_decode_stats={"num_draft_tokens": 2},
            ),
            id="choice-spec-decode",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": "hi"}}],
                "metrics": {"speculative_decoding": {"v": 1}},
            },
            False,
            ParsedResponse(
                perf_ns=12345,
                data=TextResponseData(text="hi"),
                spec_decode_stats={"v": 1},
            ),
            id="root-metrics-spec-decode",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": "hi"}}],
                "sglext": {"spec_tokens_details": {"s": 2}},
            },
            False,
            ParsedResponse(
                perf_ns=12345,
                data=TextResponseData(text="hi"),
                spec_decode_stats={"s": 2},
            ),
            id="sglext-spec-decode",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": "hi"}}],
                "timings": {"predicted_n": 1},
            },
            False,
            ParsedResponse(
                perf_ns=12345,
                data=TextResponseData(text="hi"),
                spec_decode_stats={"predicted_n": 1},
            ),
            id="llamacpp-timings",
        ),
        param(
            {
                "object": "chat.completion.chunk",
                "choices": [
                    {"index": 0, "delta": {"content": "a"}},
                    {"index": 1, "delta": {"content": "b"}},
                ],
                "timings": {"predicted_n": 1},
            },
            False,
            ParsedResponse(perf_ns=12345, data=TextResponseData(text="a")),
            id="multi-choice-suppresses-timings",
        ),
        param("[DONE]", False, None, id="done-sentinel"),
        param("{invalid json", False, None, id="malformed-json"),
    ],
)  # fmt: skip
def test_chat_parse_response_explicit_expected_outputs(
    payload: dict | str, allow_empty: bool, expected: ParsedResponse | None
) -> None:
    """Single-pass parse_response produces exact expected ParsedResponse across shapes."""
    endpoint = _make_chat_endpoint(allow_empty_content=allow_empty)
    assert endpoint.parse_response(_sse(payload)) == expected


@pytest.mark.parametrize(
    "raw_json",
    [
        param(
            '{"object":"chat.completion.chunk","choices":[{"delta":{"content":"hi"}}],"x":'
            + ("[" * 10_000)
            + "1"
            + ("]" * 10_000)
            + "}",
            id="deeply-nested-10k",
        ),
        param(
            '{"object":"chat.completion.chunk","choices":[{"delta":{"content":"hi"}}],"logprobs":-1e400}',
            id="overflow-float-in-extra-field",
        ),
        param(
            '{"object":"chat.completion.chunk","choices":[{"delta":{"content":"\\ud800"}}]}',
            id="lone-surrogate-escape",
        ),
    ],
)  # fmt: skip
def test_chat_parse_response_preserves_orjson_rejection_of_hostile_json(
    raw_json: str,
) -> None:
    """Hostile JSON rejected by orjson degrades cleanly to None without raising."""
    endpoint = _make_chat_endpoint()
    msg = _sse(raw_json)
    assert endpoint.parse_response(msg) is None
    parsed, turn = endpoint.process_responses(
        RequestRecord(responses=[msg]), capture_assistant_turn=True
    )
    assert parsed == []
    assert turn is None


def test_chat_parse_response_handles_text_response_and_multipacket_sse() -> None:
    """Non-streaming TextResponse and multi-packet SSEMessage parse cleanly."""
    endpoint = _make_chat_endpoint()
    body = orjson.dumps(
        {
            "object": "chat.completion",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "ok"}}
            ],
        }
    ).decode()
    assert endpoint.parse_response(
        TextResponse(perf_ns=50, text=body)
    ) == ParsedResponse(perf_ns=50, data=TextResponseData(text="ok"))

    multi = SSEMessage(
        perf_ns=60,
        packets=[
            SSEField(name="event", value="message"),
            SSEField(
                name="data",
                value='{"object":"chat.completion.chunk","choices":[{"delta":{"content":"m"}}]}',
            ),
        ],
    )
    assert endpoint.parse_response(multi) == ParsedResponse(
        perf_ns=60, data=TextResponseData(text="m")
    )


def test_process_responses_captures_plain_text_and_legacy_function_call() -> None:
    """process_responses replays plain text and mixed legacy function_call turns."""
    endpoint = _make_chat_endpoint()

    plain_record = RequestRecord(
        responses=[
            _sse(
                {
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "Hi "}}],
                },
                perf_ns=10,
            ),
            _sse(
                {
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "there"}}],
                },
                perf_ns=20,
            ),
        ]
    )
    parsed_plain, plain_turn = endpoint.process_responses(
        plain_record, capture_assistant_turn=True
    )
    assert len(parsed_plain) == 2
    assert plain_turn is not None
    assert plain_turn.texts[0].contents == ["Hi there"]

    mixed_record = RequestRecord(
        responses=[
            _sse(
                {
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "Hello "}}],
                },
                perf_ns=100,
            ),
            _sse(
                {
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "world",
                                "function_call": {
                                    "name": "get_x",
                                    "arguments": '{"a":1}',
                                },
                            },
                        }
                    ],
                },
                perf_ns=200,
            ),
        ]
    )
    parsed, turn = endpoint.process_responses(mixed_record, capture_assistant_turn=True)
    assert len(parsed) == 2
    assert turn is not None
    assert turn.raw_messages is not None
    assert turn.raw_messages[0]["content"] == "Hello world"
    assert turn.raw_messages[0]["tool_calls"][0]["function"]["name"] == "get_x"


def test_chat_endpoint_subclass_hooks_remain_active() -> None:
    """Subclasses overriding _allowed_empty_channels and make_text_response_data still run."""
    hooks_called: list[str] = []

    class _CustomChat(ChatEndpoint):
        def _allowed_empty_channels(self, json_obj: dict) -> tuple[bool, bool]:
            hooks_called.append("empty_channels")
            return True, False

        def make_text_response_data(self, text: str) -> TextResponseData:
            hooks_called.append("make_text")
            return TextResponseData(text=f"custom:{text}")

    sub = _CustomChat(_make_model_endpoint(allow_empty_content=False))
    empty_res = sub.parse_response(
        _sse(
            {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": ""}}],
            }
        )
    )
    assert empty_res == ParsedResponse(perf_ns=12345, data=TextResponseData(text=""))

    text_res = sub.parse_response(
        _sse(
            {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": "ok"}}],
            }
        )
    )
    assert text_res == ParsedResponse(
        perf_ns=12345, data=TextResponseData(text="custom:ok")
    )
    assert hooks_called == ["empty_channels", "make_text"]


def test_load_json_str_default_and_custom_func() -> None:
    """load_json_str skips wrapper overhead by default and still invokes custom func."""
    assert load_json_str('{"a": 1}') == {"a": 1}
    assert load_json_str(b'{"a": 2}', func=lambda d: {"v": d["a"] * 10}) == {"v": 20}


def test_extract_spec_decode_stats_precedence_and_multichoice_guard() -> None:
    """Fast key-probe extract_spec_decode_stats preserves precedence and n>1 guard."""
    assert (
        BaseEndpoint.extract_spec_decode_stats(
            {"choices": [{"delta": {"content": "x"}}]}
        )
        is None
    )
    assert BaseEndpoint.extract_spec_decode_stats(
        {
            "metrics": {"speculative_decoding": {"v": 1}},
            "sglext": {"spec_tokens_details": {"s": 2}},
            "timings": {"t": 3},
            "choices": [{}, {}],
        }
    ) == {"v": 1}
    assert (
        BaseEndpoint.extract_spec_decode_stats(
            {"timings": {"t": 3}, "choices": [{"a": 1}, {"a": 2}]}
        )
        is None
    )


def test_chat_parse_json_response_accepts_dict_subclass_delta() -> None:
    """Fast path extracts content from dict-subclass deltas such as OrderedDict."""
    payload = {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": OrderedDict({"content": "hi"})}],
    }
    endpoint = _make_chat_endpoint()
    assert endpoint._parse_json_response(12345, payload) == ParsedResponse(
        perf_ns=12345, data=TextResponseData(text="hi")
    )


def test_chat_parse_response_finish_chunk_with_usage_preserves_usage() -> None:
    """Usage on a content-free finish chunk survives the single-choice fast path."""
    usage = {"prompt_tokens": 5, "completion_tokens": 2}
    payload = {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": usage,
    }
    assert _make_chat_endpoint().parse_response(_sse(payload)) == ParsedResponse(
        perf_ns=12345, data=None, usage=usage
    )


def test_chat_parse_response_subclass_extraction_overrides_are_called() -> None:
    """Subclasses overriding the extraction methods are not bypassed by the fast path."""

    class _Custom(ChatEndpoint):
        def extract_chat_response_data(self, json_obj: dict) -> TextResponseData:
            return TextResponseData(text="override")

        @staticmethod
        def extract_spec_decode_stats(json_obj: dict) -> dict:
            return {"custom": 1}

    payload = {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "hi"}}],
    }
    assert _Custom(_make_model_endpoint()).parse_response(
        _sse(payload)
    ) == ParsedResponse(
        perf_ns=12345,
        data=TextResponseData(text="override"),
        spec_decode_stats={"custom": 1},
    )
