# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for transport-field serialization on ModelEndpointInfo.

When a URL without a scheme is passed to aiperf (e.g. ``127.0.0.1:8000``),
``normalize_http_url`` prepends ``http://`` before validation.  The run
completes correctly, but if the auto-detected transport is stored as a plain
``str`` instead of a ``TransportType`` enum value, Pydantic emits a
``PydanticSerializationUnexpectedValue`` warning on ``model_dump()`` because
the field is declared ``TransportType | None``.

These tests pin the fix: after transport auto-detection, ``model_dump()`` must
be warning-free.
"""

from __future__ import annotations

import warnings

import pytest
from pytest import param

from aiperf.common.enums import ModelSelectionStrategy
from aiperf.common.environment import Environment
from aiperf.common.models.model_endpoint_info import (
    EndpointInfo,
    ModelEndpointInfo,
    ModelInfo,
    ModelListInfo,
)
from aiperf.config.endpoint import EndpointConfig, EndpointDefaults
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.plugin import plugins
from aiperf.plugin.enums import EndpointType, TransportType
from tests.unit.conftest import make_run_from_cli


@pytest.fixture(autouse=True)
def isolate_replay_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Environment.ENDPOINT, "REQUEST_ID_FIELD", None)
    monkeypatch.setattr(Environment.RECORD, "STRIP_PAYLOAD_BYTES", None)


def test_endpoint_config_normalizes_schemeless_urls() -> None:
    endpoint = EndpointConfig(urls=["localhost:8000"])
    assert endpoint.urls == ["http://localhost:8000"]


def test_endpoint_config_timeout_uses_endpoint_default() -> None:
    endpoint = EndpointConfig(urls=["http://localhost:8000"])
    assert endpoint.timeout == EndpointDefaults.TIMEOUT


def _endpoint_config(endpoint_type: str, resolve_run: bool) -> EndpointConfig:
    if resolve_run:
        return make_run_from_cli(
            CLIConfig(model_names=["test-model"], endpoint_type=endpoint_type)
        ).cfg.endpoint
    return EndpointConfig(urls=["http://localhost:8000"], type=endpoint_type)


@pytest.mark.parametrize("endpoint_type", [
    param("decisions", id="decisions"),
    param("systemone", id="systemone"),
])  # fmt: skip
@pytest.mark.parametrize("field", [
    param("model", id="model"),
    param("questions", id="questions"),
    param("rid", id="new-field"),
])  # fmt: skip
@pytest.mark.parametrize("resolve_run", [
    param(False, id="endpoint"),
    param(True, id="run"),
])  # fmt: skip
def test_decision_replay_rejects_request_id_body_injection(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_type: str,
    field: str,
    resolve_run: bool,
) -> None:
    monkeypatch.setattr(Environment.ENDPOINT, "REQUEST_ID_FIELD", field)
    with pytest.raises(ValueError, match="AIPERF_ENDPOINT_REQUEST_ID_FIELD"):
        _endpoint_config(endpoint_type, resolve_run)


@pytest.mark.parametrize("endpoint_type", [
    param("decisions", id="decisions"),
    param("systemone", id="systemone"),
])  # fmt: skip
@pytest.mark.parametrize("field", [
    param(None, id="unset"),
    param("", id="empty"),
])  # fmt: skip
def test_decision_replay_allows_header_request_ids(
    monkeypatch: pytest.MonkeyPatch, endpoint_type: str, field: str | None
) -> None:
    monkeypatch.setattr(Environment.ENDPOINT, "REQUEST_ID_FIELD", field)
    assert _endpoint_config(endpoint_type, True).type == endpoint_type


def test_chat_keeps_request_id_body_injection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Environment.ENDPOINT, "REQUEST_ID_FIELD", "rid")
    assert _endpoint_config("chat", True).type == EndpointType.CHAT
    assert Environment.ENDPOINT.REQUEST_ID_FIELD == "rid"


@pytest.mark.parametrize("requires_payload", [True, False])
def test_request_id_body_guard_uses_endpoint_metadata(
    monkeypatch: pytest.MonkeyPatch, requires_payload: bool
) -> None:
    metadata = plugins.get_endpoint_metadata(EndpointType.CHAT).model_copy(
        update={"requires_request_payload": requires_payload}
    )
    monkeypatch.setattr(plugins, "get_endpoint_metadata", lambda _: metadata)
    monkeypatch.setattr(Environment.ENDPOINT, "REQUEST_ID_FIELD", "rid")
    if requires_payload:
        with pytest.raises(ValueError, match="AIPERF_ENDPOINT_REQUEST_ID_FIELD"):
            _endpoint_config("chat", False)
    else:
        assert _endpoint_config("chat", False).type == EndpointType.CHAT


@pytest.mark.parametrize("endpoint_type", [
    param("decisions", id="decisions"),
    param("systemone", id="systemone"),
])  # fmt: skip
@pytest.mark.parametrize("resolve_run", [
    param(False, id="endpoint"),
    param(True, id="run"),
])  # fmt: skip
def test_required_payload_rejects_forced_stripping_at_config_validation(
    monkeypatch: pytest.MonkeyPatch, endpoint_type: str, resolve_run: bool
) -> None:
    monkeypatch.setenv("AIPERF_RECORD_STRIP_PAYLOAD_BYTES", "true")
    monkeypatch.setattr(Environment, "RECORD", type(Environment.RECORD)())

    with pytest.raises(ValueError, match="AIPERF_RECORD_STRIP_PAYLOAD_BYTES"):
        _endpoint_config(endpoint_type, resolve_run)


@pytest.mark.parametrize("endpoint_type", [
    param("decisions", id="decisions"),
    param("systemone", id="systemone"),
])  # fmt: skip
@pytest.mark.parametrize("setting", [
    param(False, id="retain"),
    param(None, id="automatic"),
])  # fmt: skip
@pytest.mark.parametrize("resolve_run", [
    param(False, id="endpoint"),
    param(True, id="run"),
])  # fmt: skip
def test_required_payload_allows_retention_and_auto_detection(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_type: str,
    setting: bool | None,
    resolve_run: bool,
) -> None:
    monkeypatch.setattr(Environment.RECORD, "STRIP_PAYLOAD_BYTES", setting)

    endpoint = _endpoint_config(endpoint_type, resolve_run)

    assert endpoint.type == endpoint_type
    assert Environment.RECORD.STRIP_PAYLOAD_BYTES is setting


@pytest.mark.parametrize("setting", [
    param(True, id="strip"),
    param(False, id="retain"),
    param(None, id="automatic"),
])  # fmt: skip
@pytest.mark.parametrize("resolve_run", [
    param(False, id="endpoint"),
    param(True, id="run"),
])  # fmt: skip
def test_chat_preserves_payload_stripping_settings(
    monkeypatch: pytest.MonkeyPatch, setting: bool | None, resolve_run: bool
) -> None:
    monkeypatch.setattr(Environment.RECORD, "STRIP_PAYLOAD_BYTES", setting)

    endpoint = _endpoint_config("chat", resolve_run)

    assert endpoint.type == EndpointType.CHAT
    assert Environment.RECORD.STRIP_PAYLOAD_BYTES is setting


def test_uuid_and_strip_rejects_non_chat_endpoint() -> None:
    with pytest.raises(ValueError, match="requires endpoint type 'chat'"):
        EndpointConfig(
            urls=["http://localhost:8000"],
            type=EndpointType.COMPLETIONS,
            uuid_and_strip=True,
        )


def test_per_chunk_usage_requires_server_token_count() -> None:
    with pytest.raises(ValueError, match="requires --use-server-token-count"):
        EndpointConfig(
            urls=["http://localhost:8000"],
            per_chunk_usage=True,
            use_server_token_count=False,
        )


def test_per_chunk_usage_requires_chat_endpoint() -> None:
    with pytest.raises(ValueError, match="requires endpoint type 'chat'"):
        EndpointConfig(
            urls=["http://localhost:8000"],
            type=EndpointType.COMPLETIONS,
            per_chunk_usage=True,
            use_server_token_count=True,
        )


def test_per_chunk_usage_requires_streaming() -> None:
    with pytest.raises(ValueError, match="requires --streaming"):
        EndpointConfig(
            urls=["http://localhost:8000"],
            type=EndpointType.CHAT,
            per_chunk_usage=True,
            use_server_token_count=True,
            streaming=False,
        )


def test_per_chunk_usage_with_server_token_count_is_valid() -> None:
    endpoint = EndpointConfig(
        urls=["http://localhost:8000"],
        type=EndpointType.CHAT,
        per_chunk_usage=True,
        use_server_token_count=True,
        streaming=True,
    )
    assert endpoint.per_chunk_usage is True


@pytest.mark.parametrize(
    "store_value",
    [
        param(True, id="bool_true"),
        param("True", id="str_true_capitalized"),
    ],
)  # fmt: skip
def test_responses_store_true_requires_server_token_count(store_value) -> None:
    with pytest.raises(ValueError, match="Add --use-server-token-count"):
        EndpointConfig(
            urls=["http://localhost:8000"],
            type=EndpointType.RESPONSES,
            extra={"store": store_value},
            use_server_token_count=False,
        )


def test_responses_store_true_with_server_token_count_is_valid() -> None:
    endpoint = EndpointConfig(
        urls=["http://localhost:8000"],
        type=EndpointType.RESPONSES,
        extra={"store": True},
        use_server_token_count=True,
    )
    assert endpoint.extra["store"] is True


@pytest.mark.parametrize(
    "endpoint_type,extra",
    [
        param(EndpointType.RESPONSES, {"store": False}, id="responses_store_false"),
        param(EndpointType.RESPONSES, {}, id="responses_no_store"),
        param(EndpointType.CHAT, {"store": True}, id="chat_store_true"),
    ],
)  # fmt: skip
def test_store_gate_does_not_reject_when_chaining_inactive(
    endpoint_type, extra
) -> None:
    endpoint = EndpointConfig(
        urls=["http://localhost:8000"],
        type=endpoint_type,
        extra=extra,
        use_server_token_count=False,
    )
    assert endpoint.type == endpoint_type


def _make_model_endpoint(
    base_url: str, transport: TransportType | None = None
) -> ModelEndpointInfo:
    return ModelEndpointInfo(
        models=ModelListInfo(
            models=[ModelInfo(name="test-model")],
            model_selection_strategy=ModelSelectionStrategy.ROUND_ROBIN,
        ),
        endpoint=EndpointInfo(
            type=EndpointType.CHAT,
            base_urls=[base_url],
        ),
        transport=transport,
    )


@pytest.mark.parametrize(
    ("base_url", "transport"),
    [
        param("http://127.0.0.1:8000", TransportType("http"), id="bare-url-auto-transport"),
        param("http://127.0.0.1:8000", TransportType("http"), id="explicit-http-url-auto-transport"),
        param("https://api.example.com", TransportType("http"), id="https-url-auto-transport"),
        param("http://127.0.0.1:8000", None, id="no-transport-none"),
    ],
)  # fmt: skip
def test_model_endpoint_info_model_dump_no_pydantic_serialization_warning(
    base_url: str, transport: TransportType | None
) -> None:
    """model_dump() must not emit PydanticSerializationUnexpectedValue.

    Storing the bare plugin-name string (e.g. 'http') instead of
    TransportType('http') on the transport field triggers the warning because
    Pydantic can't serialize a plain str as the declared TransportType enum.
    """
    endpoint = _make_model_endpoint(base_url, transport)

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        endpoint.model_dump()

    pydantic_warnings = [
        w for w in captured if "PydanticSerializationUnexpectedValue" in str(w.message)
    ]
    assert not pydantic_warnings, (
        f"Unexpected Pydantic serialization warnings for url={base_url!r} "
        f"transport={transport!r}: {pydantic_warnings}"
    )


@pytest.mark.parametrize(
    "base_url",
    [
        param("http://127.0.0.1:8000", id="http-ip-port"),
        param("http://localhost:8000", id="http-localhost"),
        param("https://api.example.com", id="https-domain"),
    ],
)  # fmt: skip
def test_model_endpoint_info_bare_string_transport_triggers_warning(
    base_url: str,
) -> None:
    """Assigning a bare str to transport post-validation does trigger the warning.

    This is the regression canary: if this test starts failing (no warning),
    Pydantic changed its coercion behavior and the fix may no longer be needed.
    """
    endpoint = _make_model_endpoint(base_url)
    # Deliberately assign a bare string post-validation (the pre-fix behavior)
    endpoint.transport = "http"  # type: ignore[assignment]

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        endpoint.model_dump()

    pydantic_warnings = [
        w for w in captured if "PydanticSerializationUnexpectedValue" in str(w.message)
    ]
    assert pydantic_warnings, (
        "Expected a PydanticSerializationUnexpectedValue warning when transport is a bare "
        "string, but none was emitted. Pydantic may have changed its behavior."
    )
