# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import logging
from copy import deepcopy
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import orjson
import pytest
from pytest import param

from aiperf.auth.base_signer import SignedRequest
from aiperf.common import readiness_probe
from aiperf.common.models import BinaryResponse, ErrorDetails
from aiperf.config.flags.cli_config import CLIConfig


class _FakeRecord:
    status: int = 400
    error: None = None


class _FakeClient:
    def __init__(self, status: int = 400) -> None:
        self.posted_urls: list[str] = []
        self.payloads: list[dict[str, Any]] = []
        self._status = status

    async def post_request(
        self,
        request_url: str,
        payload: bytes,
        headers: dict[str, str],
        timeout: object,
        **kwargs: Any,
    ) -> _FakeRecord:
        del headers, timeout, kwargs
        decoded_payload = orjson.loads(payload)
        assert isinstance(decoded_payload, dict)
        self.posted_urls.append(request_url)
        self.payloads.append(decoded_payload)
        record = _FakeRecord()
        record.status = self._status
        return record


def test_wait_inference_warns_on_endpoint_type_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="aiperf.common.readiness_probe")
    client = _FakeClient()

    asyncio.run(
        readiness_probe._wait_inference(
            client=cast(Any, client),
            url="http://server",
            model_name="model-a",
            endpoint_type="responses",
            custom_endpoint=None,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )

    assert "endpoint type 'responses'" in caplog.text
    assert "may not prove model readiness" in caplog.text
    assert client.posted_urls == ["http://server/v1/chat/completions"]
    assert client.payloads[0]["model"] == "model-a"
    assert "messages" in client.payloads[0]


def test_wait_inference_dedicated_template_does_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="aiperf.common.readiness_probe")
    client = _FakeClient()

    asyncio.run(
        readiness_probe._wait_inference(
            client=cast(Any, client),
            url="http://server",
            model_name="embedder",
            endpoint_type="embeddings",
            custom_endpoint=None,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )

    assert "no dedicated request template" not in caplog.text
    assert client.posted_urls == ["http://server/v1/embeddings"]
    assert client.payloads == [{"input": "Lo", "model": "embedder"}]


def test_wait_inference_messages_uses_dedicated_template(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="aiperf.common.readiness_probe")
    client = _FakeClient()

    asyncio.run(
        readiness_probe._wait_inference(
            client=cast(Any, client),
            url="http://server",
            model_name="claude-sonnet-4-20250514",
            endpoint_type="messages",
            custom_endpoint=None,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )

    # The Messages endpoint has a dedicated template, so no chat fallback
    # warning and the probe hits /v1/messages with a Messages-shaped body
    # (max_tokens is required by the Anthropic API).
    assert "no dedicated request template" not in caplog.text
    assert client.posted_urls == ["http://server/v1/messages"]
    assert client.payloads == [
        {
            "messages": [{"role": "user", "content": "Lo"}],
            "max_tokens": 1,
            "model": "claude-sonnet-4-20250514",
        }
    ]


class _FakeSigner:
    """Minimal stand-in for a configured RequestSignerProtocol."""

    async def sign(
        self, method: str, url: str, headers: dict[str, str], body: bytes | None
    ) -> SignedRequest:
        return SignedRequest(headers=headers)


@pytest.mark.parametrize("status", [401, 403])
def test_wait_inference_signed_401_403_raises_instead_of_ready(status: int) -> None:
    """A signed probe rejected with 401/403 must not be treated as ready.

    Unlike the unsigned case (any status < 500 counts as ready), a rejected
    *signed* request almost always means the signature itself is
    misconfigured (bad credentials/region/service), so the probe should
    fail fast with a clear error rather than silently reporting ready.
    """
    client = _FakeClient(status=status)

    with pytest.raises(RuntimeError, match=str(status)):
        asyncio.run(
            readiness_probe._wait_inference(
                client=cast(Any, client),
                url="http://server",
                model_name="model-a",
                endpoint_type="chat",
                custom_endpoint=None,
                timeout_s=1.0,
                interval_s=0.1,
                headers={},
                signer=cast(Any, _FakeSigner()),
            )
        )


def test_wait_inference_unsigned_403_still_counts_as_ready() -> None:
    """Without a signer, 401/403 keeps the documented < 500 behavior."""
    client = _FakeClient(status=403)

    asyncio.run(
        readiness_probe._wait_inference(
            client=cast(Any, client),
            url="http://server",
            model_name="model-a",
            endpoint_type="chat",
            custom_endpoint=None,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )

    assert client.posted_urls == ["http://server/v1/chat/completions"]


class _FakeReadyRecord:
    """A get_request response that the probe treats as 'server live'."""

    status: int = 200
    error: None = None
    responses: list[Any]

    def __init__(self, body: str) -> None:
        text_resp = type("_Resp", (), {"text": body})()
        self.responses = [text_resp]


class _FakeMultiClient:
    """Captures every URL passed to get_request/post_request for assertion."""

    def __init__(self, models_payload: bytes | None = None) -> None:
        self.urls: list[str] = []
        self._models_payload = models_payload or orjson.dumps(
            {"data": [{"id": "served-model"}]}
        )

    async def get_request(
        self, url: str, headers: dict[str, str], timeout: object, **kwargs: Any
    ) -> _FakeReadyRecord:
        del headers, timeout, kwargs
        self.urls.append(url)
        return _FakeReadyRecord(self._models_payload.decode("utf-8"))

    async def post_request(
        self,
        request_url: str,
        payload: bytes,
        headers: dict[str, str],
        timeout: object,
        **kwargs: Any,
    ) -> _FakeRecord:
        del payload, headers, timeout, kwargs
        self.urls.append(request_url)
        return _FakeRecord()

    async def close(self) -> None:
        return None


def test_wait_for_endpoint_receives_normalized_urls_from_endpoint_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test: the readiness probe must see scheme-prefixed URLs.

    Before the fix, `EndpointConfig(urls=["localhost:8000"]).urls` returned
    the raw string and `wait_for_endpoint` passed `localhost:8000/v1/models`
    to aiohttp, which raised NonHttpUrlClientError.

    This test wires `EndpointConfig` to a fake aiohttp client and asserts
    every URL the client sees is well-formed (starts with `http://` or
    `https://`).
    """

    fake = _FakeMultiClient(
        models_payload=orjson.dumps({"data": [{"id": "served-model"}]})
    )

    # `wait_for_endpoint` constructs `AioHttpClient` internally — patch the
    # import so it returns our fake instead.
    monkeypatch.setattr(
        "aiperf.transports.aiohttp_client.AioHttpClient",
        lambda *args, **kwargs: fake,
    )

    config = CLIConfig(model_names=["served-model"], urls=["localhost:8000"])
    assert config.urls == ["http://localhost:8000"], (
        "EndpointConfig must prepend http:// to scheme-less URLs"
    )

    asyncio.run(
        readiness_probe.wait_for_endpoint(
            urls=config.urls,
            model_names=config.model_names,
            mode="models",
            endpoint_type="chat",
            custom_endpoint=None,
            timeout_s=2.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )

    assert fake.urls, "wait_for_endpoint should have made at least one request"
    for url in fake.urls:
        assert url.startswith(("http://", "https://")), (
            f"URL {url!r} reached the HTTP client without a scheme — "
            f"EndpointConfig normalization is broken"
        )
    assert fake.urls[0] == "http://localhost:8000/v1/models"


@pytest.mark.parametrize(
    "mode, base_path, custom_endpoint, expected_paths",
    [
        param(
            "both", "", None, ["/v1/models", "/v1/chat/completions"], id="default"
        ),
        param(
            "inference",
            "/v1/chat/completions/",
            None,
            ["/v1/chat/completions"],
            id="existing-path",
        ),
        param(
            "both",
            "/proxy/",
            "/generate",
            ["/proxy/v1/models", "/proxy/generate"],
            id="custom-path",
        ),
    ],
)  # fmt: skip
def test_readiness_preserves_query_while_appending_endpoint(
    mode: str, base_path: str, custom_endpoint: str | None, expected_paths: list[str]
) -> None:
    """Probe paths must precede repeated queries, including trailing slashes in values."""
    client = _FakeMultiClient()
    query = "?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/"
    common = dict(
        client=cast(Any, client),
        url="http://server" + base_path + query,
        model_name="served-model",
        timeout_s=1.0,
        interval_s=0.1,
        headers={},
        signer=None,
    )
    if mode == "both":
        asyncio.run(readiness_probe._wait_models(**common))
    asyncio.run(
        readiness_probe._wait_inference(
            **common,
            endpoint_type="chat",
            custom_endpoint=custom_endpoint,
        )
    )
    assert client.urls == ["http://server" + path + query for path in expected_paths]


@pytest.mark.parametrize("suffix", ["", "?tag=first&tag=&tag=last#fragment"])
@pytest.mark.parametrize("trailing_slash", ["", "/"])
def test_readiness_preserves_semicolon_path_parameters(
    monkeypatch: pytest.MonkeyPatch, suffix: str, trailing_slash: str
) -> None:
    client = _FakeMultiClient()
    monkeypatch.setattr(
        "aiperf.transports.aiohttp_client.AioHttpClient",
        lambda *args, **kwargs: client,
    )
    base_url = "http://server/proxy;tenant=blue"

    asyncio.run(
        readiness_probe.wait_for_endpoint(
            urls=[base_url + trailing_slash + suffix],
            model_names=["served-model"],
            mode="both",
            endpoint_type="chat",
            custom_endpoint="/generate",
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )

    assert client.urls == [
        base_url + "/v1/models" + suffix,
        base_url + "/generate" + suffix,
    ]


class _KwargCapturingClient:
    """Records the keyword arguments each probe request was issued with."""

    def __init__(self, models_body: str | None = None) -> None:
        self._models_body = models_body or orjson.dumps(
            {"data": [{"id": "model-a"}]}
        ).decode("utf-8")
        self.get_kwargs: list[dict[str, Any]] = []
        self.post_kwargs: list[dict[str, Any]] = []

    async def get_request(
        self, url: str, headers: dict[str, str], **kwargs: Any
    ) -> _FakeReadyRecord:
        del url, headers
        self.get_kwargs.append(kwargs)
        return _FakeReadyRecord(self._models_body)

    async def post_request(
        self, request_url: str, payload: bytes, headers: dict[str, str], **kwargs: Any
    ) -> _FakeRecord:
        del request_url, payload, headers
        self.post_kwargs.append(kwargs)
        return _FakeRecord()

    async def close(self) -> None:
        return None


class TestSignedProbesDoNotFollowRedirects:
    """These signed probe requests exist only because SigV4 support was added,
    so the exposure is introduced here rather than inherited. A redirect would
    hand ``x-amz-security-token`` -- a bearer credential -- to whatever origin
    the benchmarked endpoint names.
    """

    def test_signed_models_probe_refuses_redirects(self) -> None:
        client = _KwargCapturingClient()

        asyncio.run(
            readiness_probe._wait_models(
                client=cast(Any, client),
                url="http://server",
                model_name="model-a",
                timeout_s=1.0,
                interval_s=0.1,
                headers={},
                signer=cast(Any, _FakeSigner()),
            )
        )

        assert client.get_kwargs
        assert all(k.get("allow_redirects") is False for k in client.get_kwargs)

    def test_signed_inference_probe_refuses_redirects(self) -> None:
        client = _KwargCapturingClient()

        asyncio.run(
            readiness_probe._wait_inference(
                client=cast(Any, client),
                url="http://server",
                model_name="model-a",
                endpoint_type="chat",
                custom_endpoint=None,
                timeout_s=1.0,
                interval_s=0.1,
                headers={},
                signer=cast(Any, _FakeSigner()),
            )
        )

        assert client.post_kwargs
        assert all(k.get("allow_redirects") is False for k in client.post_kwargs)

    def test_unsigned_probes_still_follow_redirects(self) -> None:
        client = _KwargCapturingClient()

        asyncio.run(
            readiness_probe._wait_inference(
                client=cast(Any, client),
                url="http://server",
                model_name="model-a",
                endpoint_type="chat",
                custom_endpoint=None,
                timeout_s=1.0,
                interval_s=0.1,
                headers={},
                signer=None,
            )
        )

        assert client.post_kwargs
        assert all("allow_redirects" not in k for k in client.post_kwargs)


class _RejectingRecord:
    """A probe response carrying an upstream rejection body."""

    def __init__(self, status: int, message: str) -> None:
        self.status = status
        self.error = type("_Err", (), {"message": message})()
        self.responses: list[Any] = []


class _RejectingClient:
    def __init__(self, status: int, message: str = "") -> None:
        self._status = status
        self._message = message

    async def post_request(
        self, request_url: str, payload: bytes, headers: dict[str, str], **kwargs: Any
    ) -> _RejectingRecord:
        del request_url, payload, headers, kwargs
        return _RejectingRecord(self._status, self._message)


class TestSignedRejectionDiagnosisIsHonest:
    """A 401/403 on a signed probe still stops preflight -- retrying fixes none
    of the plausible causes -- but the message must not assert a signature
    mismatch. API Gateway answers an unrouted path with 403 ``Missing
    Authentication Token``, and ``execute-api`` is this feature's headline
    target, so a correctly signed run can land here with nothing whatsoever
    wrong with its signature.
    """

    def test_a_plain_403_lists_alternatives_rather_than_asserting_a_cause(
        self,
    ) -> None:
        client = _RejectingClient(status=403)

        with pytest.raises(RuntimeError) as excinfo:
            asyncio.run(
                readiness_probe._wait_inference(
                    client=cast(Any, client),
                    url="http://server",
                    model_name="model-a",
                    endpoint_type="chat",
                    custom_endpoint=None,
                    timeout_s=1.0,
                    interval_s=0.1,
                    headers={},
                    signer=cast(Any, _FakeSigner()),
                )
            )

        message = str(excinfo.value)
        assert "may mean" in message
        assert "IAM" in message
        assert "does not route" in message

    def test_api_gateway_unrouted_path_is_named_as_such(self) -> None:
        client = _RejectingClient(status=403, message="Missing Authentication Token")

        with pytest.raises(RuntimeError) as excinfo:
            asyncio.run(
                readiness_probe._wait_inference(
                    client=cast(Any, client),
                    url="http://server",
                    model_name="model-a",
                    endpoint_type="chat",
                    custom_endpoint=None,
                    timeout_s=1.0,
                    interval_s=0.1,
                    headers={},
                    signer=cast(Any, _FakeSigner()),
                )
            )

        message = str(excinfo.value)
        assert "does not route" in message
        # The signature is fine in this case; do not send the user chasing it.
        assert "--aws-region" not in message


@pytest.mark.parametrize(
    "payload,expected",
    [
        param('{"data":[{"id":"served-model"}]}', True, id="openai"),
        param('{"models":[{"name":"served-model"}]}', True, id="typesafe"),
        param('{"data":[{"id":"served-model"}],"error":null}', True, id="openai-null-error"),
        param('{"models":[{"name":"served-model"}],"error":null}', True, id="typesafe-null-error"),
        param('{"error":{"message":"loading"},"models":[{"name":"served-model"}]}', False, id="typesafe-error"),
        param('{"error":{"message":"loading"},"data":[{"id":"served-model"}]}', True, id="openai-error-legacy"),
        param('{"data":[],"models":[{"name":"served-model"}]}', True, id="mixed-catalog"),
        param('{"models":[{"name":"other"}]}', False, id="absent-model"),
        param('{"models":[{"id":"served-model"}]}', False, id="wrong-typesafe-field"),
        param('{"data":[{"name":"served-model"}]}', False, id="wrong-openai-field"),
        param('{"models":{}}', False, id="wrong-container"),
        param('{"models":[null,1,{}]}', False, id="wrong-entries"),
        param('[]', False, id="array-root"),
        param('null', False, id="null-root"),
        param('invalid', False, id="malformed-json"),
    ],
)  # fmt: skip
def test_model_catalog_supports_both_contracts(payload: str, expected: bool) -> None:
    assert readiness_probe._model_in_payload(payload, "served-model") is expected


@pytest.mark.parametrize("error", [None, {"message": "loading"}, False, 0, ""])
@pytest.mark.parametrize("catalog,field", [("data", "id"), ("models", "name")])
def test_catalog_error_gate_preserves_legacy_openai_matching(
    catalog: str, field: str, error: Any
) -> None:
    payload = orjson.dumps({catalog: [{field: "served-model"}], "error": error})
    assert readiness_probe._model_in_payload(payload, "served-model") is (
        catalog == "data" or error is None
    )


@pytest.mark.parametrize(
    "endpoint_type", ["decisions", "systemone", "chat", "completions"]
)
@pytest.mark.parametrize("catalog,field", [("data", "id"), ("models", "name")])
@pytest.mark.parametrize("error", [None, {"message": "loading"}, False, 0, ""])
def test_models_readiness_error_gate_is_endpoint_specific(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_type: str,
    catalog: str,
    field: str,
    error: Any,
) -> None:
    entries = {catalog: [{field: "served-model"}]}
    getter = AsyncMock(
        side_effect=[
            _FakeReadyRecord(orjson.dumps({**entries, "error": error}).decode()),
            _FakeReadyRecord(orjson.dumps(entries).decode()),
        ]
    )
    client = _FakeMultiClient()
    monkeypatch.setattr(client, "get_request", getter)

    asyncio.run(
        readiness_probe._wait_models(
            client=cast(Any, client),
            url="http://server",
            model_name="served-model",
            endpoint_type=endpoint_type,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )

    rejects_error = catalog == "models" or endpoint_type in ("decisions", "systemone")
    assert getter.await_count == (2 if rejects_error and error is not None else 1)


@pytest.fixture(params=["decisions", "systemone"])
def decision_probe_case(request: pytest.FixtureRequest) -> tuple[str, dict, dict]:
    endpoint_type = request.param
    question = {"instructions": "Does the input contain text?", "type": "predicate"}
    answer = {"name": "readiness", "type": "predicate", "probability": 0.8}
    body = {
        "model": "served-model",
        "input": "Lo",
        "questions": [{"name": "readiness", **question}],
    }
    response = {"model": "served-model", "answers": [answer]}
    if endpoint_type == "systemone":
        body = {
            "model": "served-model",
            "state": "Lo",
            "questions": {"readiness": {**question, "type": "noul"}},
        }
        response = {
            "model": "served-model",
            "answers": {"readiness": {"type": "noul", "noul": 0.8}},
        }
    return endpoint_type, body, response


@pytest.mark.parametrize(
    "error", [None, {"message": "loading"}, "loading", False, 0, ""]
)
def test_decision_probe_distinguishes_null_error_from_error_values(
    decision_probe_case: tuple[str, dict, dict], error: Any
) -> None:
    endpoint_type, _, response = decision_probe_case
    payload = {**response, "error": error}
    record = _FakeReadyRecord(orjson.dumps(payload).decode())
    assert readiness_probe._decision_probe_ready(record, endpoint_type) is (
        error is None
    )


class _DecisionProbeClient(_FakeMultiClient):
    def __init__(self, records: list[_FakeReadyRecord]) -> None:
        super().__init__(
            models_payload=orjson.dumps({"models": [{"name": "served-model"}]})
        )
        self.records = iter(records)
        self.payloads: list[dict] = []
        self.headers: list[dict[str, str]] = []

    async def get_request(self, url: str, **kwargs: Any) -> _FakeReadyRecord:
        assert url not in self.urls, (
            "A valid model catalog should pass on the first attempt"
        )
        return await super().get_request(url, **kwargs)

    async def post_request(
        self, request_url: str, payload: bytes, headers: dict[str, str], **kwargs: Any
    ) -> _FakeReadyRecord:
        self.urls.append(request_url)
        self.payloads.append(orjson.loads(payload))
        self.headers.append(headers)
        return next(self.records)


@pytest.mark.parametrize("signed", [False, True])
def test_decision_inference_probe_disables_redirects(
    monkeypatch: pytest.MonkeyPatch,
    decision_probe_case: tuple[str, dict, dict],
    signed: bool,
) -> None:
    endpoint_type, _, response = decision_probe_case
    client = _DecisionProbeClient([])
    poster = AsyncMock(return_value=_FakeReadyRecord(orjson.dumps(response).decode()))
    monkeypatch.setattr(client, "post_request", poster)
    asyncio.run(
        readiness_probe._wait_inference(
            client=cast(Any, client),
            url="http://server",
            model_name="served-model",
            endpoint_type=endpoint_type,
            custom_endpoint=None,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=cast(Any, _FakeSigner()) if signed else None,
        )
    )
    assert poster.call_args.kwargs.get("allow_redirects") is False


@pytest.mark.parametrize(
    "base_path,custom_endpoint,expected_path",
    [
        param("", None, "/v1/{endpoint_type}", id="default-path"),
        param("/v1", None, "/v1/{endpoint_type}", id="version-base"),
        param("/v1/", None, "/v1/{endpoint_type}", id="version-base-slash"),
        param("/v1/{endpoint_type}/", None, "/v1/{endpoint_type}/", id="complete-endpoint"),
        param("/gateway", None, "/gateway/v1/{endpoint_type}", id="gateway-prefix"),
        param("/proxy;tenant=blue/", "/decision-probe", "/proxy;tenant=blue/decision-probe", id="custom-path"),
        param("/v1/{endpoint_type}", "/v1/{endpoint_type}", "/v1/{endpoint_type}", id="custom-overlap"),
        param("/tenant/v1/{endpoint_type}", "/v1/{endpoint_type}/", "/tenant/v1/{endpoint_type}", id="trailing-custom-overlap"),
        param("/tenant/v1/{endpoint_type}/", "/tenant/v1/{endpoint_type}/", "/tenant/v1/{endpoint_type}/", id="trailing-custom-full-overlap"),
        param("/tenant/v1/evaluate/", "/v1/evaluate/", "/tenant/v1/evaluate/", id="authored-custom-route-slash"),
        param("/tenant/v1/evaluate/", "/", "/tenant/v1/evaluate/", id="authored-custom-route-slash-only"),
        param("/tenant/v1/evaluate/", "", "/tenant/v1/evaluate/", id="authored-custom-route-empty-override"),
        param("/tenant/v1/", "/v1/evaluate/", "/tenant/v1/evaluate/", id="custom-route-api-root-slash"),
        param("/tenant/v1", "/v1/", "/tenant/v1/", id="explicit-version-root-retains-custom-slash"),
        param("/tenant/v1/", "v1/", "/tenant/v1/", id="explicit-version-root-retains-base-slash"),
        param("/tenant/v1/team/v1", "/tenant/v1/team/v1", "/tenant/v1/team/v1", id="ambiguous-catalog-inference-only"),
        param("/tenant/v1/team/v1/evaluate", "/", "/tenant/v1/team/v1/evaluate", id="ambiguous-empty-override-inference-only"),
        param("/tenant/v1/team/v1", "", "/tenant/v1/team/v1", id="ambiguous-version-root-inference-only"),
        param("/tenant", "/v1/{endpoint_type}/", "/tenant/v1/{endpoint_type}/", id="trailing-custom-no-overlap"),
        param("", "", "", id="empty-custom"),
        param("/proxy", "", "/proxy", id="empty-custom-prefix"),
    ],
)  # fmt: skip
def test_decision_probe_uses_own_contract_and_preserves_request_settings(
    decision_probe_case: tuple[str, dict, dict],
    base_path: str,
    custom_endpoint: str | None,
    expected_path: str,
) -> None:
    endpoint_type, body, response = decision_probe_case
    base_path = base_path.format(endpoint_type=endpoint_type)
    if custom_endpoint is not None:
        custom_endpoint = custom_endpoint.format(endpoint_type=endpoint_type)
    expected_path = expected_path.format(endpoint_type=endpoint_type)
    client = _DecisionProbeClient([_FakeReadyRecord(orjson.dumps(response).decode())])
    query = "?tag=first&tag=&prefix=%2Fraw/"
    asyncio.run(
        readiness_probe._wait_inference(
            client=cast(Any, client),
            url="http://server" + base_path + query,
            model_name="served-model",
            endpoint_type=endpoint_type,
            custom_endpoint=custom_endpoint,
            timeout_s=1.0,
            interval_s=0.1,
            headers={"Authorization": "Bearer test", "X-Probe": "preserved"},
            signer=None,
        )
    )
    assert client.urls == ["http://server" + expected_path + query]
    assert client.payloads == [body]
    assert client.headers == [
        {
            "Content-Type": "application/json",
            "Authorization": "Bearer test",
            "X-Probe": "preserved",
        }
    ]


@pytest.mark.parametrize(
    "status,bad_body",
    [
        param(301, "valid", id="moved-permanently"),
        param(302, "valid", id="found-redirect"),
        param(303, "valid", id="see-other"),
        param(307, "valid", id="temporary-redirect"),
        param(308, "valid", id="permanent-redirect"),
        param(401, "valid", id="unauthorized"),
        param(403, "valid", id="forbidden"),
        param(404, "valid", id="wrong-route"),
        param(429, "valid", id="rate-limited"),
        param(500, "valid", id="server-error"),
        param(503, "valid", id="unavailable"),
        param(200, {"error": {"message": "not-ready"}}, id="error-envelope"),
        param(200, "invalid", id="malformed-json"),
        param(200, "binary", id="binary-response"),
        param(200, [], id="array-root"),
        param(200, None, id="null-root"),
        param(200, {}, id="missing-model-and-answers"),
        param(200, {"model": "served-model", "answers": []}, id="empty-answers"),
        param(200, ("probability", True), id="true-probability"),
        param(200, ("probability", False), id="false-probability"),
        param(200, ("probability", 1.5), id="probability-too-high"),
        param(200, ("probability", -0.5), id="probability-too-low"),
        param(200, ("probability", "0.8"), id="string-probability"),
        param(200, ("probability", None), id="null-probability"),
    ],
)  # fmt: skip
def test_decision_probe_retries_non_serving_responses(
    decision_probe_case: tuple[str, dict, dict], status: int, bad_body: Any
) -> None:
    endpoint_type, _, response = decision_probe_case
    if isinstance(bad_body, tuple):
        invalid = deepcopy(response)
        answer = (
            invalid["answers"]["readiness"]
            if endpoint_type == "systemone"
            else invalid["answers"][0]
        )
        answer["noul" if endpoint_type == "systemone" else "probability"] = bad_body[1]
        bad_body = invalid
    first_body = (
        orjson.dumps(response).decode()
        if bad_body == "valid"
        else bad_body
        if isinstance(bad_body, str)
        else orjson.dumps(bad_body).decode()
    )
    first = _FakeReadyRecord(first_body)
    first.status = status
    if bad_body == "binary":
        first.responses = [
            BinaryResponse(
                perf_ns=1,
                raw_bytes=b"not-json",
                content_type="application/octet-stream",
            )
        ]
    client = _DecisionProbeClient(
        [first, _FakeReadyRecord(orjson.dumps(response).decode())]
    )
    asyncio.run(
        readiness_probe._wait_inference(
            client=cast(Any, client),
            url="http://server",
            model_name="served-model",
            endpoint_type=endpoint_type,
            custom_endpoint=None,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )
    assert client.urls == ["http://server/v1/" + endpoint_type] * 2


@pytest.mark.parametrize(
    "mode", [param("models", id="models"), param("both", id="both")]
)
@pytest.mark.parametrize("base_path,custom_endpoint,prefix", [
    param("", None, "", id="origin"),
    param("/v1/", None, "", id="version-base"),
    param("/v1/{endpoint_type}", None, "", id="complete-endpoint"),
    param("/gateway/v1/{endpoint_type}/", None, "/gateway", id="gateway-endpoint"),
    param("/tenant/v1/{endpoint_type}", "", "/tenant", id="builtin-empty-override"),
    param("/tenant/v1/{endpoint_type}", "/", "/tenant", id="builtin-root-override"),
    param("/gateway/v1/tenant/v1/{endpoint_type}", "/", "/gateway/v1/tenant", id="nested-gateway-root-override"),
    param("/tenant/v1/{endpoint_type}", "///", "/tenant", id="builtin-slashes-override"),
    param("/tenant/v1/evaluate", "/", "/tenant", id="custom-root-override"),
    param("/tenant/v1/evaluate", "/v1/evaluate", "/tenant", id="complete-custom-endpoint"),
    param("/tenant/v1/evaluate", "/tenant/v1/evaluate", "/tenant", id="full-custom-override"),
    param("/gateway/v1/tenant/v1/evaluate", "/v1/evaluate", "/gateway/v1/tenant", id="api-relative-nested-custom-override"),
    param("/tenant", "/v1/evaluate", "/tenant", id="custom-gateway-base"),
    param("/tenant/v1", "evaluate", "/tenant", id="custom-version-base"),
    param("/tenant", "/v1/team/v1/evaluate", "/tenant", id="versioned-custom-suffix-base"),
    param("/tenant/v1/team/v1/evaluate", "/v1/team/v1/evaluate", "/tenant", id="versioned-custom-suffix-complete"),
    param("/tenant", "/team/v1/evaluate", "/tenant/team", id="relative-nested-version-base"),
    param("/tenant/team/v1/evaluate", "/team/v1/evaluate", "/tenant/team", id="relative-nested-version-complete"),
    param("/tenant", "team/v1/evaluate", "/tenant/team", id="bare-relative-nested-version-base"),
    param("/tenant/v1/v1/{endpoint_type}", None, "/tenant/v1", id="literal-version-prefix-builtin"),
    param("/tenant/v1/v1/evaluate", "/v1/evaluate", "/tenant/v1", id="literal-version-prefix-relative"),
])  # fmt: skip
def test_typesafe_catalog_works_with_model_wait_modes(
    monkeypatch: pytest.MonkeyPatch,
    decision_probe_case: tuple[str, dict, dict],
    mode: str,
    base_path: str,
    custom_endpoint: str | None,
    prefix: str,
) -> None:
    endpoint_type, _, response = decision_probe_case
    client = _DecisionProbeClient([_FakeReadyRecord(orjson.dumps(response).decode())])
    monkeypatch.setattr(
        "aiperf.transports.aiohttp_client.AioHttpClient", lambda **kwargs: client
    )
    asyncio.run(
        readiness_probe.wait_for_endpoint(
            urls=["http://server" + base_path.format(endpoint_type=endpoint_type)],
            model_names=["served-model"],
            mode=cast(Any, mode),
            endpoint_type=endpoint_type,
            custom_endpoint=custom_endpoint,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )
    prefix = "http://server" + prefix
    if custom_endpoint and custom_endpoint.startswith("/v1/"):
        route = custom_endpoint.removeprefix("/v1/")
    else:
        route = (
            "evaluate"
            if base_path.endswith("/evaluate") or (custom_endpoint or "").lstrip("/")
            else endpoint_type
        )
    if base_path.endswith("/{endpoint_type}/"):
        route += "/"
    assert client.urls == [prefix + "/v1/models"] + (
        [prefix + "/v1/" + route] if mode == "both" else []
    )


@pytest.mark.parametrize("endpoint_type", ["decisions", "systemone"])
@pytest.mark.parametrize(
    "base_path,custom_endpoint,models_path,fallback_path",
    [
        param("", None, "/v1/models", "", id="origin"),
        param("/tenant/", None, "/tenant/v1/models", "/tenant/", id="service-base-slash"),
        param("/tenant/v1/", None, "/tenant/v1/models", "/tenant/v1/", id="explicit-api-root"),
        param("/tenant/v1/{endpoint_type}", None, "/tenant/v1/models", "/tenant", id="complete-builtin-route"),
        param("/tenant/v1/{endpoint_type}", "", "/tenant/v1/models", "/tenant", id="empty-override"),
        param("/gateway/v1/tenant/v1", "/v1", "/gateway/v1/tenant/v1/models", "/gateway/v1/tenant", id="nested-explicit-version-root"),
        param("/tenant", "/v1/team/v1/evaluate", "/tenant/v1/models", "/tenant", id="api-relative-base"),
        param("", "/v1/team/v1/evaluate", "/v1/models", "", id="api-relative-origin"),
        param("/gateway/tenant", "/v1/team/v1/evaluate", "/gateway/tenant/v1/models", "/gateway/tenant", id="api-relative-qualified-service-base"),
        param("/tenant/v1/team/v1/evaluate", "/v1/team/v1/evaluate", "/tenant/v1/models", "/tenant", id="api-relative-complete"),
        param("/tenant", "/team/v1/evaluate", "/tenant/team/v1/models", "/tenant/team", id="relative-version-base"),
        param("/tenant/team/v1/evaluate", "/team/v1/evaluate", "/tenant/team/v1/models", "/tenant/team", id="relative-version-complete"),
        param("/tenant", "team/v1/evaluate", "/tenant/team/v1/models", "/tenant/team", id="bare-relative-version-base"),
        param("/tenant/team/v1/evaluate", "/tenant/team/v1/evaluate", "/tenant/team/v1/models", "/tenant/team", id="full-route-override"),
        param("/tenant/v1/evaluate", "/tenant/v1/evaluate/", "/tenant/v1/models", "/tenant", id="custom-trailing-slash"),
        param("/tenant", "/evaluate", "/tenant/v1/models", "/tenant", id="unversioned-relative-base"),
        param("/tenant/evaluate", "/evaluate", "/tenant/v1/models", "/tenant", id="unversioned-relative-complete"),
        param("/gateway/v1/tenant", "/evaluate", "/gateway/v1/tenant/v1/models", "/gateway/v1/tenant", id="literal-version-prefix-unversioned-base"),
        param("/gateway/v1/tenant/evaluate", "/evaluate", "/gateway/v1/tenant/v1/models", "/gateway/v1/tenant", id="literal-version-prefix-unversioned-complete"),
        param("/tenant", "/v1/team/v1", "/tenant/v1/models", "/tenant", id="version-ending-custom-base"),
        param("/tenant/v1/team/v1", "/v1/team/v1", "/tenant/v1/models", "/tenant", id="version-ending-custom-complete"),
        param("/tenant/v1/v1/{endpoint_type}", None, "/tenant/v1/v1/models", "/tenant/v1", id="literal-version-prefix-builtin"),
        param("/tenant/v1/v1/evaluate", "/v1/evaluate", "/tenant/v1/v1/models", "/tenant/v1", id="literal-version-prefix-relative"),
    ],
)  # fmt: skip
def test_decision_catalog_paths(
    endpoint_type: str,
    base_path: str,
    custom_endpoint: str | None,
    models_path: str,
    fallback_path: str,
) -> None:
    base_path = base_path.format(endpoint_type=endpoint_type)
    assert readiness_probe._decision_catalog_paths(
        base_path, endpoint_type, custom_endpoint
    ) == (models_path, fallback_path)


@pytest.mark.parametrize("endpoint_type", ["decisions", "systemone"])
@pytest.mark.parametrize("mode", ["models", "both"])
@pytest.mark.parametrize("trailing_slash", ["", "/"])
@pytest.mark.parametrize(
    "path",
    [
        "/tenant/v1/team/v1",
        "/tenant/v1/team/v1/evaluate",
        "/gateway/v1/tenant/v1/evaluate",
        "/tenant/v1/v1/evaluate",
    ],
)
def test_ambiguous_complete_custom_catalog_requires_api_relative_override(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_type: str,
    mode: str,
    trailing_slash: str,
    path: str,
) -> None:
    client = _FakeMultiClient()
    monkeypatch.setattr(
        "aiperf.transports.aiohttp_client.AioHttpClient", lambda **kwargs: client
    )
    path += trailing_slash
    with pytest.raises(ValueError, match="service base.*API-relative"):
        asyncio.run(
            readiness_probe.wait_for_endpoint(
                urls=["http://server" + path],
                model_names=["served-model"],
                mode=mode,
                endpoint_type=endpoint_type,
                custom_endpoint=path,
                timeout_s=1.0,
                interval_s=0.1,
                headers={},
                signer=None,
            )
        )
    assert client.urls == []


@pytest.mark.parametrize("endpoint_type", ["decisions", "systemone"])
@pytest.mark.parametrize("base_path,custom_endpoint", [
    param("", "/tenant/v1/team/v1/evaluate", id="origin-qualified-custom"),
    param("/gateway", "tenant/v1/team/v1/evaluate", id="prefixed-relative-qualified-custom"),
])  # fmt: skip
def test_ambiguous_qualified_custom_catalog_rejected_before_http(
    endpoint_type: str, base_path: str, custom_endpoint: str
) -> None:
    client = _FakeMultiClient()
    with pytest.raises(ValueError, match="service base.*API-relative"):
        asyncio.run(
            readiness_probe._wait_models(
                client=cast(Any, client),
                url="http://server" + base_path,
                model_name="served-model",
                endpoint_type=endpoint_type,
                custom_endpoint=custom_endpoint,
                timeout_s=1.0,
                interval_s=0.1,
                headers={},
                signer=None,
            )
        )
    assert client.urls == []


@pytest.mark.parametrize("endpoint_type", ["decisions", "systemone"])
@pytest.mark.parametrize("mode", ["models", "both"])
@pytest.mark.parametrize("custom_endpoint", ["", "/", "///"])
@pytest.mark.parametrize(
    "base_path",
    [
        "/tenant/v1/team/v1/evaluate",
        "/tenant/v1/team/v1",
        "/v1/team/v1/evaluate",
    ],
)
def test_ambiguous_empty_override_catalog_rejected_before_http(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_type: str,
    mode: str,
    custom_endpoint: str,
    base_path: str,
) -> None:
    client = _FakeMultiClient()
    getter = AsyncMock(
        return_value=_FakeReadyRecord('{"data":[{"id":"served-model"}]}')
    )
    monkeypatch.setattr(client, "get_request", getter)
    monkeypatch.setattr(
        "aiperf.transports.aiohttp_client.AioHttpClient", lambda **kwargs: client
    )
    with pytest.raises(ValueError, match="service base.*API-relative"):
        asyncio.run(
            readiness_probe.wait_for_endpoint(
                urls=["http://server" + base_path],
                model_names=["served-model"],
                mode=mode,
                endpoint_type=endpoint_type,
                custom_endpoint=custom_endpoint,
                timeout_s=1.0,
                interval_s=0.1,
                headers={},
                signer=None,
            )
        )
    getter.assert_not_awaited()


@pytest.mark.parametrize("endpoint_type", ["decisions", "systemone"])
@pytest.mark.parametrize("custom_endpoint", ["", "/", "///"])
@pytest.mark.parametrize("base_path,prefix", [
    param("/tenant/v1/evaluate", "/tenant", id="single-version-custom"),
    param("/tenant/v1", "/tenant", id="single-version-root"),
    param("/tenant/v1/team/v1/decisions", "/tenant/v1/team", id="nested-decisions-builtin"),
    param("/tenant/v1/team/v1/systemone", "/tenant/v1/team", id="nested-systemone-builtin"),
])  # fmt: skip
def test_unambiguous_empty_override_catalog_keeps_known_boundary(
    endpoint_type: str, custom_endpoint: str, base_path: str, prefix: str
) -> None:
    assert readiness_probe._decision_catalog_paths(
        base_path, endpoint_type, custom_endpoint
    ) == (prefix + "/v1/models", prefix)


@pytest.mark.parametrize("full_custom_path", [False, True])
def test_decision_readiness_trailing_custom_endpoint_uses_single_route(
    monkeypatch: pytest.MonkeyPatch,
    decision_probe_case: tuple[str, dict, dict],
    full_custom_path: bool,
) -> None:
    endpoint_type, _, response = decision_probe_case
    client = _DecisionProbeClient([_FakeReadyRecord(orjson.dumps(response).decode())])
    monkeypatch.setattr(
        "aiperf.transports.aiohttp_client.AioHttpClient", lambda **kwargs: client
    )
    custom_endpoint = (
        f"/tenant/v1/{endpoint_type}/" if full_custom_path else f"/v1/{endpoint_type}/"
    )
    query = "?tenant=blue&prefix=%2Fraw/"
    asyncio.run(
        readiness_probe.wait_for_endpoint(
            urls=[f"http://server/tenant/v1/{endpoint_type}" + query],
            model_names=["served-model"],
            mode="both",
            endpoint_type=endpoint_type,
            custom_endpoint=custom_endpoint,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )
    assert client.urls == [
        "http://server/tenant/v1/models" + query,
        f"http://server/tenant/v1/{endpoint_type}" + query,
    ]


@pytest.mark.parametrize("endpoint_type", ["decisions", "systemone"])
@pytest.mark.parametrize("trailing_slash", ["", "/"])
def test_api_root_override_preserves_nested_version_base(
    endpoint_type: str, trailing_slash: str
) -> None:
    client = _FakeMultiClient()
    asyncio.run(
        readiness_probe._wait_models(
            client=cast(Any, client),
            url="http://server/gateway/v1/tenant/v1" + trailing_slash,
            model_name="served-model",
            endpoint_type=endpoint_type,
            custom_endpoint="/v1",
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )
    assert client.urls == ["http://server/gateway/v1/tenant/v1/models"]


@pytest.mark.parametrize("mode", ["models", "both"])
@pytest.mark.parametrize("base_path,custom_endpoint,prefix,fallback_path", [
    param("/v1/{endpoint_type}", None, "", "", id="complete-endpoint"),
    param("/tenant/v1/evaluate", "/", "/tenant", "/tenant", id="tenant-custom-route"),
    param("/gateway/v1/tenant/v1/evaluate", "/v1/evaluate", "/gateway/v1/tenant", "/gateway/v1/tenant", id="nested-api-relative-route"),
    param("/gateway/v1/tenant/v1", "/v1", "/gateway/v1/tenant", "/gateway/v1/tenant", id="nested-explicit-version-root"),
    param("/v1", None, "", "/v1", id="explicit-api-base"),
    param("/tenant/v1", None, "/tenant", "/tenant/v1", id="explicit-tenant-api-base"),
])  # fmt: skip
def test_decision_catalog_404_falls_back_to_service_base(
    monkeypatch: pytest.MonkeyPatch,
    decision_probe_case: tuple[str, dict, dict],
    mode: str,
    base_path: str,
    custom_endpoint: str | None,
    prefix: str,
    fallback_path: str,
) -> None:
    endpoint_type, _, response = decision_probe_case
    client = _DecisionProbeClient([_FakeReadyRecord(orjson.dumps(response).decode())])
    unavailable, live = _FakeReadyRecord(""), _FakeReadyRecord("")
    unavailable.status, live.status = 404, 204
    getter = AsyncMock(side_effect=[unavailable, live])
    monkeypatch.setattr(client, "get_request", getter)
    monkeypatch.setattr(
        "aiperf.transports.aiohttp_client.AioHttpClient", lambda **kwargs: client
    )
    endpoint_url = "http://server" + base_path.format(endpoint_type=endpoint_type)
    query = "?client=fixture"
    asyncio.run(
        readiness_probe.wait_for_endpoint(
            urls=[endpoint_url + query],
            model_names=["served-model"],
            mode=mode,
            endpoint_type=endpoint_type,
            custom_endpoint=custom_endpoint,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )
    assert [call.args[0] for call in getter.call_args_list] == [
        "http://server" + prefix + "/v1/models" + query,
        "http://server" + fallback_path + query,
    ]
    inference_url = endpoint_url + (
        "/" + endpoint_type
        if custom_endpoint is None and base_path.endswith("/v1")
        else ""
    )
    assert client.urls == ([inference_url + query] if mode == "both" else [])


@pytest.mark.parametrize("endpoint_type", ["decisions", "systemone"])
@pytest.mark.parametrize("base_path,custom_endpoint,service_path", [
    param("/gateway/v1/tenant", "/evaluate", "/gateway/v1/tenant", id="literal-version-base"),
    param("/gateway/v1/tenant/evaluate", "/evaluate", "/gateway/v1/tenant", id="literal-version-complete"),
    param("/tenant", "/v1/team/v1", "/tenant", id="version-ending-base"),
    param("/tenant/v1/team/v1", "/v1/team/v1", "/tenant", id="version-ending-complete"),
])  # fmt: skip
def test_custom_route_catalog_404_uses_derived_service_base(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_type: str,
    base_path: str,
    custom_endpoint: str,
    service_path: str,
) -> None:
    unavailable, live = _FakeReadyRecord(""), _FakeReadyRecord("")
    unavailable.status, live.status = 404, 204
    client = _FakeMultiClient()
    getter = AsyncMock(side_effect=[unavailable, live])
    monkeypatch.setattr(client, "get_request", getter)
    query = "?tag=first&tag=&tag=last&prefix=%2Fraw/"

    asyncio.run(
        readiness_probe._wait_models(
            client=cast(Any, client),
            url="http://server" + base_path + query,
            model_name="served-model",
            endpoint_type=endpoint_type,
            custom_endpoint=custom_endpoint,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )

    assert [call.args[0] for call in getter.call_args_list] == [
        "http://server" + service_path + "/v1/models" + query,
        "http://server" + service_path + query,
    ]


@pytest.mark.parametrize("complete_url,deadline_expired", [
    param(False, False, id="configured-service-base"),
    param(True, False, id="complete-inference-url"),
    param(True, True, id="expired-before-slash-alternate"),
])  # fmt: skip
def test_derived_service_prefix_404_tries_slash_with_same_catalog_deadline(
    monkeypatch: pytest.MonkeyPatch,
    decision_probe_case: tuple[str, dict, dict],
    complete_url: bool,
    deadline_expired: bool,
) -> None:
    endpoint_type, _, response = decision_probe_case
    client = _DecisionProbeClient([_FakeReadyRecord(orjson.dumps(response).decode())])
    query = "?tag=first&tag=&tag=last&prefix=%2Fraw/"
    requested: list[str] = []

    async def get_request(url: str, **kwargs: Any) -> _FakeReadyRecord:
        assert url not in requested, (
            "The slash alternate must precede another catalog poll"
        )
        requested.append(url)
        record = _FakeReadyRecord("")
        record.status = 204 if url == "http://server/tenant/" + query else 404
        return record

    monkeypatch.setattr(client, "get_request", get_request)
    monkeypatch.setattr(
        "aiperf.transports.aiohttp_client.AioHttpClient", lambda **kwargs: client
    )
    original_timeout = readiness_probe._models_timeout

    def check_timeout(**kwargs: Any) -> Any:
        if deadline_expired and kwargs["url"] == "http://server/tenant/" + query:
            raise TimeoutError("catalog deadline exhausted")
        return original_timeout(**kwargs)

    timeout_check = Mock(side_effect=check_timeout)
    monkeypatch.setattr(readiness_probe, "_models_timeout", timeout_check)
    path = "/tenant/evaluate/" if complete_url else "/tenant/"

    probe = readiness_probe.wait_for_endpoint(
        urls=["http://server" + path + query],
        model_names=["served-model"],
        mode="both",
        endpoint_type=endpoint_type,
        custom_endpoint="/evaluate/",
        timeout_s=1.0,
        interval_s=0.1,
        headers={},
        signer=None,
    )
    if deadline_expired:
        with pytest.raises(TimeoutError, match="catalog deadline exhausted"):
            asyncio.run(probe)
    else:
        asyncio.run(probe)

    assert requested == ["http://server/tenant/v1/models" + query] + (
        ["http://server/tenant" + query] if complete_url else []
    ) + ([] if deadline_expired else ["http://server/tenant/" + query])
    assert client.urls == (
        [] if deadline_expired else ["http://server/tenant/evaluate/" + query]
    )
    assert len({call.kwargs["deadline"] for call in timeout_check.call_args_list}) == 1


@pytest.mark.parametrize("status,allow_alternate,ready,requests", [
    param(404, False, False, 1, id="legacy-no-alternate"),
    param(404, True, True, 2, id="derived-prefix-not-found"),
    param(405, True, False, 1, id="method-not-allowed"),
    param(503, True, False, 1, id="unavailable"),
    param(204, True, True, 1, id="prefix-already-live"),
])  # fmt: skip
def test_service_prefix_slash_alternate_is_only_tried_after_404(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    allow_alternate: bool,
    ready: bool,
    requests: int,
) -> None:
    first, live = _FakeReadyRecord(""), _FakeReadyRecord("")
    first.status, live.status = status, 204
    getter = AsyncMock(side_effect=[first, live])
    client = _FakeMultiClient()
    monkeypatch.setattr(client, "get_request", getter)

    result = asyncio.run(
        readiness_probe._base_url_ready_after_models_404(
            client=cast(Any, client),
            url="http://server/tenant",
            trailing_slash_url="http://server/tenant/" if allow_alternate else None,
            model_name="served-model",
            deadline=readiness_probe.time.monotonic() + 1.0,
            timeout_s=1.0,
            request_timeout_base=1.0,
            attempt=1,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )

    assert result is ready
    assert getter.await_count == requests


@pytest.mark.parametrize("endpoint_type", ["decisions", "systemone"])
def test_origin_complete_url_does_not_probe_equivalent_slash_root(
    monkeypatch: pytest.MonkeyPatch, endpoint_type: str
) -> None:
    missing = _FakeReadyRecord("")
    missing.status = 404
    getter = AsyncMock(
        side_effect=[
            missing,
            missing,
            _FakeReadyRecord('{"data":[{"id":"served-model"}]}'),
        ]
    )
    client = _FakeMultiClient()
    monkeypatch.setattr(client, "get_request", getter)
    timeout_check = Mock(wraps=readiness_probe._models_timeout)
    monkeypatch.setattr(readiness_probe, "_models_timeout", timeout_check)

    asyncio.run(
        readiness_probe._wait_models(
            client=cast(Any, client),
            url="http://server/v1/" + endpoint_type,
            model_name="served-model",
            endpoint_type=endpoint_type,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )

    assert [call.args[0] for call in getter.call_args_list] == [
        "http://server/v1/models",
        "http://server",
        "http://server/v1/models",
    ]
    assert len({call.kwargs["deadline"] for call in timeout_check.call_args_list}) == 1


@pytest.mark.parametrize(
    "endpoint_type", ["decisions", "systemone", "chat", "completions"]
)
@pytest.mark.parametrize("status,read_error,expire", [
    param(200, True, False, id="incomplete-200-retries"),
    param(204, True, False, id="incomplete-204-retries"),
    param(200, True, True, id="incomplete-response-times-out"),
    param(204, False, False, id="complete-204-is-live"),
])  # fmt: skip
def test_catalog_liveness_read_error_gate_is_decision_only(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_type: str,
    status: int,
    read_error: bool,
    expire: bool,
) -> None:
    missing, first, live = (_FakeReadyRecord("") for _ in range(3))
    missing.status, first.status, live.status = 404, status, 204
    if read_error:
        first.error = ErrorDetails(type="ClientPayloadError", message="incomplete read")
    getter = AsyncMock(side_effect=[missing, first, missing, live])
    client = _FakeMultiClient()
    monkeypatch.setattr(client, "get_request", getter)
    url = "http://server/tenant/v1/" + endpoint_type
    original_timeout = readiness_probe._models_timeout

    def check_timeout(**kwargs: Any) -> Any:
        if expire and timeout_check.call_count == 3:
            assert kwargs["url"] == url
            raise TimeoutError("catalog deadline exhausted")
        return original_timeout(**kwargs)

    timeout_check = Mock(side_effect=check_timeout)
    monkeypatch.setattr(readiness_probe, "_models_timeout", timeout_check)
    probe = readiness_probe._wait_models(
        client=cast(Any, client),
        url=url,
        model_name="served-model",
        endpoint_type=endpoint_type,
        timeout_s=1.0,
        interval_s=0.1,
        headers={},
        signer=None,
    )
    decision = endpoint_type in ("decisions", "systemone")
    if decision and expire:
        with pytest.raises(TimeoutError, match="catalog deadline exhausted"):
            asyncio.run(probe)
    else:
        asyncio.run(probe)

    assert getter.await_count == (4 if decision and read_error and not expire else 2)
    assert "http://server/tenant/" not in [
        call.args[0] for call in getter.call_args_list
    ]


@pytest.mark.parametrize("status", [200, 503])
def test_decision_rejection_logs_fixed_validation_reason_without_body(
    caplog: pytest.LogCaptureFixture,
    decision_probe_case: tuple[str, dict, dict],
    status: int,
) -> None:
    endpoint_type, _, response = decision_probe_case
    private_name = "private-question-content"
    invalid = deepcopy(response)
    if endpoint_type == "systemone":
        invalid["answers"] = {private_name: response["answers"]["readiness"]}
    else:
        invalid["answers"][0]["name"] = private_name
    rejected = _FakeReadyRecord(orjson.dumps(invalid).decode())
    rejected.status = status
    client = _DecisionProbeClient(
        [rejected, _FakeReadyRecord(orjson.dumps(response).decode())]
    )
    caplog.set_level(logging.INFO, logger="aiperf.common.readiness_probe")

    asyncio.run(
        readiness_probe._wait_inference(
            client=cast(Any, client),
            url="http://server",
            model_name="served-model",
            endpoint_type=endpoint_type,
            custom_endpoint=None,
            timeout_s=1.0,
            interval_s=0.1,
            headers={},
            signer=None,
        )
    )

    reason = "expected one readiness predicate answer"
    assert (reason in caplog.text) is (status == 200)
    assert private_name not in caplog.text
    assert orjson.dumps(invalid).decode() not in caplog.text
