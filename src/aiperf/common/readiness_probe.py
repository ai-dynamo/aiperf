# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pre-flight endpoint readiness probe.

Probes every configured (URL, model) pair before benchmarking starts. Three
probe strategies, selected via ``endpoint.wait_for_model_mode``:

- ``inference`` (default) — POST a minimal endpoint-specific inference request to the
  configured endpoint. Strongest signal: proves the full serving stack
  (frontend, scheduler, worker, forward pass) is live. Any HTTP status
  below 500 counts as ready — 4xx surfaces the same way on the first real
  benchmark request and doesn't warrant hanging the probe. Exception: a
  401/403 from a *signed* request (a request signer is configured) fails
  fast instead, since that almost always means the signature itself is
  misconfigured rather than something the benchmark run would surface on
  its own. Decision endpoints instead require HTTP 200 with a valid answer
  to their text-only predicate probe.
- ``models`` — GET ``{url}/v1/models`` and verify the model id appears in
  ``data[].id`` or TypeSafe's ``models[].name``. Cheap, no tokens consumed. Falls back to a plain GET on the
  base URL if ``/v1/models`` returns 404 so servers without a model list
  still pass when they're responsive. Note: some frontends (including
  Dynamo) can return 200 from ``/v1/models`` before the backend workers
  are actually able to serve — ``inference`` is the more trustworthy
  signal there.
- ``both`` — run ``models`` first on each URL, then ``inference``.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit, urlunsplit

import aiohttp
import orjson

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.endpoint_auth import no_redirect_kwargs, sign_request
from aiperf.common.finite import is_finite_value
from aiperf.common.url_paths import join_endpoint_path

if TYPE_CHECKING:
    from aiperf.auth.base_signer import RequestSignerProtocol
    from aiperf.transports.aiohttp_client import AioHttpClient

_logger = AIPerfLogger(__name__)

# "Lo" — the first message ever sent over a network. On Oct 29, 1969, UCLA
# tried to transmit "login" over the ARPANET but the system crashed after
# two characters. A one-byte prompt keeps token cost and KV-cache impact
# minimal on paid / metered backends.
_READINESS_PROMPT = "Lo"

_CANNED_PAYLOADS: dict[str, dict] = {
    "chat": {
        "messages": [{"role": "user", "content": _READINESS_PROMPT}],
        "max_tokens": 1,
    },
    "messages": {
        # Anthropic Messages API: same message array as chat, but max_tokens
        # is required (the API rejects requests without it).
        "messages": [{"role": "user", "content": _READINESS_PROMPT}],
        "max_tokens": 1,
    },
    "completions": {
        "prompt": _READINESS_PROMPT,
        "max_tokens": 1,
    },
    "embeddings": {
        "input": _READINESS_PROMPT,
    },
    "decisions": {
        "input": _READINESS_PROMPT,
        "questions": [
            {
                "name": "readiness",
                "type": "predicate",
                "instructions": "Does the input contain text?",
            }
        ],
    },
    "systemone": {
        "state": _READINESS_PROMPT,
        "questions": {
            "readiness": {
                "type": "noul",
                "instructions": "Does the input contain text?",
            }
        },
    },
}

_DEFAULT_PATHS: dict[str, str] = {
    "chat": "/v1/chat/completions",
    "messages": "/v1/messages",
    "completions": "/v1/completions",
    "embeddings": "/v1/embeddings",
    "decisions": "/v1/decisions",
    "systemone": "/v1/systemone",
}

# Floor on per-request HTTP timeout. Retry interval can be small for tests
# but network round trips need breathing room.
_MIN_REQUEST_TIMEOUT_S = 5.0

ReadyCheckMode = Literal["models", "inference", "both"]


def _model_in_payload(
    payload_text: str, model_name: str, *, reject_error: bool = False
) -> bool:
    """Recognize OpenAI `data[].id` and TypeSafe `models[].name` catalogs."""
    try:
        payload = orjson.loads(payload_text)
    except (orjson.JSONDecodeError, ValueError):
        return False
    if not isinstance(payload, dict) or (
        reject_error and payload.get("error") is not None
    ):
        return False
    return any(
        isinstance(entries := payload.get(key), list)
        and any(
            isinstance(entry, dict) and entry.get(field) == model_name
            for entry in entries
        )
        for key, field in (("data", "id"), ("models", "name"))
        if key == "data" or payload.get("error") is None
    )


def _decision_probe_ready(record: Any, endpoint_type: str) -> bool:
    if record.status != 200 or record.error is not None or len(record.responses) != 1:
        return False
    text = getattr(record.responses[0], "text", None)
    if not isinstance(text, str):
        return False
    try:
        payload = orjson.loads(text)
    except (ValueError, TypeError):
        return False
    if (
        not isinstance(payload, dict)
        or payload.get("error") is not None
        or not isinstance(payload.get("model"), str)
        or not payload["model"]
    ):
        return False
    answers = payload.get("answers")
    if endpoint_type == "systemone":
        if not isinstance(answers, dict) or answers.keys() != {"readiness"}:
            return False
        answer, kind, field = answers["readiness"], "noul", "noul"
    else:
        if not isinstance(answers, list) or len(answers) != 1:
            return False
        answer, kind, field = answers[0], "predicate", "probability"
        if not isinstance(answer, dict) or answer.get("name") != "readiness":
            return False
    if not isinstance(answer, dict) or answer.get("type") != kind:
        return False
    probability = answer.get(field)
    return (
        type(probability) in (int, float)
        and is_finite_value(probability)
        and 0 <= probability <= 1
    )


def _models_timeout(
    *,
    deadline: float,
    request_timeout_base: float,
    timeout_s: float,
    model_name: str,
    url: str,
    checked_attempts: int,
) -> aiohttp.ClientTimeout:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(
            f"Timed out after {timeout_s:.1f}s waiting for model "
            f"'{model_name}' to become ready at {url} "
            f"(checked {checked_attempts} time(s))"
        )
    return aiohttp.ClientTimeout(total=min(request_timeout_base, remaining))


def _inference_timeout(
    *,
    deadline: float,
    request_timeout_base: float,
    timeout_s: float,
    request_url: str,
    model_name: str,
    checked_attempts: int,
) -> aiohttp.ClientTimeout:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(
            f"Timed out after {timeout_s:.1f}s probing {request_url} "
            f"with model '{model_name}' (checked {checked_attempts} time(s))"
        )
    return aiohttp.ClientTimeout(total=min(request_timeout_base, remaining))


async def _sleep_until_next_attempt(*, deadline: float, interval_s: float) -> None:
    sleep_for = min(interval_s, max(0.0, deadline - time.monotonic()))
    await asyncio.sleep(sleep_for)


def _response_status_and_error(record: Any) -> tuple[int | str, str]:
    status_repr = record.status if record.status is not None else "connection error"
    error_repr = record.error.message if record.error else ""
    return status_repr, error_repr


def _raise_if_signed_auth_rejected(
    *,
    status: int | None,
    signer: RequestSignerProtocol | None,
    request_url: str,
    detail: str = "",
) -> None:
    """Fail fast when a *signed* probe request is rejected as unauthorized.

    A 401/403 on an unsigned request is expected to surface the same way on
    the first real benchmark request, so it's left to retry/timeout like any
    other probe failure. When a ``signer`` (e.g. SigV4) is configured, none of
    the plausible causes are fixed by retrying, so preflight stops here rather
    than spinning until ``timeout_s``.

    The cause is offered, not asserted. A valid signature still draws 401/403
    from an IAM policy denial, a WAF rule, or a path the endpoint does not
    route -- and API Gateway, whose ``execute-api`` is this feature's headline
    target, answers an unrouted path with 403 ``Missing Authentication Token``.
    """
    if signer is None or status not in (401, 403):
        return
    if "missing authentication token" in detail.lower():
        cause = (
            "API Gateway returns this for a path it does not route, so the URL "
            "is the likely problem rather than the signature: check the "
            "endpoint path against the deployed route."
        )
    else:
        cause = (
            "This may mean the signed request's credentials, region, or service "
            "are misconfigured (check --aws-region / --aws-service and your AWS "
            "credentials). An IAM policy denial, a WAF rule, or a path the "
            "endpoint does not route all return 401/403 on a perfectly valid "
            "signature too."
        )
    raise RuntimeError(
        f"Readiness probe to {request_url} was rejected with status {status} "
        f"despite a request signer being configured. {cause} Retrying will not "
        f"fix any of these, so preflight stops here."
    )


def _models_response_ready(
    *,
    record: Any,
    model_name: str,
    url: str,
    models_url: str,
    attempt: int,
    interval_s: float,
    reject_error: bool = False,
) -> bool:
    body = record.responses[0].text if hasattr(record.responses[0], "text") else ""
    if _model_in_payload(body, model_name, reject_error=reject_error):
        _logger.info(f"Model '{model_name}' ready at {url} after {attempt} attempt(s)")
        return True
    _logger.info(
        f"Model '{model_name}' not yet in {models_url} (attempt {attempt}), "
        f"retrying in {interval_s}s"
    )
    return False


async def _base_url_ready_after_models_404(
    *,
    client: AioHttpClient,
    url: str,
    model_name: str,
    deadline: float,
    timeout_s: float,
    request_timeout_base: float,
    attempt: int,
    interval_s: float,
    headers: dict[str, str],
    signer: RequestSignerProtocol | None,
    trailing_slash_url: str | None = None,
    require_error_free: bool = False,
) -> bool:
    candidates = (url, trailing_slash_url) if trailing_slash_url is not None else (url,)
    for candidate_url in candidates:
        fallback_timeout = _models_timeout(
            deadline=deadline,
            request_timeout_base=request_timeout_base,
            timeout_s=timeout_s,
            model_name=model_name,
            url=candidate_url,
            checked_attempts=attempt,
        )
        fallback_url, fallback_headers, _ = await sign_request(
            signer, method="GET", url=candidate_url, headers=headers
        )
        fallback = await client.get_request(
            fallback_url,
            headers=fallback_headers,
            timeout=fallback_timeout,
            **no_redirect_kwargs(signer),
        )
        if (
            fallback.status is not None
            and 200 <= fallback.status < 300
            and (not require_error_free or fallback.error is None)
        ):
            _logger.info(
                f"/v1/models not available at {candidate_url}; base URL responded "
                f"{fallback.status} — accepting as ready"
            )
            return True
        _raise_if_signed_auth_rejected(
            status=fallback.status,
            signer=signer,
            request_url=candidate_url,
            detail=_response_status_and_error(fallback)[1],
        )
        if fallback.status != 404:
            break
    _logger.info(
        f"/v1/models returned 404 and base URL returned "
        f"{fallback.status or 'error'} at {candidate_url} (attempt {attempt}), "
        f"retrying in {interval_s}s"
    )
    return False


def _build_inference_probe_request(
    *,
    url: str,
    model_name: str,
    endpoint_type: str,
    custom_endpoint: str | None,
) -> tuple[str, bytes]:
    parsed = urlsplit(url)
    endpoint_path = _DEFAULT_PATHS.get(endpoint_type)
    payload_template = _CANNED_PAYLOADS.get(endpoint_type)
    if endpoint_path is None or payload_template is None:
        _logger.warning(
            f"Inference readiness probe has no dedicated request template for "
            f"endpoint type '{endpoint_type}'; using the chat-compatible "
            f"fallback. This checks server liveness but may not prove model "
            f"readiness for that endpoint type."
        )

    if endpoint_type in ("decisions", "systemone"):
        sub_path = custom_endpoint if custom_endpoint is not None else endpoint_path
        request_path = join_endpoint_path(
            parsed.path, sub_path, allow_trailing_slash_overlap=True
        )
    elif custom_endpoint:
        request_path = parsed.path.rstrip("/") + "/" + custom_endpoint.lstrip("/")
    elif parsed.path and parsed.path != "/":
        request_path = parsed.path.rstrip("/")
    else:
        request_path = endpoint_path or _DEFAULT_PATHS["chat"]

    payload = dict(payload_template or _CANNED_PAYLOADS["chat"])
    payload["model"] = model_name
    return urlunsplit(parsed._replace(path=request_path)), orjson.dumps(payload)


def _decision_catalog_paths(
    base_path: str, endpoint_type: str, custom_endpoint: str | None
) -> tuple[str, str]:
    """Return model-catalog and fallback-liveness paths for decision routes.

    ``None`` selects the built-in route; empty or slash-only overrides keep the
    base path. API-relative ``v1/...`` overrides own their entire suffix,
    including nested version segments. Unversioned endpoints identify the
    service base by their suffix; unambiguous versioned endpoints and slash-only
    overrides use the final ``/v1`` boundary. Thus a relative route and its complete URL
    share a catalog without treating literal service-prefix segments as APIs.
    Configured API roots retain their fallback path only when a route is appended.
    """
    normalized_base = base_path.rstrip("/")
    endpoint_path = (
        _DEFAULT_PATHS[endpoint_type] if custom_endpoint is None else custom_endpoint
    ).strip("/")
    if (
        not endpoint_path.startswith("v1/") and endpoint_path.split("/").count("v1") > 1
    ) or (
        not endpoint_path
        and normalized_base.split("/").count("v1") > 1
        and not normalized_base.endswith(
            (_DEFAULT_PATHS["decisions"], _DEFAULT_PATHS["systemone"])
        )
    ):
        raise ValueError(
            "Ambiguous model-catalog service boundary for an inference route "
            "with multiple /v1 segments; set --url to the service base and --custom-endpoint "
            "to an API-relative /v1/... path"
        )
    inference_path = join_endpoint_path(
        normalized_base, endpoint_path, allow_trailing_slash_overlap=True
    ).rstrip("/")
    if endpoint_path and "v1" not in endpoint_path.split("/"):
        prefix = inference_path.removesuffix("/" + endpoint_path).removesuffix("/v1")
    elif endpoint_path.startswith("v1/"):
        prefix = inference_path.removesuffix("/" + endpoint_path)
    elif inference_path.endswith("/v1"):
        prefix = inference_path.removesuffix("/v1")
    elif "/v1/" in inference_path:
        prefix = inference_path.rsplit("/v1/", 1)[0]
    else:
        prefix = inference_path
    appended = inference_path != normalized_base
    fallback_path = (
        base_path
        if appended and normalized_base in (prefix, prefix + "/v1")
        else prefix
    )
    # The inferred service prefix may itself end in a literal "v1".
    return prefix + "/v1/models", fallback_path


async def _wait_models(
    *,
    client: AioHttpClient,
    url: str,
    model_name: str,
    timeout_s: float,
    interval_s: float,
    headers: dict[str, str],
    signer: RequestSignerProtocol | None,
    endpoint_type: str | None = None,
    custom_endpoint: str | None = None,
) -> None:
    """Poll ``{url}/v1/models`` until the OpenAI or TypeSafe catalog lists the model.

    Falls back to a single GET on the base URL if ``/v1/models`` returns 404
    on any attempt — so servers that don't expose a model list still pass
    when they respond at all. When a ``signer`` is configured and either
    probe is rejected with 401/403, raises immediately instead of retrying
    to the timeout — see ``_raise_if_signed_auth_rejected``.
    """
    deadline = time.monotonic() + timeout_s
    parsed = urlsplit(url)
    base_path = parsed.path.rstrip("/")
    fallback_url = url
    trailing_slash_url = None
    if endpoint_type in ("decisions", "systemone"):
        models_path, fallback_path = _decision_catalog_paths(
            parsed.path, endpoint_type, custom_endpoint
        )
        fallback_url = urlunsplit(parsed._replace(path=fallback_path))
        if (
            fallback_path
            and fallback_path != parsed.path
            and not fallback_path.endswith("/")
        ):
            trailing_slash_url = urlunsplit(parsed._replace(path=fallback_path + "/"))
    else:
        models_path = base_path + "/v1/models"
    models_url = urlunsplit(parsed._replace(path=models_path))
    request_timeout_base = max(interval_s, _MIN_REQUEST_TIMEOUT_S)
    attempt = 0

    while True:
        attempt += 1
        request_timeout = _models_timeout(
            deadline=deadline,
            request_timeout_base=request_timeout_base,
            timeout_s=timeout_s,
            model_name=model_name,
            url=url,
            checked_attempts=attempt - 1,
        )
        # Signed per attempt: a SigV4 signature is only valid inside a
        # five-minute skew window, which readiness polling routinely outlives.
        signed_url, signed_headers, _ = await sign_request(
            signer, method="GET", url=models_url, headers=headers
        )
        record = await client.get_request(
            signed_url,
            headers=signed_headers,
            timeout=request_timeout,
            **no_redirect_kwargs(signer),
        )

        if record.status == 200 and record.responses:
            if _models_response_ready(
                record=record,
                model_name=model_name,
                url=url,
                models_url=models_url,
                attempt=attempt,
                interval_s=interval_s,
                reject_error=endpoint_type in ("decisions", "systemone"),
            ):
                return
        elif record.status == 404:
            if await _base_url_ready_after_models_404(
                client=client,
                url=fallback_url,
                model_name=model_name,
                deadline=deadline,
                timeout_s=timeout_s,
                request_timeout_base=request_timeout_base,
                attempt=attempt,
                interval_s=interval_s,
                headers=headers,
                signer=signer,
                trailing_slash_url=trailing_slash_url,
                require_error_free=endpoint_type in ("decisions", "systemone"),
            ):
                return
        else:
            _raise_if_signed_auth_rejected(
                status=record.status,
                signer=signer,
                request_url=models_url,
                detail=_response_status_and_error(record)[1],
            )
            status_repr, error_repr = _response_status_and_error(record)
            _logger.info(
                f"Probe to {models_url} returned {status_repr} "
                f"{('(' + error_repr + ') ') if error_repr else ''}"
                f"(attempt {attempt}), retrying in {interval_s}s"
            )

        await _sleep_until_next_attempt(deadline=deadline, interval_s=interval_s)


async def _wait_inference(
    *,
    client: AioHttpClient,
    url: str,
    model_name: str,
    endpoint_type: str,
    custom_endpoint: str | None,
    timeout_s: float,
    interval_s: float,
    headers: dict[str, str],
    signer: RequestSignerProtocol | None,
) -> None:
    """POST a canned inference request to the endpoint until it works.

    Any response with ``status < 500`` counts as ready — 4xx means the
    server is live but our payload was rejected (bad auth / bad model /
    bad path), which surfaces the same way on the first real benchmark
    request. Only 5xx and connection errors trigger retries.

    Exception: when a ``signer`` is configured (e.g. SigV4) and the response
    is 401/403, this raises immediately instead of counting it as ready or
    retrying — a rejected *signed* request almost always means the
    signature itself is wrong (credentials/region/service), which no amount
    of retrying will fix. Unsigned 401/403 keeps the documented behavior
    above. Decision endpoints require HTTP 200 and the expected predicate/noul
    answer; rejected requests and malformed success bodies are retried.
    """
    request_url, body = _build_inference_probe_request(
        url=url,
        model_name=model_name,
        endpoint_type=endpoint_type,
        custom_endpoint=custom_endpoint,
    )
    # Inference requests need more breathing room than a trivial models GET:
    # model load can push even a 1-token forward pass into the seconds range
    # on first request. Floor higher than the models probe.
    request_timeout_base = max(interval_s, 30.0)
    deadline = time.monotonic() + timeout_s
    attempt = 0

    request_headers = {"Content-Type": "application/json", **headers}
    is_decision = endpoint_type in ("decisions", "systemone")
    redirect_kwargs = (
        {"allow_redirects": False} if is_decision else no_redirect_kwargs(signer)
    )

    while True:
        attempt += 1
        request_timeout = _inference_timeout(
            deadline=deadline,
            request_timeout_base=request_timeout_base,
            timeout_s=timeout_s,
            request_url=request_url,
            model_name=model_name,
            checked_attempts=attempt - 1,
        )
        # Signed per attempt (see _wait_models): the signature covers the
        # exact body bytes, so sign after the payload is built.
        signed_url, signed_headers, signed_body = await sign_request(
            signer,
            method="POST",
            url=request_url,
            headers=request_headers,
            body=body,
        )
        record = await client.post_request(
            signed_url,
            payload=signed_body,
            headers=signed_headers,
            timeout=request_timeout,
            **redirect_kwargs,
        )

        status = record.status
        _raise_if_signed_auth_rejected(
            status=status,
            signer=signer,
            request_url=request_url,
            detail=_response_status_and_error(record)[1],
        )
        ready = (
            _decision_probe_ready(record, endpoint_type)
            if is_decision
            else status is not None and status < 500
        )
        if ready:
            _logger.info(
                f"Inference probe ready at {request_url} "
                f"(status={status}, attempt {attempt})"
            )
            return

        status_repr, error_repr = _response_status_and_error(record)
        if is_decision and status == 200:
            error_repr = "expected one readiness predicate answer"
        _logger.info(
            f"Inference probe to {request_url} returned {status_repr} "
            f"{('(' + error_repr + ') ') if error_repr else ''}"
            f"(attempt {attempt}), retrying in {interval_s}s"
        )

        await _sleep_until_next_attempt(deadline=deadline, interval_s=interval_s)


async def wait_for_endpoint(
    *,
    urls: list[str],
    model_names: list[str],
    mode: ReadyCheckMode,
    endpoint_type: str,
    custom_endpoint: str | None,
    timeout_s: float,
    interval_s: float,
    headers: dict[str, str],
    signer: RequestSignerProtocol | None = None,
) -> None:
    """Block until every configured (URL, model) pair passes the probe.

    URLs and models are checked sequentially so log output stays legible at
    typical fleet sizes (1-4 URLs, 1-2 models). The caller's ``timeout_s``
    is applied separately to each catalog or inference check. The worst-case
    total wall-clock is roughly ``timeout_s * len(urls) * len(models)``,
    doubled in ``both`` mode — pick a generous value.
    """
    # Imported lazily to avoid a circular import: aiperf.common is imported
    # before aiperf.transports, and AioHttpClient pulls in a mixin that
    # back-imports from aiperf.transports.aiohttp_client.
    from aiperf.transports.aiohttp_client import AioHttpClient

    if mode in ("models", "both") and not model_names:
        raise ValueError(
            f"wait-for-model mode={mode!r} requires at least one model name"
        )
    if not urls:
        return

    _logger.info(
        f"Waiting for endpoint readiness (mode={mode}, timeout={timeout_s}s, "
        f"interval={interval_s}s) across {len(urls)} URL(s) x "
        f"{len(model_names)} model(s)"
    )

    client = AioHttpClient(timeout=max(interval_s, _MIN_REQUEST_TIMEOUT_S))
    try:
        for url in urls:
            if mode in ("models", "both"):
                for model_name in model_names:
                    await _wait_models(
                        client=client,
                        url=url,
                        model_name=model_name,
                        timeout_s=timeout_s,
                        interval_s=interval_s,
                        headers=headers,
                        signer=signer,
                        endpoint_type=endpoint_type,
                        custom_endpoint=custom_endpoint,
                    )
            if mode in ("inference", "both"):
                # Probe every configured model. In a multi-model deployment
                # (e.g. --model foo,bar with round_robin selection), `foo`
                # being ready tells us nothing about `bar` — different
                # weights, possibly on different workers. Fall back to
                # ["default"] when model_names is empty, which the
                # validator above permits only in pure inference mode.
                probe_models = model_names if model_names else ["default"]
                for probe_model in probe_models:
                    await _wait_inference(
                        client=client,
                        url=url,
                        model_name=probe_model,
                        endpoint_type=endpoint_type,
                        custom_endpoint=custom_endpoint,
                        timeout_s=timeout_s,
                        interval_s=interval_s,
                        headers=headers,
                        signer=signer,
                    )
    finally:
        await client.close()
