# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIPERF_HTTP_RATE_LIMIT_*: a request that gets HTTP 429 is sent again, as an OpenAI SDK client does.

TTFT and latency must keep describing the attempt that answered; the retries show up only in
``rate_limit_retries`` and ``rate_limit_backoff_ns``.
"""

from __future__ import annotations

import math
from unittest.mock import AsyncMock, MagicMock, patch

import orjson
import pytest

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import (
    CreditPhase,
    ModelSelectionStrategy,
    RequestContentType,
)
from aiperf.common.environment import Environment
from aiperf.common.models import ErrorDetails
from aiperf.common.models.dataset_models import Text, Turn
from aiperf.common.models.model_endpoint_info import (
    EndpointInfo,
    ModelEndpointInfo,
    ModelInfo,
    ModelListInfo,
)
from aiperf.common.models.record_models import RequestInfo, RequestRecord
from aiperf.plugin.enums import EndpointType, TransportType
from aiperf.workers.inference_client import InferenceClient


@pytest.fixture
def model_endpoint() -> ModelEndpointInfo:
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


def _client(
    model_endpoint: ModelEndpointInfo,
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_retries: int,
    formatted: dict | None = None,
) -> InferenceClient:
    monkeypatch.setattr(Environment.HTTP, "RATE_LIMIT_MAX_RETRIES", max_retries)
    transport_entry = MagicMock()
    transport_entry.name = TransportType.HTTP.value
    transport_entry.metadata = {"url_schemes": ["http", "https"]}
    endpoint = MagicMock()
    endpoint.get_endpoint_headers.return_value = {}
    endpoint.get_endpoint_params.return_value = {}
    endpoint.format_payload.return_value = formatted or {}

    def get_class(protocol, name):
        if protocol == "endpoint":
            return lambda **kwargs: endpoint
        if protocol == "transport":
            return lambda **kwargs: MagicMock()
        raise ValueError(f"Unknown protocol: {protocol}")

    with (
        patch(
            "aiperf.workers.inference_client.plugins.get_class",
            side_effect=get_class,
        ),
        patch(
            "aiperf.workers.inference_client.plugins.list_entries",
            return_value=[transport_entry],
        ),
    ):
        return InferenceClient(
            model_endpoint=model_endpoint, service_id="test-service-id"
        )


def _request_info(
    model_endpoint: ModelEndpointInfo, *, cancel_after_ns: int | None = None
) -> RequestInfo:
    return RequestInfo(
        model_endpoint=model_endpoint,
        turns=[],
        turn_index=0,
        credit_num=1,
        credit_phase=CreditPhase.PROFILING,
        x_request_id="rid",
        x_correlation_id="cid",
        conversation_id="conv",
        payload_bytes=orjson.dumps({"model": "test-model", "prompt": "hi"}),
        cancel_after_ns=cancel_after_ns,
        drop_perf_ns=1,
    )


def _rate_limited(
    start_perf_ns: int, retry_after: float | None = None
) -> RequestRecord:
    record = RequestRecord(
        start_perf_ns=start_perf_ns,
        end_perf_ns=start_perf_ns + 1_000,
        status=429,
        error=ErrorDetails(code=429, type="Too Many Requests", message="overloaded"),
    )
    record._retry_after_s = retry_after
    return record


def _served(start_perf_ns: int) -> RequestRecord:
    return RequestRecord(
        start_perf_ns=start_perf_ns, end_perf_ns=start_perf_ns + 5_000, status=200
    )


async def _send(
    client: InferenceClient,
    info: RequestInfo,
    records: list[RequestRecord],
    *,
    jitter: float = 0.0,
    **kwargs,
) -> tuple[RequestRecord, list[float]]:
    """Send ``info`` through a transport that answers ``records`` in order; return the record and sleeps."""
    client.transport.send_request = AsyncMock(side_effect=records)
    sleep = AsyncMock()
    with (
        patch("aiperf.workers.inference_client.asyncio.sleep", sleep),
        patch("aiperf.workers.inference_client.random.random", return_value=jitter),
    ):
        record = await client.send_request(info, **kwargs)
    return record, [call.args[0] for call in sleep.await_args_list]


@pytest.mark.asyncio
async def test_off_by_default_records_the_429(model_endpoint, monkeypatch):
    client = _client(model_endpoint, monkeypatch, max_retries=0)

    record, sleeps = await _send(
        client, _request_info(model_endpoint), [_rate_limited(10)]
    )

    assert client.transport.send_request.await_count == 1
    assert record.error.code == 429
    assert sleeps == []
    assert record.rate_limit_retries is None
    assert record.rate_limit_backoff_ns is None


@pytest.mark.asyncio
async def test_served_after_retries_keeps_the_answering_attempts_timing(
    model_endpoint, monkeypatch
):
    client = _client(model_endpoint, monkeypatch, max_retries=2)
    served = _served(3_000_000)

    record, sleeps = await _send(
        client,
        _request_info(model_endpoint),
        [_rate_limited(10), _rate_limited(2_000_000), served],
    )

    assert record.error is None
    assert sleeps == [0.5, 1.0]
    assert record.start_perf_ns == served.start_perf_ns
    assert record.rate_limit_retries == 2
    assert record.rate_limit_backoff_ns == int(1.5 * NANOS_PER_SECOND)
    # Credit drop latency measures dispatch, so it stays on the first attempt.
    assert record.credit_drop_latency == 10 - 1


@pytest.mark.asyncio
async def test_still_rate_limited_after_the_last_retry_is_a_429_error(
    model_endpoint, monkeypatch
):
    client = _client(model_endpoint, monkeypatch, max_retries=2)

    record, sleeps = await _send(
        client, _request_info(model_endpoint), [_rate_limited(t) for t in (10, 20, 30)]
    )

    assert client.transport.send_request.await_count == 3
    assert record.error.code == 429
    assert record.rate_limit_retries == 2
    assert len(sleeps) == 2


@pytest.mark.asyncio
async def test_served_on_the_first_attempt_reports_zero_retries(
    model_endpoint, monkeypatch
):
    client = _client(model_endpoint, monkeypatch, max_retries=2)

    record, sleeps = await _send(client, _request_info(model_endpoint), [_served(10)])

    assert sleeps == []
    assert (record.rate_limit_retries, record.rate_limit_backoff_ns) == (0, 0)


@pytest.mark.asyncio
async def test_other_errors_are_not_retried(model_endpoint, monkeypatch):
    client = _client(model_endpoint, monkeypatch, max_retries=3)
    failed = RequestRecord(
        start_perf_ns=10, status=503, error=ErrorDetails(code=503, message="down")
    )

    record, sleeps = await _send(client, _request_info(model_endpoint), [failed])

    assert client.transport.send_request.await_count == 1
    assert record.error.code == 503
    assert sleeps == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry_after", "expected_sleeps"),
    [
        (3.0, [3.0]),  # server-directed delay is honored
        (120.0, [120.0]),  # at the limit
        (0.0, [0.5]),  # not a positive delay: backoff
        (-4.0, [0.5]),  # HTTP date in the past: backoff
    ],
)
async def test_retry_after_within_the_limit_is_honored(
    model_endpoint, monkeypatch, retry_after, expected_sleeps
):
    client = _client(model_endpoint, monkeypatch, max_retries=1)

    _, sleeps = await _send(
        client,
        _request_info(model_endpoint),
        [_rate_limited(10, retry_after), _served(20)],
    )

    assert sleeps == expected_sleeps


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_after", [120.5, math.inf, math.nan])
async def test_retry_after_past_the_limit_records_the_429(
    model_endpoint, monkeypatch, retry_after
):
    client = _client(model_endpoint, monkeypatch, max_retries=3)

    record, sleeps = await _send(
        client, _request_info(model_endpoint), [_rate_limited(10, retry_after)]
    )

    assert client.transport.send_request.await_count == 1
    assert record.error.code == 429
    assert sleeps == []
    assert record.rate_limit_retries == 0


@pytest.mark.asyncio
async def test_backoff_doubles_up_to_the_cap_with_jitter_taken_off(
    model_endpoint, monkeypatch
):
    client = _client(model_endpoint, monkeypatch, max_retries=6)

    _, sleeps = await _send(
        client,
        _request_info(model_endpoint),
        [_rate_limited(t) for t in range(6)] + [_served(99)],
        jitter=1.0,
    )

    # 0.5 x 2^n capped at 8 s, each reduced by the full 25% jitter.
    assert sleeps == [0.375, 0.75, 1.5, 3.0, 6.0, 6.0]


@pytest.mark.asyncio
async def test_transport_start_callback_fires_for_the_first_attempt_only(
    model_endpoint, monkeypatch
):
    client = _client(model_endpoint, monkeypatch, max_retries=1)
    on_start, on_eof = MagicMock(), MagicMock()

    await _send(
        client,
        _request_info(model_endpoint),
        [_rate_limited(10), _served(20)],
        transport_start_callback=on_start,
        transport_eof_callback=on_eof,
    )

    first, retry = client.transport.send_request.await_args_list
    assert first.kwargs["transport_start_callback"] is on_start
    assert "transport_start_callback" not in retry.kwargs
    assert retry.kwargs["transport_eof_callback"] is on_eof


@pytest.mark.asyncio
async def test_retries_share_the_cancel_after_budget(model_endpoint, monkeypatch):
    client = _client(model_endpoint, monkeypatch, max_retries=2)
    client.transport.send_request = AsyncMock(
        side_effect=[
            _rate_limited(10, retry_after=4.0),
            _rate_limited(10, retry_after=7.0),
        ]
    )
    clock = [10]

    async def sleep(seconds: float) -> None:
        clock[0] += int(seconds * NANOS_PER_SECOND)

    budget_ns = 10 * NANOS_PER_SECOND
    with (
        patch("aiperf.workers.inference_client.asyncio.sleep", side_effect=sleep),
        patch(
            "aiperf.workers.inference_client.time.perf_counter_ns",
            side_effect=lambda: clock[0],
        ),
    ):
        record = await client.send_request(
            _request_info(model_endpoint, cancel_after_ns=budget_ns)
        )

    # The first retry fits (4 s of a 10 s budget) and gets the 6 s left; the second would
    # sleep 7 s of those 6 s, so the 429 is recorded.
    assert client.transport.send_request.await_count == 2
    retry_info = client.transport.send_request.await_args_list[1].args[0]
    assert retry_info.cancel_after_ns == budget_ns - 4 * NANOS_PER_SECOND
    assert record.error.code == 429
    assert record.rate_limit_retries == 1


@pytest.mark.asyncio
async def test_video_job_throttled_after_submission_is_not_resubmitted(
    model_endpoint, monkeypatch
):
    # NOTE: a video job surfaces a 429 poll or download through record.error only;
    # resending its request would submit a second generation job.
    client = _client(model_endpoint, monkeypatch, max_retries=3)
    throttled_poll = RequestRecord(
        start_perf_ns=10,
        error=ErrorDetails(code=429, type="Too Many Requests", message="poll"),
    )

    record, sleeps = await _send(
        client, _request_info(model_endpoint), [throttled_poll]
    )

    assert client.transport.send_request.await_count == 1
    assert record.error.code == 429
    assert sleeps == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_type",
    [RequestContentType.APPLICATION_JSON, RequestContentType.MULTIPART_FORM_DATA],
)
async def test_retry_sends_the_same_wire_payload_as_the_first_attempt(
    model_endpoint, monkeypatch, content_type
):
    model_endpoint.endpoint.request_content_type = content_type
    formatted = {"model": "test-model", "prompt": "a cat"}
    client = _client(model_endpoint, monkeypatch, max_retries=1, formatted=formatted)
    info = _request_info(model_endpoint)
    info.payload_bytes = None
    info.turns = [Turn(texts=[Text(contents=["a cat"])])]

    await _send(client, info, [_rate_limited(10), _served(20)])

    first, retry = (
        call.kwargs["payload"] for call in client.transport.send_request.await_args_list
    )
    # Multipart must stay a dict so the transport builds FormData; JSON stays the same bytes.
    expected = (
        formatted
        if content_type == RequestContentType.MULTIPART_FORM_DATA
        else orjson.dumps(formatted)
    )
    assert first == retry == expected
