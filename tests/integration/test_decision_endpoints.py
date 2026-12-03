# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real AIPerf processes against CPU-only loopback decision fixtures."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

import orjson
import pytest
import pytest_asyncio
from aiohttp import web
from pytest import param

from tests.harness.utils import AIPerfRunnerFn


@pytest.fixture
def decision_payload(dialect: str) -> dict[str, Any]:
    if dialect == "systemone":
        return {
            "model": "fixture",
            "state": "evidence",
            "questions": {"q": {"type": "noul", "instructions": "Useful?"}},
        }
    return {
        "model": "fixture",
        "input": "evidence",
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }


@pytest.fixture
def decision_result(dialect: str) -> dict[str, Any]:
    return {
        "model": "resolved-fixture",
        "error": None,
        "answers": (
            {"q": {"type": "noul", "noul": 0.8}}
            if dialect == "systemone"
            else [{"type": "predicate", "name": None, "probability": 0.8}]
        ),
        "usage": {"input_tokens": 10, "output_tokens": 3},
    }


@pytest_asyncio.fixture
async def decision_command(
    tmp_path: Path,
    dialect: str,
    decision_payload: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    dataset = tmp_path / "payload.json"
    await asyncio.to_thread(
        dataset.write_bytes,
        orjson.dumps(
            {"data": [{"session_id": "fixture", "payloads": [decision_payload]}]}
        ),
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.delenv("AIPERF_RECORD_STRIP_PAYLOAD_BYTES", raising=False)
    monkeypatch.delenv("AIPERF_ENDPOINT_REQUEST_ID_FIELD", raising=False)
    return [
        "profile",
        "--model",
        "configured-alias",
        "--endpoint-type",
        dialect,
        "--input-file",
        str(dataset),
        "--custom-dataset-type",
        "inputs_json",
        "--concurrency",
        "1",
        "--workers-max",
        "1",
        "--ui",
        "simple",
        "--no-gpu-telemetry",
        "--use-server-token-count",
    ]


@asynccontextmanager
async def decision_server(app: web.Application) -> AsyncIterator[str]:
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["decisions", "systemone"])
async def test_multi_turn_inputs_json_replays_each_payload(
    tmp_path: Path,
    dialect: str,
    decision_payload: dict[str, Any],
    decision_result: dict[str, Any],
    decision_command: list[str],
    aiperf_runner: AIPerfRunnerFn,
) -> None:
    second_payload = deepcopy(decision_payload)
    second_payload["state" if dialect == "systemone" else "input"] = "second evidence"
    payloads = [decision_payload, second_payload]
    await asyncio.to_thread(
        (tmp_path / "payload.json").write_bytes,
        orjson.dumps({"data": [{"session_id": "fixture", "payloads": payloads}]}),
    )
    seen = []

    async def handle(request: web.Request) -> web.Response:
        seen.append(await request.json(loads=orjson.loads))
        return web.Response(
            body=orjson.dumps(decision_result), content_type="application/json"
        )

    app = web.Application()
    app.router.add_post(f"/v1/{dialect}", handle)
    async with decision_server(app) as url:
        run = await aiperf_runner(
            [*decision_command, "--url", url, "--request-count", "2"], 120
        )

    assert run.exit_code == 0, (run.stdout + run.stderr)[-12000:]
    assert seen == payloads
    summary = orjson.loads(
        await asyncio.to_thread(
            (run.output_dir / "profile_export_aiperf.json").read_bytes
        )
    )
    assert summary["request_count"]["avg"] == 2
    assert "error_request_count" not in summary


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("wait_mode,base_path,custom_endpoint", [
    param(None, "", None, id="no-readiness"),
    param("both", "", None, id="model-and-inference-readiness"),
    param("both", "/v1", None, id="version-base-readiness"),
    param("both", "/v1/{dialect}", None, id="complete-endpoint-readiness"),
    param("both", "/v1/{dialect}", "", id="empty-override-rejected"),
    param("both", "/v1/{dialect}", "/", id="root-override-readiness"),
    param("both", "/gateway/v1/tenant/v1/{dialect}", "/", id="nested-gateway-root-override-readiness"),
    param("both", "/tenant/v1/evaluate", "/", id="custom-root-override-readiness"),
    param("both", "/tenant/v1/evaluate", "/v1/evaluate", id="custom-endpoint-readiness"),
    param("both", "/tenant/v1/evaluate", "/tenant/v1/evaluate", id="full-custom-endpoint-readiness"),
    param("both", "/tenant", "/v1/team/v1/evaluate", id="versioned-custom-base-readiness"),
    param("both", "/tenant/v1/team/v1/evaluate", "/v1/team/v1/evaluate", id="versioned-custom-complete-readiness"),
    param("both", "/gateway/v1/tenant", "/evaluate", id="gateway-custom-base-readiness"),
    param("both", "/gateway/v1/tenant/evaluate", "/evaluate", id="gateway-custom-complete-readiness"),
    param("both", "/tenant", "/v1/team/v1", id="terminal-version-custom-base-readiness"),
    param("both", "/tenant/v1/team/v1", "/v1/team/v1", id="terminal-version-custom-complete-readiness"),
    param("both", "/tenant", "/v1/evaluate/", id="trailing-slash-custom-base-readiness"),
    param("both", "/tenant/v1/evaluate/", "/v1/evaluate/", id="trailing-slash-custom-complete-readiness"),
    param("both", "/tenant/v1/evaluate/", "/", id="trailing-slash-root-override-readiness"),
    param("both", "/tenant/v1", "/v1/", id="api-root-overlap-readiness"),
    param("both", "/tenant/v1/", "/v1/", id="api-root-overlap-trailing-slash-readiness"),
])  # fmt: skip
@pytest.mark.parametrize(
    "dialect",
    [
        param("decisions", id="decisions"),
        param("systemone", id="systemone"),
    ],
)  # fmt: skip
async def test_decision_url_readiness_routes(
    tmp_path: Path,
    dialect: str,
    wait_mode: str | None,
    base_path: str,
    custom_endpoint: str | None,
    decision_payload: dict[str, Any],
    decision_result: dict[str, Any],
    decision_command: list[str],
    aiperf_runner: AIPerfRunnerFn,
) -> None:
    seen = []
    probes = []
    readiness_events: list[str] = []
    custom_fallback = custom_endpoint in {"/evaluate", "/v1/team/v1"}
    catalog_missing = (
        custom_fallback
        or base_path == "/v1"
        or (base_path == "/v1/{dialect}" and custom_endpoint == "/")
    )

    async def handle(request: web.Request) -> web.Response:
        payload = await request.json(loads=orjson.loads)
        if payload.get("input", payload.get("state")) == "Lo":
            readiness_events.append("inference")
            probes.append(payload)
            answer = (
                [{"type": "predicate", "name": "readiness", "probability": 0.8}]
                if dialect == "decisions"
                else {"readiness": {"type": "noul", "noul": 0.8}}
            )
            return web.Response(
                body=orjson.dumps(
                    {"model": "fixture", "answers": answer, "error": None}
                ),
                content_type="application/json",
            )
        readiness_events.append("measured-request")
        seen.append(payload)
        return web.Response(
            body=orjson.dumps(decision_result),
            content_type="application/json",
        )

    app = web.Application()
    has_custom_path = bool(
        custom_endpoint and custom_endpoint.lstrip("/")
    ) or base_path.rstrip("/").endswith("/evaluate")
    gateway_prefix = "/gateway/v1/tenant" if base_path.startswith("/gateway/") else ""
    inference_path = (
        "/tenant/v1/evaluate" if has_custom_path else gateway_prefix + f"/v1/{dialect}"
    )
    if custom_endpoint in {"/v1/team/v1/evaluate", "/v1/team/v1"}:
        inference_path = "/tenant" + custom_endpoint
    elif custom_endpoint == "/evaluate":
        inference_path = gateway_prefix + custom_endpoint
    elif custom_endpoint == "/v1/":
        inference_path = "/tenant/v1"
    authored_path = base_path if custom_endpoint == "/" else custom_endpoint
    if authored_path and authored_path.endswith("/"):
        inference_path += "/"
    app.router.add_post(inference_path, handle)

    async def list_models(request: web.Request) -> web.Response:
        readiness_events.append("models")
        return web.Response(
            body=orjson.dumps(
                {"data": [{"id": "configured-alias"}], "error": None}
                if dialect == "decisions"
                else {"models": [{"name": "configured-alias"}], "error": None}
            ),
            content_type="application/json",
            status=404 if catalog_missing else 200,
        )

    async def service_liveness(request: web.Request) -> web.Response:
        readiness_events.append("liveness")
        return web.Response(status=204)

    models_prefix = gateway_prefix or ("/tenant" if has_custom_path else "")
    if catalog_missing:
        liveness_path = (
            models_prefix if custom_fallback else "/v1" if base_path == "/v1" else "/"
        )
        app.router.add_get(liveness_path, service_liveness)
    app.router.add_get(models_prefix + "/v1/models", list_models)
    async with decision_server(app) as url:
        command = [
            *decision_command,
            "--url",
            url + base_path.format(dialect=dialect),
            "--request-count",
            "1",
        ]
        if custom_endpoint is not None:
            command.extend(["--custom-endpoint", custom_endpoint])
        if wait_mode is not None:
            command.extend(
                ["--wait-for-model-timeout", "10", "--wait-for-model-mode", wait_mode]
            )
        run = await aiperf_runner(command, 120)
        output = run.stdout + run.stderr
        await asyncio.to_thread((tmp_path / "aiperf.log").write_text, output)
        if custom_endpoint == "":
            assert run.exit_code != 0
            assert "endpoint.path must start with a leading slash" in output
            assert seen == probes == readiness_events == []
            return
        assert run.exit_code == 0, output[-12000:]
    assert seen == [decision_payload]
    expected_probe = {
        "model": "configured-alias",
        "input": "Lo",
        "questions": [
            {
                "name": "readiness",
                "type": "predicate",
                "instructions": "Does the input contain text?",
            }
        ],
    }
    if dialect == "systemone":
        expected_probe = {
            "model": "configured-alias",
            "state": "Lo",
            "questions": {
                "readiness": {
                    "type": "noul",
                    "instructions": "Does the input contain text?",
                }
            },
        }
    assert probes == ([expected_probe] if wait_mode else [])
    assert readiness_events == (
        (
            ["models"] + (["liveness"] if catalog_missing else []) + ["inference"]
            if wait_mode
            else []
        )
        + ["measured-request"]
    )


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", [
    param("decisions", id="decisions"),
    param("systemone", id="systemone"),
])  # fmt: skip
@pytest.mark.parametrize("export_level", [
    param(None, id="default"),
    param("raw", id="raw"),
])  # fmt: skip
async def test_structured_replay_errors_and_non_token_metrics(
    dialect: str,
    export_level: str | None,
    decision_payload: dict[str, Any],
    decision_result: dict[str, Any],
    decision_command: list[str],
    aiperf_runner: AIPerfRunnerFn,
) -> None:
    body = decision_payload
    result = decision_result
    mismatched = deepcopy(result)
    if dialect == "systemone":
        mismatched["answers"] = {"wrong": result["answers"]["q"]}
    else:
        mismatched["answers"][0]["name"] = "wrong"
    final_result = deepcopy(result)
    if dialect == "decisions":
        final_result["answers"] = [{"type": "refusal", "name": None}]
    seen = []

    async def handle(request: web.Request) -> web.Response:
        seen.append(await request.json(loads=orjson.loads))
        index = len(seen)
        response_body = orjson.dumps(
            {2: {}, 4: mismatched, 5: final_result}.get(index, result)
        )
        if index == 1:
            response_body = (
                response_body[:-1]
                + b',"extra":'
                + b"[" * 600
                + b"0"
                + b"]" * 600
                + b"}"
            )
        return web.Response(
            body=response_body,
            content_type="application/json",
            status=429 if index == 3 else 200,
        )

    app = web.Application()
    app.router.add_post(f"/v1/{dialect}", handle)
    async with decision_server(app) as url:
        command = [*decision_command, "--url", url, "--request-count", "5"]
        if export_level is not None:
            command.extend(["--export-level", export_level])
        run = await aiperf_runner(command, 120)
        assert run.exit_code == 0, (run.stdout + run.stderr)[-12000:]
    assert seen == [body] * 5
    exported = await asyncio.to_thread(
        (run.output_dir / "profile_export.jsonl").read_bytes
    )
    records = [orjson.loads(line) for line in exported.splitlines()]
    assert len(records) == 5
    errors = [record["error"] for record in records if record.get("error")]
    assert len(errors) == 3
    assert any("Missing decision model" in error["message"] for error in errors)
    mismatch_message = (
        "Question identifiers differ"
        if dialect == "systemone"
        else "Question names/order differ"
    )
    assert any(mismatch_message in error["message"] for error in errors)
    assert any(error.get("code") == 429 for error in errors)
    for record in records:
        if not record.get("error"):
            assert record["metrics"]["request_latency"]["value"] > 0
        assert not {
            "time_to_first_token",
            "inter_token_latency",
            "input_sequence_length",
            "output_sequence_length",
        }.intersection(record.get("metrics", {}))
    summary = orjson.loads(
        await asyncio.to_thread(
            (run.output_dir / "profile_export_aiperf.json").read_bytes
        )
    )
    assert "output_token_throughput" not in summary
    assert summary["request_count"]["avg"] == 2
    assert summary["error_request_count"]["avg"] == 3
    if export_level == "raw":
        raw_exported = await asyncio.to_thread(
            (run.output_dir / "profile_export_raw.jsonl").read_bytes
        )
        raw_records = [orjson.loads(line) for line in raw_exported.splitlines()]
        assert len(raw_records) == 5
        assert all(record["payload"] == body for record in raw_records)
        successful_raw_records = [
            record for record in raw_records if not record.get("error")
        ]
        assert len(successful_raw_records) == 2
        deep_record = next(
            record
            for record in successful_raw_records
            if "extra" in orjson.loads(record["responses"][0]["text"])
        )
        nested = orjson.loads(deep_record["responses"][0]["text"])["extra"]
        for _ in range(600):
            assert isinstance(nested, list) and len(nested) == 1
            nested = nested[0]
        assert nested == 0
        assert all(
            orjson.loads(record["responses"][0]["text"])["usage"] == result["usage"]
            for record in successful_raw_records
        )
        assert all(
            orjson.loads(record["responses"][0]["text"])["model"] == "resolved-fixture"
            for record in successful_raw_records
        )
        mismatch_record = next(
            record
            for record in raw_records
            if mismatch_message in record.get("error", {}).get("message", "")
        )
        assert mismatch_record["status"] == 200
        assert orjson.loads(mismatch_record["responses"][0]["text"]) == mismatched
        if dialect == "decisions":
            assert any(
                not record.get("error")
                and orjson.loads(record["responses"][0]["text"]) == final_result
                for record in raw_records
            )


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["decisions", "systemone"])
@pytest.mark.parametrize("transport", ["http-202", "single-sse"])
async def test_nonstandard_decision_transport_is_counted_as_error(
    dialect: str,
    transport: str,
    decision_payload: dict[str, Any],
    decision_command: list[str],
    aiperf_runner: AIPerfRunnerFn,
) -> None:
    body = decision_payload
    answer = [{"type": "predicate", "name": None, "probability": 0.8}]
    if dialect == "systemone":
        answer = {"q": {"type": "noul", "noul": 0.8}}
    result = orjson.dumps({"model": "fixture", "answers": answer})
    seen = []

    async def handle(request: web.Request) -> web.Response:
        seen.append(await request.json(loads=orjson.loads))
        if len(seen) == 1:
            return web.Response(body=result, content_type="application/json")
        return web.Response(
            body=result if transport == "http-202" else b"data: " + result + b"\n\n",
            status=202 if transport == "http-202" else 200,
            content_type=(
                "application/json" if transport == "http-202" else "text/event-stream"
            ),
        )

    app = web.Application()
    app.router.add_post(f"/v1/{dialect}", handle)
    async with decision_server(app) as url:
        run = await aiperf_runner(
            [
                *decision_command,
                "--url",
                url,
                "--request-count",
                "3",
                "--export-level",
                "raw",
            ],
            120,
        )
        assert run.exit_code == 0, (run.stdout + run.stderr)[-12000:]
    assert seen == [body] * 3
    exported = await asyncio.to_thread(
        (run.output_dir / "profile_export_raw.jsonl").read_bytes
    )
    records = [orjson.loads(line) for line in exported.splitlines()]
    assert len(records) == 3
    successful_records = [record for record in records if not record.get("error")]
    error_records = [record for record in records if record.get("error")]
    assert len(successful_records) == 1
    assert len(error_records) == 2
    for record in error_records:
        assert record["payload"] == body
        assert record["status"] == (202 if transport == "http-202" else 200)
        response = record["responses"][0]
        if transport == "http-202":
            assert orjson.loads(response["text"]) == orjson.loads(result)
        else:
            assert response["packets"] == [{"name": "data", "value": result.decode()}]
    summary = orjson.loads(
        await asyncio.to_thread(
            (run.output_dir / "profile_export_aiperf.json").read_bytes
        )
    )
    assert summary["request_count"]["avg"] == 1
    assert summary["error_request_count"]["avg"] == 2


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["decisions", "systemone"])
@pytest.mark.parametrize("readiness", [False, True], ids=["measured", "readiness"])
async def test_decision_redirect_cannot_substitute_get_response(
    dialect: str,
    readiness: bool,
    decision_payload: dict[str, Any],
    decision_result: dict[str, Any],
    decision_command: list[str],
    aiperf_runner: AIPerfRunnerFn,
) -> None:
    posts = []
    gets = []
    redirect_result = decision_result
    if readiness:
        redirect_result = {
            "model": "fixture",
            "answers": (
                {"readiness": {"type": "noul", "noul": 0.8}}
                if dialect == "systemone"
                else [{"type": "predicate", "name": "readiness", "probability": 0.8}]
            ),
        }

    async def redirect(request: web.Request) -> web.Response:
        posts.append(await request.json(loads=orjson.loads))
        return web.Response(status=303, headers={"Location": "/redirected-result"})

    async def static_result(request: web.Request) -> web.Response:
        gets.append(request.path)
        return web.Response(
            body=orjson.dumps(redirect_result), content_type="application/json"
        )

    app = web.Application()
    app.router.add_post(f"/v1/{dialect}", redirect)
    app.router.add_get("/redirected-result", static_result)
    async with decision_server(app) as url:
        command = [
            *decision_command,
            "--url", url,
            "--request-count", "1",
            "--export-level", "raw",
        ]  # fmt: skip
        if readiness:
            command.extend(
                [
                    "--wait-for-model-timeout",
                    "5",
                    "--wait-for-model-mode",
                    "inference",
                ]
            )
        run = await aiperf_runner(command, 120)

    assert gets == []
    assert run.exit_code == 1, (run.stdout + run.stderr)[-12000:]
    if readiness:
        assert posts
        assert all(
            payload.get("input", payload.get("state")) == "Lo" for payload in posts
        )
        assert "Timed out" in run.stdout + run.stderr
        return
    assert posts == [decision_payload]
    # All-error runs stop before merging the raw export shards.
    exported = await asyncio.to_thread(
        lambda: b"".join(
            shard.read_bytes()
            for shard in (run.output_dir / "raw_records").glob("raw_records_*.jsonl")
        )
    )
    records = [orjson.loads(line) for line in exported.splitlines()]
    assert len(records) == 1
    assert records[0]["payload"] == decision_payload
    assert records[0]["status"] == 303
    assert records[0].get("error")
    assert "All 1 inference request(s) failed" in run.stdout + run.stderr
