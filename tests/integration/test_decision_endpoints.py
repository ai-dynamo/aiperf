# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real AIPerf processes against CPU-only loopback decision fixtures."""

import asyncio
from copy import deepcopy
from pathlib import Path

import orjson
import pytest
from aiohttp import web
from pytest import param

from tests.harness.utils import AIPerfRunnerFn


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("wait_mode,base_path,custom_endpoint", [
    param(None, "", None, id="no-readiness"),
    param("both", "", None, id="model-and-inference-readiness"),
    param("both", "/v1", None, id="version-base-readiness"),
    param("both", "/v1/{dialect}", None, id="complete-endpoint-readiness"),
    param("both", "/v1/{dialect}", "", id="empty-override-rejected"),
    param("both", "/v1/{dialect}", "/", id="root-override-readiness"),
    param("both", "/tenant/v1/evaluate", "/", id="custom-root-override-readiness"),
    param("both", "/tenant/v1/evaluate", "/v1/evaluate", id="custom-endpoint-readiness"),
])  # fmt: skip
@pytest.mark.parametrize(
    "dialect",
    [
        param("decisions", id="decisions"),
        param("systemone", id="systemone"),
    ],
)  # fmt: skip
@pytest.mark.parametrize(
    "export_level",
    [
        param(None, id="default-export"),
        param("raw", id="raw-export"),
    ],
)  # fmt: skip
async def test_structured_replay_errors_and_non_token_metrics(
    tmp_path: Path,
    dialect: str,
    export_level: str | None,
    wait_mode: str | None,
    base_path: str,
    custom_endpoint: str | None,
    aiperf_runner: AIPerfRunnerFn,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {
        "model": "fixture",
        "input": "evidence",
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    result = {
        "model": "resolved-fixture",
        "answers": [{"type": "predicate", "name": None, "probability": 0.8}],
        "usage": {"input_tokens": 10, "output_tokens": 3},
    }
    if dialect == "systemone":
        body = {
            "model": "fixture",
            "state": "evidence",
            "questions": {"q": {"type": "noul", "instructions": "Useful?"}},
        }
        result["answers"] = {"q": {"type": "noul", "noul": 0.8}}
    mismatched = deepcopy(result)
    if dialect == "systemone":
        mismatched["answers"] = {"wrong": result["answers"]["q"]}
    else:
        mismatched["answers"][0]["name"] = "wrong"
    final_result = deepcopy(result)
    if dialect == "decisions":
        final_result["answers"] = [{"type": "refusal", "name": None}]
    seen = []
    probes = []
    readiness_events: list[str] = []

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
                body=orjson.dumps({"model": "fixture", "answers": answer}),
                content_type="application/json",
            )
        readiness_events.append("measured-request")
        seen.append(payload)
        index = len(seen)
        return web.Response(
            body=orjson.dumps(
                {2: {}, 4: mismatched, 5: final_result}.get(index, result)
            ),
            content_type="application/json",
            status=429 if index == 3 else 200,
        )

    app = web.Application()
    has_custom_path = bool(
        custom_endpoint and custom_endpoint.lstrip("/")
    ) or base_path.endswith("/evaluate")
    inference_path = "/tenant/v1/evaluate" if has_custom_path else f"/v1/{dialect}"
    app.router.add_post(inference_path, handle)

    async def list_models(request: web.Request) -> web.Response:
        readiness_events.append("models")
        return web.Response(
            body=orjson.dumps(
                {"data": [{"id": "configured-alias"}]}
                if dialect == "decisions"
                else {"models": [{"name": "configured-alias"}]}
            ),
            content_type="application/json",
        )

    models_path = "/tenant/v1/models" if has_custom_path else "/v1/models"
    app.router.add_get(models_path, list_models)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        dataset = tmp_path / "payload.json"
        await asyncio.to_thread(
            dataset.write_bytes,
            orjson.dumps({"data": [{"session_id": "fixture", "payloads": [body]}]}),
        )
        command = [
            "profile",
            "--model",
            "configured-alias",
            "--endpoint-type",
            dialect,
            "--url",
            f"http://127.0.0.1:{port}" + base_path.format(dialect=dialect),
            "--input-file",
            str(dataset),
            "--custom-dataset-type",
            "inputs_json",
            "--request-count",
            "5",
            "--concurrency",
            "1",
            "--workers-max",
            "1",
            "--ui",
            "simple",
            "--no-gpu-telemetry",
            "--use-server-token-count",
        ]
        if export_level is not None:
            command.extend(["--export-level", export_level])
        if custom_endpoint is not None:
            command.extend(["--custom-endpoint", custom_endpoint])
        if wait_mode is not None:
            command.extend(
                ["--wait-for-model-timeout", "10", "--wait-for-model-mode", wait_mode]
            )
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
        monkeypatch.delenv("AIPERF_RECORD_STRIP_PAYLOAD_BYTES", raising=False)
        monkeypatch.delenv("AIPERF_ENDPOINT_REQUEST_ID_FIELD", raising=False)
        run = await aiperf_runner(command, 120)
        output = run.stdout + run.stderr
        await asyncio.to_thread((tmp_path / "aiperf.log").write_text, output)
        if custom_endpoint == "":
            assert run.exit_code != 0
            assert "endpoint.path must start with a leading slash" in output
            assert seen == probes == readiness_events == []
            return
        assert run.exit_code == 0, output[-12000:]
    finally:
        await runner.cleanup()
    assert seen == [body] * 5
    assert len(probes) == (1 if wait_mode else 0)
    assert readiness_events == (
        (["models", "inference"] if wait_mode else []) + ["measured-request"] * 5
    )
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
