# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prove request caps at the CLI, export, and server HTTP boundaries."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import orjson
import pytest
import pytest_asyncio
from aiohttp import web

from tests.harness.utils import AIPerfCLI
from tests.integration.utils import create_burst_gpt_csv_file


@pytest_asyncio.fixture
async def wire_server(
    unused_tcp_port: int,
) -> AsyncIterator[tuple[str, list[dict]]]:
    """Record actual HTTP payloads and answer using the public chat protocol."""
    wire: list[dict] = []

    async def chat(request: web.Request) -> web.Response:
        payload = await request.json()
        wire.append(payload)
        response = {
            "id": "chatcmpl-cap-test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
        }
        if payload.get("stream"):
            response["object"] = "chat.completion.chunk"
            response["choices"][0]["delta"] = response["choices"][0].pop("message")
            return web.Response(
                body=b"data: " + orjson.dumps(response) + b"\n\ndata: [DONE]\n\n",
                content_type="text/event-stream",
            )
        return web.json_response(response)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
        yield f"http://127.0.0.1:{unused_tcp_port}", wire
    finally:
        await runner.cleanup()


@pytest.mark.integration
@pytest.mark.asyncio
class TestTraceReplayRequestCap:
    @pytest.mark.parametrize("cap,expected", [(None, 4), (2, 2)])
    async def test_burst_gpt_cap_counts_loaded_requests_on_wire(
        self,
        cli: AIPerfCLI,
        wire_server: tuple[str, list[dict]],
        tmp_path: Path,
        cap: int | None,
        expected: int,
    ) -> None:
        rows = [
            {"Timestamp": i / 100, "Request tokens": 8, "Response tokens": 4}
            for i in range(3)
        ]
        rows.insert(1, {"Timestamp": 0.005, "Request tokens": 8, "Response tokens": 0})
        rows.append({"Timestamp": 0.03, "Request tokens": 8, "Response tokens": -1})
        trace = await asyncio.to_thread(create_burst_gpt_csv_file, tmp_path, rows)
        trace = await asyncio.to_thread(trace.rename, tmp_path / "author's trace.csv")
        url, wire = wire_server
        limit = f"--request-count {cap}" if cap is not None else ""
        result = await cli.run(
            f"aiperf profile --model test-model --tokenizer builtin --url {url} "
            f'--endpoint-type chat --input-file "{trace}" --custom-dataset-type burst_gpt_trace '
            f"--fixed-schedule --fixed-schedule-auto-offset {limit} "
            "--workers-max 1 --export-level raw --ui simple",
            timeout=120,
        )
        requests = wire
        assert len(requests) == expected
        assert sorted(request["max_completion_tokens"] for request in requests) == [
            1
        ] + [4] * (expected - 1)
        assert result.request_count == expected
        assert result.raw_records is not None
        assert len(result.raw_records) == expected
        assert result.json is not None and result.json.input_config is not None
        assert result.json.input_config.get_profiling_phases()[0].requests == cap

    @pytest.mark.parametrize("cap,expected", [(None, 3), (2, 2)])
    async def test_virtual_orchestrator_does_not_consume_wire_cap(
        self,
        cli: AIPerfCLI,
        wire_server: tuple[str, list[dict]],
        tmp_path: Path,
        cap: int | None,
        expected: int,
    ) -> None:
        trace = tmp_path / "author's virtual trace.dag.jsonl"
        await asyncio.to_thread(
            trace.write_bytes,
            b"\n".join(
                orjson.dumps(row)
                for row in [
                    {"session_id": "root", "orchestrator": True, "spawns": ["child"]},
                    {
                        "session_id": "child",
                        "turns": [
                            {
                                "messages": [{"role": "user", "content": f"turn {i}"}],
                                "max_tokens": 4,
                            }
                            for i in range(3)
                        ],
                    },
                ]
            )
            + b"\n",
        )
        url, wire = wire_server
        limit = f"--request-count {cap}" if cap is not None else ""
        result = await cli.run(
            f"aiperf profile --model test-model --tokenizer builtin --url {url} "
            f'--endpoint-type chat --input-file "{trace}" --custom-dataset-type dag_jsonl '
            f"--num-conversations 1 {limit} --workers-max 1 --export-level raw --ui simple",
            timeout=120,
        )
        assert len(wire) == expected
        assert result.request_count == expected
        assert result.raw_records is not None
        assert len(result.raw_records) == expected
        assert all(
            record.metadata.parent_correlation_id is not None
            for record in result.raw_records
        )
        assert result.json is not None and result.json.branch_stats is not None
        assert result.json.branch_stats.children_spawned == 1
        assert result.json.branch_stats.children_errored == 0

    @pytest.mark.parametrize("cap,expected", [(None, 4), (3, 3)])
    async def test_shared_spawn_templates_create_distinct_wire_instances(
        self,
        cli: AIPerfCLI,
        wire_server: tuple[str, list[dict]],
        tmp_path: Path,
        cap: int | None,
        expected: int,
    ) -> None:
        trace = tmp_path / "shared spawn trace.jsonl"
        rows = [
            {
                "session_id": parent,
                "turns": [
                    {
                        "messages": [{"role": "user", "content": parent}],
                        "max_tokens": 4,
                        "spawns": ["shared"],
                    }
                ],
            }
            for parent in ("p1", "p2")
        ]
        rows.append(
            {
                "session_id": "shared",
                "turns": [
                    {
                        "messages": [{"role": "user", "content": "shared child"}],
                        "max_tokens": 4,
                    }
                ],
            }
        )
        await asyncio.to_thread(
            trace.write_bytes, b"\n".join(orjson.dumps(row) for row in rows) + b"\n"
        )
        url, wire = wire_server
        limit = f"--request-count {cap}" if cap is not None else ""
        result = await cli.run(
            f"aiperf profile --model test-model --tokenizer builtin --url {url} "
            f'--endpoint-type chat --input-file "{trace}" --custom-dataset-type dag_jsonl '
            f"--num-conversations 2 {limit} --workers-max 1 --export-level raw --ui simple",
            timeout=120,
        )
        assert len(wire) == expected
        assert result.request_count == expected
        assert result.raw_records is not None and len(result.raw_records) == expected
        children = [
            record
            for record in result.raw_records
            if record.metadata.conversation_id == "shared"
        ]
        assert len(children) == expected - 2
        assert len({record.metadata.x_correlation_id for record in children}) == len(
            children
        )
        assert result.json is not None and result.json.branch_stats is not None
        assert result.json.branch_stats.children_errored == 0

    @pytest.mark.parametrize("case", ["empty", "all_invalid", "zero_cap"])
    async def test_invalid_trace_or_zero_cap_fails_before_http(
        self,
        cli: AIPerfCLI,
        wire_server: tuple[str, list[dict]],
        tmp_path: Path,
        case: str,
    ) -> None:
        rows = (
            []
            if case == "empty"
            else [
                {
                    "Timestamp": 0,
                    "Request tokens": 8,
                    "Response tokens": 4 if case == "zero_cap" else -1,
                }
            ]
        )
        if rows:
            trace = await asyncio.to_thread(create_burst_gpt_csv_file, tmp_path, rows)
        else:
            trace = tmp_path / "empty.csv"
            await asyncio.to_thread(
                trace.write_text, "Timestamp,Request tokens,Response tokens\n"
            )
        trace = await asyncio.to_thread(
            trace.rename, tmp_path / "author's invalid trace.csv"
        )
        url, wire = wire_server
        limit = "--request-count 0" if case == "zero_cap" else ""
        result = await cli.run(
            f"aiperf profile --model test-model --tokenizer builtin --url {url} "
            f'--endpoint-type chat --input-file "{trace}" --custom-dataset-type burst_gpt_trace '
            f"--fixed-schedule {limit} --workers-max 1 --ui simple",
            timeout=120,
            assert_success=False,
        )
        assert result.exit_code != 0
        assert wire == []
        diagnostic = result.stdout + result.stderr + result.log
        assert (
            "greater than or equal to 1"
            if case == "zero_cap"
            else "No replayable BurstGPT rows"
        ) in diagnostic
