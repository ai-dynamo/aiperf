# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prove request caps at the CLI, export, and server HTTP boundaries."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import orjson
import pytest

from tests.harness.utils import AIPerfCLI
from tests.integration.utils import create_burst_gpt_csv_file


def _wire_records(path: Path) -> list[dict]:
    return (
        [orjson.loads(line) for line in path.read_bytes().splitlines()]
        if path.exists()
        else []
    )


@pytest.mark.integration
@pytest.mark.asyncio
class TestTraceReplayRequestCap:
    @pytest.mark.parametrize("cap,expected", [(None, 3), (2, 2)])
    async def test_burst_gpt_cap_counts_loaded_requests_on_wire(
        self,
        cli: AIPerfCLI,
        mock_server_factory: Callable[..., Any],
        tmp_path: Path,
        cap: int | None,
        expected: int,
    ) -> None:
        rows = [
            {"Timestamp": i / 100, "Request tokens": 8, "Response tokens": 4}
            for i in range(3)
        ]
        rows.insert(1, {"Timestamp": 0, "Request tokens": 8, "Response tokens": 0})
        trace = create_burst_gpt_csv_file(tmp_path, rows)
        wire = tmp_path / "wire.jsonl"
        limit = f"--request-count {cap}" if cap is not None else ""
        async with mock_server_factory(
            record_requests=str(wire),
            tokenizer="builtin",
            no_tokenizer=False,
            fast=True,
        ) as server:
            result = await cli.run(
                f"aiperf profile --model test-model --tokenizer builtin --url {server.url} "
                f"--endpoint-type chat --input-file {trace} --custom-dataset-type burst_gpt_trace "
                f"--fixed-schedule --fixed-schedule-auto-offset {limit} "
                "--workers-max 1 --export-level raw --ui simple",
                timeout=120,
            )
        assert len(_wire_records(wire)) == expected
        assert result.request_count == expected
        assert result.raw_records is not None
        assert len(result.raw_records) == expected
        assert result.json is not None and result.json.input_config is not None
        assert result.json.input_config.phases.profiling.requests == cap

    @pytest.mark.parametrize("cap,expected", [(None, 3), (2, 2)])
    async def test_virtual_orchestrator_does_not_consume_wire_cap(
        self,
        cli: AIPerfCLI,
        mock_server_factory: Callable[..., Any],
        tmp_path: Path,
        cap: int | None,
        expected: int,
    ) -> None:
        trace = tmp_path / "virtual.dag.jsonl"
        trace.write_bytes(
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
            + b"\n"
        )
        wire = tmp_path / "wire.jsonl"
        limit = f"--request-count {cap}" if cap is not None else ""
        async with mock_server_factory(
            record_requests=str(wire),
            tokenizer="builtin",
            no_tokenizer=False,
            fast=True,
        ) as server:
            result = await cli.run(
                f"aiperf profile --model test-model --tokenizer builtin --url {server.url} "
                f"--endpoint-type chat --input-file {trace} --custom-dataset-type dag_jsonl "
                f"--num-conversations 1 {limit} --workers-max 1 --export-level raw --ui simple",
                timeout=120,
            )
        assert len(_wire_records(wire)) == expected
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

    @pytest.mark.parametrize("case", ["empty", "all_invalid", "zero_cap"])
    async def test_invalid_trace_or_zero_cap_fails_before_http(
        self,
        cli: AIPerfCLI,
        mock_server_factory: Callable[..., Any],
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
                    "Response tokens": 4 if case == "zero_cap" else 0,
                }
            ]
        )
        if rows:
            trace = create_burst_gpt_csv_file(tmp_path, rows)
        else:
            trace = tmp_path / "empty.csv"
            trace.write_text("Timestamp,Request tokens,Response tokens\n")
        wire = tmp_path / "wire.jsonl"
        limit = "--request-count 0" if case == "zero_cap" else ""
        async with mock_server_factory(
            record_requests=str(wire),
            tokenizer="builtin",
            no_tokenizer=False,
            fast=True,
        ) as server:
            result = await cli.run(
                f"aiperf profile --model test-model --tokenizer builtin --url {server.url} "
                f"--endpoint-type chat --input-file {trace} --custom-dataset-type burst_gpt_trace "
                f"--fixed-schedule {limit} --workers-max 1 --ui simple",
                timeout=120,
                assert_success=False,
            )
        assert result.exit_code != 0
        assert _wire_records(wire) == []
        diagnostic = result.stdout + result.stderr + result.log
        assert (
            "greater than or equal to 1"
            if case == "zero_cap"
            else "No replayable BurstGPT rows"
        ) in diagnostic
