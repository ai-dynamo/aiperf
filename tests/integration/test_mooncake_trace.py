# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for Mooncake trace custom dataset type."""

from pathlib import Path

import pytest

from tests.harness.utils import AIPerfCLI, AIPerfMockServer
from tests.integration.conftest import IntegrationTestDefaults as defaults
from tests.integration.utils import create_mooncake_trace_file


@pytest.mark.integration
@pytest.mark.asyncio
class TestMooncakeTraceIntegration:
    """Integration tests for mooncake_trace dataset loader."""

    async def test_basic_mooncake_trace_with_input_length(
        self,
        cli: AIPerfCLI,
        aiperf_mock_server: AIPerfMockServer,
        tmp_path: Path,
    ):
        """Test basic Mooncake trace with input_length, output_length, and hash_ids."""
        # Real trace data from mooncake_trace.jsonl (first 5 lines)
        traces = [
            {"timestamp": 0, "input_length": 6755, "output_length": 500, "hash_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]},
            {"timestamp": 0, "input_length": 7319, "output_length": 490, "hash_ids": [0, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]},
            {"timestamp": 0, "input_length": 7234, "output_length": 794, "hash_ids": [0, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41]},
            {"timestamp": 0, "input_length": 2287, "output_length": 316, "hash_ids": [0, 42, 43, 44, 45]},
            {"timestamp": 0, "input_length": 9013, "output_length": 3, "hash_ids": [46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63]},
        ]  # fmt: skip
        trace_file = create_mooncake_trace_file(tmp_path, traces)
        request_count = len(traces)

        result = await cli.run(
            f"""
            aiperf profile \
                --model {defaults.model} \
                --url {aiperf_mock_server.url} \
                --endpoint-type chat \
                --input-file {trace_file} \
                --custom-dataset-type mooncake_trace \
                --request-count {request_count} \
                --fixed-schedule \
                --workers-max {defaults.workers_max} \
                --ui {defaults.ui}
            """
        )

        assert result.request_count == request_count
        assert result.has_all_outputs_except_inputs
        assert result.inputs is None, "trace datasets skip inputs.json"

    async def test_mooncake_trace_with_text_input(
        self,
        cli: AIPerfCLI,
        aiperf_mock_server: AIPerfMockServer,
        tmp_path: Path,
    ):
        """Test Mooncake trace with literal text inputs instead of input_length."""
        # Each trace is a single-turn conversation; timestamp required for --fixed-schedule
        traces = [
            {"timestamp": 0, "text_input": "What is the capital of France?", "output_length": 20},
            {"timestamp": 100, "text_input": "Explain quantum computing briefly.", "output_length": 30},
            {"timestamp": 200, "text_input": "Write a haiku about programming.", "output_length": 25},
            {"timestamp": 300, "text_input": "What is machine learning?", "output_length": 40},
            {"timestamp": 400, "text_input": "Describe the solar system.", "output_length": 35},
        ]  # fmt: skip
        trace_file = create_mooncake_trace_file(tmp_path, traces)
        request_count = len(traces)

        result = await cli.run(
            f"""
            aiperf profile \
                --model {defaults.model} \
                --url {aiperf_mock_server.url} \
                --endpoint-type chat \
                --input-file {trace_file} \
                --custom-dataset-type mooncake_trace \
                --request-count {request_count} \
                --fixed-schedule \
                --workers-max {defaults.workers_max} \
                --ui {defaults.ui}
            """
        )

        assert result.request_count == request_count
        assert result.has_all_outputs_except_inputs
        assert result.inputs is None, "trace datasets skip inputs.json"

    async def test_mooncake_trace_with_messages_field(
        self,
        cli: AIPerfCLI,
        aiperf_mock_server: AIPerfMockServer,
        tmp_path: Path,
    ):
        """Test mooncake_trace with OpenAI-compatible messages field."""
        traces = [
            {"timestamp": 0, "messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What is the capital of France?"}], "output_length": 20},
            {"timestamp": 100, "messages": [{"role": "user", "content": "Explain quantum computing."}], "output_length": 30},
            {"timestamp": 200, "messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there!"}, {"role": "user", "content": "Thanks for the help."}], "output_length": 25},
        ]  # fmt: skip
        trace_file = create_mooncake_trace_file(tmp_path, traces)
        request_count = len(traces)

        result = await cli.run(
            f"""
            aiperf profile \
                --model {defaults.model} \
                --url {aiperf_mock_server.url} \
                --endpoint-type chat \
                --input-file {trace_file} \
                --custom-dataset-type mooncake_trace \
                --request-count {request_count} \
                --fixed-schedule \
                --workers-max {defaults.workers_max} \
                --ui {defaults.ui}
            """
        )

        assert result.request_count == request_count
        assert result.has_all_outputs_except_inputs
        assert result.inputs is None, "trace datasets skip inputs.json"

    async def test_mooncake_trace_with_messages_and_tools(
        self,
        cli: AIPerfCLI,
        aiperf_mock_server: AIPerfMockServer,
        tmp_path: Path,
    ):
        """Test mooncake_trace with messages and tools fields."""
        traces = [
            {"timestamp": 0, "messages": [{"role": "user", "content": "What's the weather?"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}}], "output_length": 50},
            {"timestamp": 100, "messages": [{"role": "user", "content": "Hello"}], "output_length": 20},
        ]  # fmt: skip
        trace_file = create_mooncake_trace_file(tmp_path, traces)
        request_count = len(traces)

        result = await cli.run(
            f"""
            aiperf profile \
                --model {defaults.model} \
                --url {aiperf_mock_server.url} \
                --endpoint-type chat \
                --input-file {trace_file} \
                --custom-dataset-type mooncake_trace \
                --request-count {request_count} \
                --fixed-schedule \
                --workers-max {defaults.workers_max} \
                --ui {defaults.ui}
            """
        )

        assert result.request_count == request_count
        assert result.has_all_outputs_except_inputs
        assert result.inputs is None, "trace datasets skip inputs.json"

    async def test_mooncake_trace_multi_turn_with_session_id(
        self,
        cli: AIPerfCLI,
        aiperf_mock_server: AIPerfMockServer,
        tmp_path: Path,
    ):
        """Test Mooncake trace with session_id for multi-turn conversations."""
        # First turn of each session needs timestamp; subsequent turns use delay
        traces = [
            # Session 1: Two-turn conversation (starts at t=0)
            {"session_id": "session-1", "timestamp": 0, "input_length": 100, "output_length": 40},
            {"session_id": "session-1", "delay": 500, "input_length": 150, "output_length": 50},
            # Session 2: Single-turn (starts at t=100)
            {"session_id": "session-2", "timestamp": 100, "input_length": 200, "output_length": 60},
            # Session 3: Three-turn conversation (starts at t=200)
            {"session_id": "session-3", "timestamp": 200, "input_length": 80, "output_length": 30},
            {"session_id": "session-3", "delay": 300, "input_length": 120, "output_length": 45},
            {"session_id": "session-3", "delay": 400, "input_length": 90, "output_length": 35},
        ]  # fmt: skip
        trace_file = create_mooncake_trace_file(tmp_path, traces)
        request_count = len(traces)  # Each turn is a request

        result = await cli.run(
            f"""
            aiperf profile \
                --model {defaults.model} \
                --url {aiperf_mock_server.url} \
                --endpoint-type chat \
                --input-file {trace_file} \
                --custom-dataset-type mooncake_trace \
                --request-count {request_count} \
                --fixed-schedule \
                --workers-max {defaults.workers_max} \
                --ui {defaults.ui}
            """
        )

        assert result.request_count == request_count
        assert result.has_all_outputs_except_inputs
        assert result.inputs is None, "trace datasets skip inputs.json"

    async def test_mooncake_trace_text_input_with_synthesis_speedup(
        self,
        cli: AIPerfCLI,
        aiperf_mock_server: AIPerfMockServer,
        tmp_path: Path,
    ):
        """Test that text_input traces work with synthesis speedup parameter.

        This is a regression test for the bug where synthesis would add input_length
        to traces with text_input, causing validation errors. Speedup should work
        with text_input since it only modifies timestamps, not the text content.
        """
        traces = [
            {"timestamp": 1000, "text_input": "What is AI?", "output_length": 50},
            {"timestamp": 2000, "text_input": "Explain quantum computing", "output_length": 100},
            {"timestamp": 3000, "text_input": "How does machine learning work?", "output_length": 75},
            {"timestamp": 4000, "text_input": "What are neural networks?", "output_length": 80},
            {"timestamp": 5000, "text_input": "Describe the benefits of cloud computing", "output_length": 120},
        ]  # fmt: skip
        trace_file = create_mooncake_trace_file(tmp_path, traces)
        request_count = len(traces)

        # Use synthesis-speedup-ratio to compress timeline
        result = await cli.run(
            f"""
            aiperf profile \
                --model {defaults.model} \
                --url {aiperf_mock_server.url} \
                --endpoint-type chat \
                --input-file {trace_file} \
                --custom-dataset-type mooncake_trace \
                --request-count {request_count} \
                --fixed-schedule \
                --synthesis-speedup-ratio 2.0 \
                --workers-max {defaults.workers_max} \
                --ui {defaults.ui}
            """
        )

        # Should complete without validation errors
        assert result.request_count == request_count
        assert result.has_all_outputs_except_inputs
        assert result.inputs is None, "trace datasets skip inputs.json"

    async def test_mooncake_trace_fixed_schedule_rejects_untimed_later_turn(
        self,
        cli: AIPerfCLI,
        aiperf_mock_server: AIPerfMockServer,
        tmp_path: Path,
    ) -> None:
        """Fixed schedule fails fast when a later turn lacks both timestamp and delay."""
        traces = [
            {"session_id": "A", "timestamp": 0, "text_input": "a1", "output_length": 5},
            {"session_id": "A", "timestamp": 1000, "text_input": "a2", "output_length": 5},
            {"session_id": "B", "timestamp": 500, "text_input": "b1", "output_length": 5},
            {"session_id": "B", "text_input": "b2", "output_length": 5},
        ]  # fmt: skip
        trace_file = create_mooncake_trace_file(tmp_path, traces)

        failed = await cli.run(
            f"""
            aiperf profile \
                --model {defaults.model} \
                --url {aiperf_mock_server.url} \
                --endpoint-type chat \
                --input-file {trace_file} \
                --custom-dataset-type mooncake_trace \
                --fixed-schedule \
                --workers-max 1 \
                --ui {defaults.ui}
            """,
            assert_success=False,
        )
        assert failed.exit_code != 0
        assert not failed.jsonl
        output = (failed.stdout or "") + (failed.stderr or "") + (failed.log or "")
        assert "Conversation 'B' turn 1" in output
        assert "neither timestamp nor delay" in output

        # Opting out of fixed schedule allows untimed later turns to run normally.
        passed = await cli.run(
            f"""
            aiperf profile \
                --model {defaults.model} \
                --url {aiperf_mock_server.url} \
                --endpoint-type chat \
                --input-file {trace_file} \
                --custom-dataset-type mooncake_trace \
                --no-fixed-schedule \
                --request-count {len(traces)} \
                --workers-max 1 \
                --ui {defaults.ui}
            """
        )
        assert passed.request_count == len(traces)
