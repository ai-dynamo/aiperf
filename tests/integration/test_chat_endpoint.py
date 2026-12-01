# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
from collections import Counter
from pathlib import Path

import orjson
import pytest
from aiohttp import web
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from tests.harness.utils import AIPerfCLI, AIPerfMockServer
from tests.integration.conftest import IntegrationTestDefaults as defaults


@pytest.mark.integration
@pytest.mark.asyncio
class TestChatEndpoint:
    """Tests for /v1/chat/completions endpoint."""

    @pytest.mark.parametrize("dataset_type", ["inputs_json", "dag_jsonl"])
    @pytest.mark.parametrize("preformat_payloads", ["false", "true"])
    async def test_raw_alias_uses_configured_model_tokenizer(
        self,
        cli: AIPerfCLI,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        preformat_payloads: str,
        dataset_type: str,
    ) -> None:
        # The harness's default --tokenizer would mask raw-alias resolution.
        monkeypatch.setattr(
            "tests.integration.conftest._needs_tokenizer", lambda args: False
        )
        tokenizer = Tokenizer(
            models.WordLevel({"[UNK]": 0, "Hello": 1, "OK": 2}, unk_token="[UNK]")
        )
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer_dir = tmp_path / "tokenizer files"
        await asyncio.to_thread(
            PreTrainedTokenizerFast(
                tokenizer_object=tokenizer, unk_token="[UNK]"
            ).save_pretrained,
            tokenizer_dir,
        )
        body = {
            "model": "fleet/internal-gpt2",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        dataset_dir = tmp_path / "dataset files"
        await asyncio.to_thread(dataset_dir.mkdir)
        dataset = dataset_dir / "payload.json"
        if dataset_type == "dag_jsonl":
            dataset_bytes = (
                orjson.dumps({"session_id": "alias", "turns": [body]}) + b"\n"
            )
        else:
            dataset_bytes = orjson.dumps(
                {"data": [{"session_id": "alias", "payloads": [body]}]}
            )
        await asyncio.to_thread(dataset.write_bytes, dataset_bytes)
        seen = []

        async def handle(request: web.Request) -> web.Response:
            seen.append(await request.json(loads=orjson.loads))
            return web.Response(
                body=orjson.dumps(
                    {
                        "id": "chatcmpl-fixture",
                        "created": 1,
                        "model": "resolved-fixture",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "OK"},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                ),
                content_type="application/json",
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle)
        server = web.AppRunner(app)
        await server.setup()
        try:
            await web.TCPSite(server, "127.0.0.1", 0).start()
            port = server.addresses[0][1]
            monkeypatch.setenv("HF_HUB_OFFLINE", "1")
            monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
            monkeypatch.setenv("AIPERF_DATASET_PREFORMAT_PAYLOADS", preformat_payloads)
            monkeypatch.delenv("AIPERF_RECORD_STRIP_PAYLOAD_BYTES", raising=False)
            monkeypatch.delenv("AIPERF_ENDPOINT_REQUEST_ID_FIELD", raising=False)
            result = await cli.run(
                f"""
                aiperf profile --model "{tokenizer_dir}" --endpoint-type chat
                    --url http://127.0.0.1:{port}
                    --input-file "{dataset}" --custom-dataset-type {dataset_type}
                    --request-count 1 --concurrency 1 --workers-max 1
                    --ui none --no-gpu-telemetry --export-level raw
                """,
                timeout=120,
            )
        finally:
            await server.cleanup()

        assert result.exit_code == 0
        assert seen == [
            {**body, **({"stream": False} if dataset_type == "dag_jsonl" else {})}
        ]
        assert result.json.request_count.avg == 1
        assert result.json.error_request_count is None
        assert result.json.input_sequence_length.avg > 0
        assert result.json.output_sequence_length.avg > 0
        assert len(result.raw_records) == 1
        assert (
            result.raw_records[0].responses[0].get_json()["model"] == "resolved-fixture"
        )

    async def test_basic_chat(
        self, cli: AIPerfCLI, aiperf_mock_server: AIPerfMockServer
    ):
        """Basic non-streaming chat completion."""
        result = await cli.run(
            f"""
            aiperf profile \
                --model microsoft/phi-4 \
                --url {aiperf_mock_server.url} \
                --endpoint-type chat \
                --request-count {defaults.request_count} \
                --concurrency {defaults.concurrency} \
                --workers-max {defaults.workers_max} \
                --ui {defaults.ui}
            """
        )
        assert result.request_count == defaults.request_count

    async def test_streaming_chat(
        self, cli: AIPerfCLI, aiperf_mock_server: AIPerfMockServer
    ):
        """Streaming chat completion with metrics validation."""
        result = await cli.run(
            f"""
            aiperf profile \
                --model Qwen/Qwen2.5-32B-Instruct \
                --url {aiperf_mock_server.url} \
                --endpoint-type chat \
                --streaming \
                --request-count {defaults.request_count} \
                --concurrency {defaults.concurrency} \
                --workers-max {defaults.workers_max} \
                --ui {defaults.ui}
            """
        )
        assert result.request_count == defaults.request_count
        assert result.has_streaming_metrics

    @pytest.mark.parametrize("preformat_payloads", ["false", "true"])
    async def test_parser_failure_preserves_transport_record(
        self,
        cli: AIPerfCLI,
        monkeypatch: pytest.MonkeyPatch,
        preformat_payloads: str,
    ) -> None:
        request_ids: list[str] = []

        async def handle(request: web.Request) -> web.Response:
            await request.read()
            request_ids.append(request.headers["X-Request-ID"])
            body = (
                {
                    "object": "chat.completion",
                    "choices": [{"message": {"role": "assistant", "content": "OK"}}],
                }
                if len(request_ids) == 1
                else [1, 2]
            )
            return web.Response(
                body=orjson.dumps(body), content_type="application/json"
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle)
        server = web.AppRunner(app)
        await server.setup()
        try:
            await web.TCPSite(server, "127.0.0.1", 0).start()
            port = server.addresses[0][1]
            monkeypatch.setenv("HF_HUB_OFFLINE", "1")
            monkeypatch.setenv("AIPERF_DATASET_PREFORMAT_PAYLOADS", preformat_payloads)
            result = await cli.run(
                f"""
                aiperf profile --model fixture --endpoint-type chat
                    --url http://127.0.0.1:{port}
                    --request-count 3 --concurrency 1 --workers-max 1
                    --tokenizer builtin --isl 8 --osl 4
                    --ui none --no-gpu-telemetry --export-level raw
            """,
                timeout=120,
            )
        finally:
            await server.cleanup()

        assert result.exit_code == 0
        assert len(request_ids) == len(set(request_ids)) == 3
        assert result.json.request_count.avg == 1
        assert result.json.error_request_count.avg == 2
        assert Counter(
            record.metadata.x_request_id for record in result.jsonl
        ) == Counter(request_ids)
        assert Counter(
            record.metadata.x_request_id for record in result.raw_records
        ) == Counter(request_ids)
        for record in result.jsonl:
            assert record.metadata.request_end_ns > record.metadata.request_start_ns
            if record.metadata.x_request_id != request_ids[0]:
                assert record.error.type == "AttributeError"
        for record in result.raw_records:
            assert record.status == 200
            assert len(record.responses) == 1
            if record.metadata.x_request_id != request_ids[0]:
                assert record.responses[0].get_json() == [1, 2]
