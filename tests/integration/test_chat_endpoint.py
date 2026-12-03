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

    @pytest.mark.parametrize(
        "dataset_type,preformat_payloads,explicit_tokenizer,spawn_child",
        [
            pytest.param(
                "dag_jsonl", "true", False, True, id="preformatted-session-child"
            ),
            pytest.param("inputs_json", "true", False, False, id="raw-preformatted"),
            pytest.param("inputs_json", "false", False, False, id="inputs-unformatted"),
            pytest.param(
                "raw_payload", "false", False, False, id="raw-payload-unformatted"
            ),
            pytest.param(
                "mooncake_trace", "false", False, False, id="mixed-raw-and-formatted"
            ),
            pytest.param("dag_jsonl", "true", False, False, id="dag-preformatted"),
            pytest.param(
                "dag_jsonl", "false", False, False, id="dag-unmapped-fails-closed"
            ),
            pytest.param(
                "dag_jsonl", "false", True, False, id="dag-explicit-tokenizer"
            ),
        ],
    )
    async def test_replay_model_attribution_and_tokenizer_selection(
        self,
        cli: AIPerfCLI,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        preformat_payloads: str,
        dataset_type: str,
        explicit_tokenizer: bool,
        spawn_child: bool,
    ) -> None:
        expects_tokenizer_error = (
            dataset_type == "dag_jsonl"
            and preformat_payloads == "false"
            and not explicit_tokenizer
        )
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
        explicit_tokenizer_dir = tmp_path / "explicit tokenizer files"
        if explicit_tokenizer:
            override_tokenizer = Tokenizer(
                models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
            )
            override_tokenizer.pre_tokenizer = pre_tokenizers.Split(
                "", behavior="isolated"
            )
            await asyncio.to_thread(
                PreTrainedTokenizerFast(
                    tokenizer_object=override_tokenizer, unk_token="[UNK]"
                ).save_pretrained,
                explicit_tokenizer_dir,
            )
        request_model = (
            str(tmp_path / "missing-tokenizer")
            if expects_tokenizer_error or dataset_type == "mooncake_trace"
            else "fleet/internal-gpt2"
        )
        body = {
            "model": request_model,
            "messages": [{"role": "user", "content": "Hello"}],
        }
        dataset_dir = tmp_path / "dataset files"
        await asyncio.to_thread(dataset_dir.mkdir)
        dataset = dataset_dir / "payload.json"
        if dataset_type == "dag_jsonl":
            rows = [
                {
                    "session_id": "alias",
                    "turns": [
                        {**body, **({"spawns": ["child"]} if spawn_child else {})}
                    ],
                }
            ]
            if spawn_child:
                rows.append({"session_id": "child", "turns": [body]})
            dataset_bytes = b"\n".join(orjson.dumps(row) for row in rows) + b"\n"
        elif dataset_type == "raw_payload":
            dataset_bytes = orjson.dumps(body) + b"\n"
        elif dataset_type == "mooncake_trace":
            dataset_bytes = (
                b"\n".join(
                    orjson.dumps(row)
                    for row in [
                        {"session_id": "raw", "payload": body},
                        {"session_id": "formatted", "messages": body["messages"]},
                    ]
                )
                + b"\n"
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
            tokenizer_option = (
                f'--tokenizer "{explicit_tokenizer_dir}"' if explicit_tokenizer else ""
            )
            count_option = (
                "--num-conversations 1"
                if spawn_child
                else f"--request-count {2 if dataset_type == 'mooncake_trace' else 1}"
            )
            result = await cli.run(
                f"""
                aiperf profile --model "{tokenizer_dir}" --endpoint-type chat
                    --url http://127.0.0.1:{port}
                    --input-file "{dataset}" --custom-dataset-type {dataset_type}
                    {tokenizer_option}
                    {count_option} --concurrency 1 --workers-max 1
                    --ui none --no-gpu-telemetry --export-level raw
                """,
                timeout=120,
                assert_success=not expects_tokenizer_error,
            )
        finally:
            await server.cleanup()

        assert result.exit_code == (1 if expects_tokenizer_error else 0)
        expected_count = 2 if spawn_child or dataset_type == "mooncake_trace" else 1
        expected_payloads = [
            {**body, **({"stream": False} if dataset_type == "dag_jsonl" else {})}
        ] * expected_count
        if dataset_type == "mooncake_trace":
            expected_payloads = [
                body,
                {
                    "model": str(tokenizer_dir),
                    "messages": body["messages"],
                    "stream": False,
                },
            ]
        assert Counter(
            orjson.dumps(payload, option=orjson.OPT_SORT_KEYS) for payload in seen
        ) == Counter(
            orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)
            for payload in expected_payloads
        )
        if expects_tokenizer_error:
            output = result.stdout + result.stderr + (result.log or "")
            assert "All 1 inference request(s) failed" in output
            assert "TokenizerError" in output
            assert request_model in output
            return
        assert len(result.raw_records) == expected_count
        assert Counter(
            record.payload["model"] for record in result.raw_records
        ) == Counter(payload["model"] for payload in expected_payloads)
        for record in result.raw_records:
            assert record.responses[0].get_json()["model"] == "resolved-fixture"
        if spawn_child:
            root, child = sorted(
                result.raw_records, key=lambda record: record.metadata.agent_depth
            )
            assert (root.metadata.agent_depth, child.metadata.agent_depth) == (0, 1)
            assert (
                child.metadata.parent_correlation_id == root.metadata.x_correlation_id
            )
        assert result.json.request_count.avg == expected_count
        assert result.json.error_request_count is None
        expected_input, expected_output = (5, 2) if explicit_tokenizer else (1, 1)
        assert result.json.input_sequence_length.avg == expected_input
        assert result.json.output_sequence_length.avg == expected_output

    @pytest.mark.parametrize(
        "request_id_field,preformat_payloads,wire_model_configured,authored_secondary",
        [
            pytest.param(None, "false", True, False, id="configured-wire-no-injection"),
            pytest.param("rid", "false", True, False, id="configured-wire-rid-injection"),
            pytest.param("model", "false", True, False, id="configured-wire-model-injection"),
            pytest.param(None, "false", False, False, id="unmapped-wire-primary-unformatted"),
            pytest.param(None, "false", False, True, id="unmapped-wire-secondary-unformatted"),
            pytest.param(None, "true", False, False, id="unmapped-wire-primary-preformatted"),
            pytest.param(None, "true", False, True, id="unmapped-wire-secondary-preformatted"),
        ],
    )  # fmt: skip
    async def test_formatted_model_tokenizer_is_independent_of_request_id_injection(
        self,
        cli: AIPerfCLI,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        request_id_field: str | None,
        preformat_payloads: str,
        wire_model_configured: bool,
        authored_secondary: bool,
    ) -> None:
        monkeypatch.setattr(
            "tests.integration.conftest._needs_tokenizer", lambda args: False
        )
        primary_model = str(tmp_path / "primary-tokenizer")
        secondary_model = str(tmp_path / "secondary-tokenizer")
        authored_model = secondary_model if authored_secondary else primary_model
        formatted_model = (
            secondary_model
            if wire_model_configured
            else str(tmp_path / "unmapped-serving-alias")
        )
        for model, pre_tokenizer in (
            (primary_model, pre_tokenizers.Whitespace()),
            (secondary_model, pre_tokenizers.Split("", behavior="isolated")),
        ):
            tokenizer = Tokenizer(
                models.WordLevel({"[UNK]": 0, "Hello": 1, "OK": 2}, unk_token="[UNK]")
            )
            tokenizer.pre_tokenizer = pre_tokenizer
            await asyncio.to_thread(
                PreTrainedTokenizerFast(
                    tokenizer_object=tokenizer, unk_token="[UNK]"
                ).save_pretrained,
                model,
            )
        dataset = tmp_path / "payload.jsonl"
        await asyncio.to_thread(
            dataset.write_bytes,
            orjson.dumps(
                {
                    "session_id": "formatted-model",
                    "turns": [
                        {
                            "model": authored_model,
                            "messages": [{"role": "user", "content": "Hello"}],
                            "extra": {"model": formatted_model},
                        }
                    ],
                }
            )
            + b"\n",
        )
        seen = []

        async def handle(request: web.Request) -> web.Response:
            seen.append(await request.json(loads=orjson.loads))
            return web.Response(
                body=orjson.dumps(
                    {
                        "model": "resolved-fixture",
                        "object": "chat.completion",
                        "choices": [
                            {"message": {"role": "assistant", "content": "OK"}}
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
            if request_id_field is None:
                monkeypatch.delenv("AIPERF_ENDPOINT_REQUEST_ID_FIELD", raising=False)
            else:
                monkeypatch.setenv("AIPERF_ENDPOINT_REQUEST_ID_FIELD", request_id_field)
            result = await cli.run(
                f"""
                aiperf profile --model "{primary_model},{secondary_model}" --endpoint-type chat
                    --url http://127.0.0.1:{port}
                    --input-file "{dataset}" --custom-dataset-type dag_jsonl
                    --request-count 1 --concurrency 1 --workers-max 1
                    --ui none --no-gpu-telemetry --export-level raw
                """,
                timeout=120,
            )
        finally:
            await server.cleanup()

        assert len(seen) == len(result.raw_records) == 1
        record = result.raw_records[0]
        expected_payload = {
            "model": formatted_model,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        }
        if request_id_field is not None:
            expected_payload = {
                **expected_payload,
                request_id_field: record.metadata.x_request_id,
            }
        assert seen == [expected_payload]
        assert record.payload == expected_payload
        assert result.json.request_count.avg == 1
        assert result.json.error_request_count is None
        expected_input, expected_output = (
            (5, 2) if wire_model_configured or authored_secondary else (1, 1)
        )
        assert result.json.input_sequence_length.avg == expected_input
        assert result.json.output_sequence_length.avg == expected_output

    @pytest.mark.parametrize(
        "base_path,custom_endpoint,expected_path",
        [
            pytest.param(
                "/v1/chat/completions/", None, "/v1/chat/completions",
                id="complete-url-trailing-slash",
            ),
            pytest.param(
                "/tenant/chat", "/chat/", "/tenant/chat/chat/",
                id="custom-trailing-slash-legacy-suffix",
            ),
        ],
    )  # fmt: skip
    async def test_chat_url_preserves_legacy_paths_for_readiness_and_requests(
        self,
        cli: AIPerfCLI,
        monkeypatch: pytest.MonkeyPatch,
        base_path: str,
        custom_endpoint: str | None,
        expected_path: str,
    ) -> None:
        seen = []

        async def handle(request: web.Request) -> web.Response:
            seen.append((request.path, await request.json(loads=orjson.loads)))
            return web.Response(
                body=orjson.dumps(
                    {
                        "id": "chatcmpl-fixture",
                        "created": 1,
                        "model": "fixture",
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
        app.router.add_post(expected_path, handle)
        server = web.AppRunner(app)
        await server.setup()
        try:
            await web.TCPSite(server, "127.0.0.1", 0).start()
            port = server.addresses[0][1]
            monkeypatch.setenv("HF_HUB_OFFLINE", "1")
            monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
            monkeypatch.delenv("AIPERF_ENDPOINT_REQUEST_ID_FIELD", raising=False)
            custom_endpoint_option = (
                f"--custom-endpoint {custom_endpoint}" if custom_endpoint else ""
            )
            result = await cli.run(
                f"""
                aiperf profile --model fixture --endpoint-type chat
                    --url http://127.0.0.1:{port}{base_path}
                    {custom_endpoint_option}
                    --wait-for-model-timeout 10 --wait-for-model-mode inference
                    --request-count 1 --concurrency 1 --workers-max 1
                    --tokenizer builtin --isl 8 --osl 4
                    --ui none --no-gpu-telemetry
                """,
                timeout=120,
            )
        finally:
            await server.cleanup()

        assert [path for path, _ in seen] == [expected_path] * 2
        assert seen[0][1]["messages"] == [{"role": "user", "content": "Lo"}]
        assert seen[0][1]["max_tokens"] == 1
        assert seen[1][1]["max_completion_tokens"] == 4
        assert result.json.request_count.avg == 1
        assert result.json.error_request_count is None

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
