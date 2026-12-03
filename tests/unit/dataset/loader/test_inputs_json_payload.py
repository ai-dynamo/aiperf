# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import orjson
import pytest
from pytest import param

from aiperf.common.enums import ConversationContextMode, CreditPhase, MemoryMapFormat
from aiperf.common.environment import Environment
from aiperf.common.models import (
    ModelEndpointInfo,
    RequestInfo,
    RequestRecord,
    TextResponse,
)
from aiperf.config.flags import CLIConfig
from aiperf.dataset.loader.inputs_json import InputsJsonPayloadLoader
from aiperf.dataset.memory_map_utils import (
    MemoryMapDatasetBackingStore,
    MemoryMapDatasetClient,
    turn_from_payload_turn,
)
from aiperf.workers.inference_client import InferenceClient


@pytest.fixture
def inputs_json_file(tmp_path: Path) -> Path:
    data = {
        "data": [
            {
                "session_id": "session-001",
                "payloads": [
                    {
                        "messages": [{"role": "user", "content": "Hello"}],
                        "model": "Qwen/Qwen3-0.6B",
                        "max_tokens": 32,
                    },
                    {
                        "messages": [
                            {"role": "user", "content": "Hello"},
                            {"role": "assistant", "content": "Hi"},
                            {"role": "user", "content": "How are you?"},
                        ],
                        "model": "Qwen/Qwen3-0.6B",
                        "max_tokens": 64,
                    },
                ],
            },
            {
                "session_id": "session-002",
                "payloads": [
                    {
                        "messages": [{"role": "user", "content": "Bye"}],
                        "model": "Qwen/Qwen3-0.6B",
                    }
                ],
            },
        ]
    }
    p = tmp_path / "inputs.json"
    p.write_bytes(orjson.dumps(data))
    return p


class TestInputsJsonCanLoad:
    def test_can_load_with_data_key(self):
        assert InputsJsonPayloadLoader.can_load(
            data={"data": [{"session_id": "s", "payloads": [{}]}]}
        )

    def test_rejects_non_dict_data(self):
        assert not InputsJsonPayloadLoader.can_load(data={"data": "not a list"})

    def test_rejects_missing_payloads_key(self):
        assert not InputsJsonPayloadLoader.can_load(
            data={"data": [{"session_id": "s"}]}
        )

    def test_can_load_from_file(self, inputs_json_file: Path):
        assert InputsJsonPayloadLoader.can_load(filename=inputs_json_file)

    def test_rejects_empty_dict(self):
        assert not InputsJsonPayloadLoader.can_load(data={})


class TestInputsJsonLoad:
    def test_load_preserves_session_ids_and_turns(
        self, inputs_json_file: Path, default_cfg: CLIConfig
    ):
        loader = InputsJsonPayloadLoader(filename=inputs_json_file, cfg=default_cfg)
        data = loader.load_dataset()
        assert set(data.keys()) == {"session-001", "session-002"}
        assert len(data["session-001"][0].payloads) == 2
        assert len(data["session-002"][0].payloads) == 1

    def test_convert_produces_raw_payload_turns(
        self, inputs_json_file: Path, default_cfg: CLIConfig
    ):
        loader = InputsJsonPayloadLoader(filename=inputs_json_file, cfg=default_cfg)
        conversations = loader.convert_to_conversations(loader.load_dataset())
        assert len(conversations) == 2
        conv = next(c for c in conversations if c.session_id == "session-001")
        assert conv.context_mode == ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES
        assert len(conv.turns) == 2
        for turn in conv.turns:
            assert turn.raw_payload is not None
            assert "messages" in turn.raw_payload
            assert turn.model == "Qwen/Qwen3-0.6B"

    @pytest.mark.parametrize(
        "request_fields",
        [
            param({"input": "evidence", "questions": [{"type": "predicate", "instructions": "Useful?"}]}, id="decisions"),
            param({"state": "evidence", "questions": {"q": {"type": "noul", "instructions": "Useful?"}}}, id="systemone"),
            param({"messages": [{"role": "user", "content": "Hello"}]}, id="chat"),
        ],
    )  # fmt: skip
    def test_each_raw_turn_preserves_requested_model(
        self, tmp_path: Path, request_fields: dict[str, Any]
    ) -> None:
        payloads = [
            {**request_fields, "model": "jev-preview"},
            dict(request_fields),
            {**request_fields, "model": "local/模型"},
        ]
        data = {
            "data": [
                {"session_id": "first", "payloads": payloads},
                {"session_id": "second", "payloads": list(reversed(payloads))},
            ]
        }
        path = tmp_path / "inputs.json"
        original = orjson.dumps(data)
        path.write_bytes(original)
        loader = InputsJsonPayloadLoader(filename=path)
        conversations = loader.convert_to_conversations(loader.load_dataset())

        assert [turn.model for turn in conversations[0].turns] == [
            "jev-preview",
            None,
            "local/模型",
        ]
        assert [turn.model for turn in conversations[1].turns] == [
            "local/模型",
            None,
            "jev-preview",
        ]
        for conversation, session in zip(conversations, data["data"], strict=True):
            assert all(turn.source_kind is None for turn in conversation.turns)
            assert [turn.raw_payload for turn in conversation.turns] == session[
                "payloads"
            ]
        assert path.read_bytes() == original

    @pytest.mark.parametrize(
        "model",
        [
            param(None, id="null"),
            param("", id="empty"),
            param(True, id="boolean"),
            param(42, id="integer"),
            param(1.5, id="float"),
            param([], id="array"),
            param({}, id="object"),
        ],
    )  # fmt: skip
    def test_invalid_raw_model_does_not_become_turn_metadata(
        self, tmp_path: Path, model: Any
    ) -> None:
        payload = {"model": model, "messages": []}
        path = tmp_path / "inputs.json"
        path.write_bytes(
            orjson.dumps({"data": [{"session_id": "s", "payloads": [payload]}]})
        )
        loader = InputsJsonPayloadLoader(filename=path)
        turn = loader.convert_to_conversations(loader.load_dataset())[0].turns[0]

        assert turn.model is None
        assert turn.source_kind is None
        assert turn.raw_payload == payload

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "requested_model,expected",
        [
            param("jev-preview", "jev-preview", id="payload-model"),
            param(None, "jev-latest", id="configured-fallback"),
        ],
    )  # fmt: skip
    async def test_raw_turn_model_survives_payload_mmap_and_record_enrichment(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        requested_model: str | None,
        expected: str,
    ) -> None:
        payload = {"messages": [{"role": "user", "content": "Hello"}]}
        if requested_model is not None:
            payload["model"] = requested_model
        path = tmp_path / "inputs.json"
        await asyncio.to_thread(
            path.write_bytes,
            orjson.dumps({"data": [{"session_id": "s", "payloads": [payload]}]}),
        )
        loader = InputsJsonPayloadLoader(filename=path)
        dataset = await asyncio.to_thread(loader.load_dataset)
        conversation = loader.convert_to_conversations(dataset)[0]
        monkeypatch.setattr(Environment.DATASET, "MMAP_BASE_PATH", tmp_path)
        store = MemoryMapDatasetBackingStore(
            benchmark_id="loader-model", format=MemoryMapFormat.PAYLOAD_BYTES
        )
        assert store._data_path.is_relative_to(tmp_path)
        await store.initialize()
        try:
            await store.add_conversation("s", conversation)
            await store.finalize()
            metadata = store.get_client_metadata()
            mapped = await asyncio.to_thread(
                MemoryMapDatasetClient,
                metadata.data_file_path,
                metadata.index_file_path,
            )
            try:
                entry = await asyncio.to_thread(mapped.get_payload_turn, "s", 0)
                assert entry is not None
                turns = [turn_from_payload_turn(entry)]
            finally:
                await asyncio.to_thread(mapped.close)
        finally:
            await store.stop()
        model_endpoint = ModelEndpointInfo(
            models={
                "models": [{"name": "jev-latest"}],
                "model_selection_strategy": "round_robin",
            },
            endpoint={"type": "chat"},
        )
        client = InferenceClient(
            model_endpoint=model_endpoint, service_id="loader-test"
        )
        request_info = RequestInfo(
            model_endpoint=model_endpoint,
            source_kind=turns[-1].source_kind,
            turns=turns,
            turn_index=0,
            credit_num=0,
            credit_phase=CreditPhase.PROFILING,
            conversation_id="s",
            x_request_id="request-id",
            x_correlation_id="correlation-id",
            payload_bytes=orjson.dumps(payload),
        )
        wire_response = TextResponse(perf_ns=1, text='{"model":"resolved-revision"}')
        monkeypatch.setattr(
            client,
            "_send_request_internal",
            AsyncMock(return_value=RequestRecord(responses=[wire_response])),
        )

        record = await client.send_request(request_info)

        assert record.model_name == expected
        assert record.request_info is not request_info
        assert record.request_info.source_kind is None
        assert record.request_info.payload_bytes == orjson.dumps(payload)
        assert record.responses[0].get_json()["model"] == "resolved-revision"
