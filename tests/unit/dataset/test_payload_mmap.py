# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import orjson
import pytest

from aiperf.common.enums import MemoryMapFormat
from aiperf.common.environment import Environment
from aiperf.common.models import Conversation, Turn
from aiperf.dataset.memory_map_utils import (
    MemoryMapDatasetBackingStore,
    MemoryMapDatasetClient,
    MemoryMapDatasetClientStore,
    PayloadOffset,
    turn_from_payload_turn,
)


def _make_raw_conversation(
    session_id: str,
    payloads: list[dict],
) -> Conversation:
    """Create a conversation where every turn has a raw_payload."""
    turns = [Turn(role="user", raw_payload=p) for p in payloads]
    return Conversation(session_id=session_id, turns=turns)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scalar_depth,accepted",
    [
        pytest.param(254, True, id="payload-root-depth-254"),
        pytest.param(255, False, id="payload-root-depth-255"),
    ],
)
async def test_payload_mmap_encoder_depth_includes_input_json_wrappers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scalar_depth: int,
    accepted: bool,
) -> None:
    """The local encoder counts depth from the complete request root at zero."""
    nested = 0
    # The input array and part object put the json value at depth three.
    for _ in range(scalar_depth - 3):
        nested = {"next": nested}
    payload = {
        "model": "fixture",
        "input": [{"type": "input_json", "json": nested}],
        "questions": [{"type": "predicate", "instructions": "Useful?"}],
    }
    monkeypatch.setattr(Environment.DATASET, "MMAP_BASE_PATH", tmp_path)
    store = MemoryMapDatasetBackingStore(
        benchmark_id="encoder-depth", format=MemoryMapFormat.PAYLOAD_BYTES
    )
    await store.initialize()
    try:
        conversation = _make_raw_conversation("session", [payload])
        if not accepted:
            with pytest.raises(orjson.JSONEncodeError, match="Recursion limit reached"):
                await store.add_conversation("session", conversation)
            return
        await store.add_conversation("session", conversation)
        await store.finalize()
        metadata = store.get_client_metadata()
        client = await asyncio.to_thread(
            MemoryMapDatasetClient, metadata.data_file_path, metadata.index_file_path
        )
        try:
            encoded = await asyncio.to_thread(client.get_payload_bytes, "session", 0)
            assert encoded == orjson.dumps(payload)
        finally:
            await asyncio.to_thread(client.close)
    finally:
        await store.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,expected_model",
    [
        pytest.param({"model": "primary"}, "primary", id="wire-model-before-authored"),
        pytest.param({}, "secondary", id="missing-wire-model"),
        pytest.param({"model": ""}, "secondary", id="empty-wire-model"),
        pytest.param({"model": None}, "secondary", id="null-wire-model"),
        pytest.param({"model": False}, "secondary", id="boolean-wire-model"),
        pytest.param({"model": 12}, "secondary", id="numeric-wire-model"),
    ],
)
async def test_payload_index_preserves_effective_wire_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict,
    expected_model: str,
) -> None:
    monkeypatch.setattr(Environment.DATASET, "MMAP_BASE_PATH", tmp_path)
    store = MemoryMapDatasetBackingStore(
        benchmark_id="wire_model", format=MemoryMapFormat.PAYLOAD_BYTES
    )
    await store.initialize()
    try:
        conversation = Conversation(
            session_id="session",
            turns=[Turn(model="secondary", raw_payload=payload)],
        )
        await store.add_conversation("session", conversation)
        await store.finalize()
        metadata = store.get_client_metadata()
        client = MemoryMapDatasetClient(
            metadata.data_file_path, metadata.index_file_path
        )
        try:
            entry = client.get_payload_turn("session", 0)
            assert entry is not None
            assert client.index.payload_offsets["session"][0].model == expected_model
            assert entry.model == expected_model
            expected_hint = "secondary" if expected_model != "secondary" else None
            assert entry.tokenizer_model_name == expected_hint
            assert (
                client.index.payload_offsets["session"][0].tokenizer_model_name
                == expected_hint
            )
            assert turn_from_payload_turn(entry).model == "secondary"
            assert conversation.turns[0].model == "secondary"
        finally:
            client.close()
    finally:
        await store.stop()


@pytest.mark.asyncio
async def test_payload_mmap_round_trip(tmp_path, monkeypatch):
    """Test writing and reading payload bytes through the mmap backing store."""
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))

    store = MemoryMapDatasetBackingStore(
        benchmark_id="test_payload", format=MemoryMapFormat.PAYLOAD_BYTES
    )
    await store.initialize()

    payload_1 = {"messages": [{"role": "user", "content": "Hello"}], "model": "gpt-4"}
    payload_2 = {"messages": [{"role": "user", "content": "World"}], "model": "gpt-4"}

    conv1 = _make_raw_conversation("conv-1", [payload_1, payload_2])

    await store.add_conversation("conv-1", conv1)
    await store.finalize()

    metadata = store.get_client_metadata()
    client = MemoryMapDatasetClient(
        metadata.data_file_path,
        metadata.index_file_path,
    )

    # Check payload bytes for conv-1
    pb0 = client.get_payload_bytes("conv-1", 0)
    assert pb0 is not None
    assert orjson.loads(pb0) == payload_1

    pb1 = client.get_payload_bytes("conv-1", 1)
    assert pb1 is not None
    assert orjson.loads(pb1) == payload_2

    # Out of range
    assert client.get_payload_bytes("conv-1", 99) is None

    # Non-existent conversation
    assert client.get_payload_bytes("conv-999", 0) is None

    client.close()
    await store.stop()


@pytest.mark.asyncio
async def test_conversation_format_returns_none_for_payload_bytes(
    tmp_path, monkeypatch
):
    """When format is CONVERSATION, get_payload_bytes returns None."""
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))

    store = MemoryMapDatasetBackingStore(benchmark_id="test_no_payload")
    await store.initialize()

    conv = Conversation(session_id="conv-1", turns=[Turn(role="user")])
    await store.add_conversation("conv-1", conv)
    await store.finalize()

    metadata = store.get_client_metadata()
    client = MemoryMapDatasetClient(
        metadata.data_file_path,
        metadata.index_file_path,
    )

    assert client.get_payload_bytes("conv-1", 0) is None
    # Conversation format still works
    conversation = client.get_conversation("conv-1")
    assert conversation.session_id == "conv-1"

    client.close()
    await store.stop()


@pytest.mark.asyncio
async def test_concurrent_conversation_reads_do_not_share_mmap_cursor(
    tmp_path, monkeypatch
):
    """Executor reads use independent slices instead of the mmap file position."""
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))
    store = MemoryMapDatasetBackingStore(benchmark_id="test_concurrent_reads")
    await store.initialize()
    await store.add_conversation(
        "conv-1", Conversation(session_id="conv-1", turns=[Turn(role="user")])
    )
    await store.add_conversation(
        "conv-2", Conversation(session_id="conv-2", turns=[Turn(role="user")])
    )
    await store.finalize()

    metadata = store.get_client_metadata()
    client = MemoryMapDatasetClient(
        metadata.data_file_path,
        metadata.index_file_path,
    )

    original_mmap = client.data_mmap
    raw_data = bytes(original_mmap[:])
    read_barrier = Barrier(2)

    class ConcurrentSliceProbe:
        def __getitem__(self, key: slice) -> bytes:
            read_barrier.wait(timeout=5)
            return raw_data[key]

        def seek(self, offset: int) -> None:
            raise AssertionError(f"shared mmap cursor seek attempted: {offset}")

        def read(self, size: int) -> bytes:
            raise AssertionError(f"shared mmap cursor read attempted: {size}")

    client.data_mmap = ConcurrentSliceProbe()
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(client.get_conversation, ("conv-1", "conv-2")))
    finally:
        client.data_mmap = original_mmap

    assert [conversation.session_id for conversation in results] == [
        "conv-1",
        "conv-2",
    ]
    client.close()
    await store.stop()


@pytest.mark.asyncio
async def test_client_store_get_payload_bytes(tmp_path, monkeypatch):
    """Test MemoryMapDatasetClientStore.get_payload_bytes async wrapper."""
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))

    store = MemoryMapDatasetBackingStore(
        benchmark_id="test_client_payload", format=MemoryMapFormat.PAYLOAD_BYTES
    )
    await store.initialize()

    payload = {"messages": [{"role": "user", "content": "test"}]}
    conv = _make_raw_conversation("conv-1", [payload])
    await store.add_conversation("conv-1", conv)
    await store.finalize()

    metadata = store.get_client_metadata()
    client_store = MemoryMapDatasetClientStore(client_metadata=metadata)
    await client_store.initialize()

    result = await client_store.get_payload_bytes("conv-1", 0)
    assert result is not None
    assert orjson.loads(result) == payload

    result_none = await client_store.get_payload_bytes("conv-1", 99)
    assert result_none is None

    await client_store.stop()
    await store.stop()


@pytest.mark.asyncio
async def test_payload_bytes_format_multi_conversation(tmp_path, monkeypatch):
    """Test multiple conversations in payload_bytes format."""
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))

    store = MemoryMapDatasetBackingStore(
        benchmark_id="test_multi", format=MemoryMapFormat.PAYLOAD_BYTES
    )
    await store.initialize()

    p1 = {"messages": [{"role": "user", "content": "a"}]}
    p2 = {"messages": [{"role": "user", "content": "b"}]}
    p3 = {"messages": [{"role": "user", "content": "c"}]}

    conv1 = _make_raw_conversation("conv-1", [p1, p2])
    conv2 = _make_raw_conversation("conv-2", [p3])

    await store.add_conversation("conv-1", conv1)
    await store.add_conversation("conv-2", conv2)
    await store.finalize()

    metadata = store.get_client_metadata()
    client = MemoryMapDatasetClient(
        metadata.data_file_path,
        metadata.index_file_path,
    )

    assert client.index.format == MemoryMapFormat.PAYLOAD_BYTES
    assert orjson.loads(client.get_payload_bytes("conv-1", 0)) == p1
    assert orjson.loads(client.get_payload_bytes("conv-1", 1)) == p2
    assert orjson.loads(client.get_payload_bytes("conv-2", 0)) == p3

    client.close()
    await store.stop()


@pytest.mark.asyncio
async def test_get_conversation_raises_for_payload_bytes_format(tmp_path, monkeypatch):
    """PAYLOAD_BYTES stores cannot serve full Conversations."""
    from aiperf.common.exceptions import MemoryMapSerializationError

    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))

    store = MemoryMapDatasetBackingStore(
        benchmark_id="test_conv_raises", format=MemoryMapFormat.PAYLOAD_BYTES
    )
    await store.initialize()
    conv = _make_raw_conversation("conv-1", [{"messages": []}])
    await store.add_conversation("conv-1", conv)
    await store.finalize()

    metadata = store.get_client_metadata()
    client = MemoryMapDatasetClient(
        metadata.data_file_path,
        metadata.index_file_path,
    )

    with pytest.raises(MemoryMapSerializationError, match="payload_bytes"):
        client.get_conversation("conv-1")

    client.close()
    await store.stop()


@pytest.mark.asyncio
async def test_client_store_get_payload_bytes_requires_initialize(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))

    store = MemoryMapDatasetBackingStore(
        benchmark_id="test_uninit", format=MemoryMapFormat.PAYLOAD_BYTES
    )
    await store.initialize()
    conv = _make_raw_conversation("conv-1", [{"messages": []}])
    await store.add_conversation("conv-1", conv)
    await store.finalize()

    client_store = MemoryMapDatasetClientStore(
        client_metadata=store.get_client_metadata()
    )
    # initialize() intentionally NOT called.
    with pytest.raises(RuntimeError, match="not initialized"):
        await client_store.get_payload_bytes("conv-1", 0)

    await store.stop()


@pytest.mark.asyncio
async def test_adopt_existing_files_rejects_double_adoption(tmp_path, monkeypatch):
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))

    store = MemoryMapDatasetBackingStore(benchmark_id="test_adopt_twice")
    store._data_path.parent.mkdir(parents=True, exist_ok=True)
    store._data_path.write_bytes(b"DATA")
    store._index_path.write_bytes(b"IDX")

    store.adopt_existing_files(session_ids=["s1"], total_size_bytes=4)
    with pytest.raises(RuntimeError, match="already-finalized"):
        store.adopt_existing_files(session_ids=["s1"], total_size_bytes=4)

    await store.stop()


@pytest.mark.asyncio
async def test_adopt_existing_files_requires_files_on_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))

    store = MemoryMapDatasetBackingStore(benchmark_id="test_adopt_missing")

    with pytest.raises(FileNotFoundError, match="requires both files"):
        store.adopt_existing_files(session_ids=["s1"], total_size_bytes=4)


@pytest.mark.asyncio
async def test_adopt_existing_files_compress_only_uses_zst_paths(tmp_path, monkeypatch):
    """Cache HIT restore writes .zst only; adopt must not require uncompressed paths."""
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))

    store = MemoryMapDatasetBackingStore(
        benchmark_id="test_adopt_zst", compress_only=True
    )
    store._compressed_data_path.parent.mkdir(parents=True, exist_ok=True)
    store._compressed_data_path.write_bytes(b"ZDATA")
    store._compressed_index_path.write_bytes(b"ZIDX")
    assert not store._data_path.exists()
    assert not store._index_path.exists()

    store.adopt_existing_files(
        session_ids=["s1"], total_size_bytes=100, compressed_size_bytes=5
    )
    assert store._finalized is True
    assert store._compressed_size == 5

    await store.stop()


@pytest.mark.asyncio
async def test_adopt_existing_files_compress_only_missing_zst_raises(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))

    store = MemoryMapDatasetBackingStore(
        benchmark_id="test_adopt_zst_missing", compress_only=True
    )
    with pytest.raises(FileNotFoundError, match=r"dataset\.dat\.zst"):
        store.adopt_existing_files(session_ids=["s1"], total_size_bytes=4)


@pytest.mark.asyncio
async def test_payload_mmap_persists_turn_scalars(tmp_path, monkeypatch):
    """PAYLOAD_BYTES index must round-trip max_tokens, timestamp, source_kind,
    and audio_duration_seconds.

    Turn scalars live outside the wire body for some loaders (e.g. mooncake
    ``output_length`` / ``timestamp``, SPEED-Bench and Weka ``source_kind``,
    self-reported ``audio_duration_seconds`` for custom ASR datasets).
    Persisting them on PayloadOffset keeps OSL-mismatch, schedule-lag, and
    audio-duration/RTFx metrics alive on the verbatim path, and keeps each
    record attributable to the dataset row it came from -- without it a
    per-category split collapses to a single run-level label.
    """
    from aiperf.dataset.memory_map_utils import (
        max_tokens_from_wire_payload,
        turn_from_payload_turn,
    )

    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))

    store = MemoryMapDatasetBackingStore(
        benchmark_id="test_payload_scalars", format=MemoryMapFormat.PAYLOAD_BYTES
    )
    await store.initialize()

    # Wire body omits max_tokens; scalar comes only from Turn.max_tokens.
    payload = {"messages": [{"role": "user", "content": "hi"}], "model": "m"}
    conv = Conversation(
        session_id="conv-1",
        turns=[
            Turn(
                role="user",
                raw_payload=payload,
                model="m",
                max_tokens=128,
                timestamp=42.5,
                source_kind="coding",
                audio_duration_seconds=30.0,
            )
        ],
    )
    await store.add_conversation("conv-1", conv)
    await store.finalize()

    metadata = store.get_client_metadata()
    client = MemoryMapDatasetClient(
        metadata.data_file_path,
        metadata.index_file_path,
    )

    entry = client.get_payload_turn("conv-1", 0)
    assert entry is not None
    assert entry.model == "m"
    assert entry.max_tokens == 128
    assert entry.timestamp == 42.5
    assert entry.source_kind == "coding"
    assert entry.audio_duration_seconds == 30.0
    assert orjson.loads(entry.payload_bytes) == payload

    turn = turn_from_payload_turn(entry)
    assert turn.model == "m"
    assert turn.max_tokens == 128
    assert turn.timestamp == 42.5
    assert turn.source_kind == "coding"
    assert turn.audio_duration_seconds == 30.0
    assert turn.raw_payload == payload

    # Wire-JSON fallback recovers max_tokens when index scalars are absent
    # (legacy PayloadOffset with only offset/size).
    legacy = PayloadOffset(offset=0, size=0)
    assert legacy.model is None
    assert legacy.tokenizer_model_name is None
    assert legacy.max_tokens is None
    assert legacy.source_kind is None
    assert legacy.audio_duration_seconds is None
    assert (
        max_tokens_from_wire_payload({"max_completion_tokens": 16, "messages": []})
        == 16
    )
    assert max_tokens_from_wire_payload({"max_output_tokens": 8}) == 8
    assert max_tokens_from_wire_payload({"max_tokens": 0}) is None

    client.close()
    await store.stop()


@pytest.mark.parametrize(
    "hint,valid",
    [(None, True), ("secondary", True), ("", False), (False, False), (7, False)],
)
def test_payload_tokenizer_hint_accepts_only_nonempty_model_names(
    hint: object, valid: bool
) -> None:
    if valid:
        assert (
            PayloadOffset(
                offset=0, size=0, tokenizer_model_name=hint
            ).tokenizer_model_name
            == hint
        )
    else:
        with pytest.raises(ValueError):
            PayloadOffset(offset=0, size=0, tokenizer_model_name=hint)


@pytest.mark.asyncio
async def test_payload_mmap_persists_sequence_count(tmp_path, monkeypatch):
    """The index counts sequences at build time, so the worker can restore
    them after stripping payload bytes without decoding each request."""
    from aiperf.dataset.memory_map_utils import PayloadOffset

    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))
    store = MemoryMapDatasetBackingStore(
        benchmark_id="test_payload_choices", format=MemoryMapFormat.PAYLOAD_BYTES
    )
    await store.initialize()
    payloads = [{"prompt": ["a", "b"], "n": 2}, {"messages": [], "model": "m"}]
    conv = Conversation(
        session_id="conv-1",
        turns=[Turn(role="user", raw_payload=p) for p in payloads],
    )
    await store.add_conversation("conv-1", conv)
    await store.finalize()

    metadata = store.get_client_metadata()
    client = MemoryMapDatasetClient(metadata.data_file_path, metadata.index_file_path)
    assert [client.get_payload_turn("conv-1", i).num_choices for i in (0, 1)] == [
        4,
        1,
    ]
    assert PayloadOffset(offset=0, size=0).num_choices == 1

    client.close()
    await store.stop()


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_payload_offset_audio_duration_seconds_rejects_non_positive_or_non_finite(
    value,
):
    from aiperf.dataset.memory_map_utils import PayloadOffset

    with pytest.raises(ValueError):
        PayloadOffset(offset=0, size=0, audio_duration_seconds=value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fmt", [MemoryMapFormat.CONVERSATION, MemoryMapFormat.PAYLOAD_BYTES]
)  # fmt: skip
async def test_add_conversations_shares_one_write_across_small_conversations(
    tmp_path, monkeypatch, fmt
):
    """A batch of small conversations is one write and still reads back."""
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))
    store = MemoryMapDatasetBackingStore(benchmark_id=f"test_batch_{fmt}", format=fmt)
    await store.initialize()
    payloads = {f"conv-{i}": [{"i": i}, {"text": "x" * i}] for i in range(200)}
    writes = []
    original_write = store._write_bytes

    async def record_write(data: bytes) -> None:
        writes.append(data)
        await original_write(data)

    monkeypatch.setattr(store, "_write_bytes", record_write)
    await store.add_conversations(
        {sid: _make_raw_conversation(sid, turns) for sid, turns in payloads.items()}
    )
    await store.finalize()
    assert len(writes) == 1

    metadata = store.get_client_metadata()
    client = MemoryMapDatasetClient(metadata.data_file_path, metadata.index_file_path)
    try:
        assert client.index.conversation_ids == list(payloads)
        for sid, turns in payloads.items():
            if fmt == MemoryMapFormat.PAYLOAD_BYTES:
                for index, payload in enumerate(turns):
                    assert orjson.loads(client.get_payload_bytes(sid, index)) == payload
            else:
                conversation = client.get_conversation(sid)
                assert [turn.raw_payload for turn in conversation.turns] == turns
    finally:
        client.close()
        await store.stop()
