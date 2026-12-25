# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded JSON serialization preserves bytes and yields during real encoding."""

import asyncio
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import orjson
import pytest
import zstandard
from pytest import param

from aiperf.common.enums import MemoryMapFormat
from aiperf.common.models import Conversation, InputsFile, SessionPayloads, Turn
from aiperf.common.models.model_endpoint_info import ModelEndpointInfo
from aiperf.config.artifacts import OutputDefaults
from aiperf.dataset import json_stream
from aiperf.dataset.dataset_manager import DatasetManager
from aiperf.dataset.json_stream import (
    _CHUNK_SIZE,
    _STRING_CHARS,
    iter_json_bytes,
    iter_record_chunks,
    json_parts,
)
from aiperf.dataset.memory_map_utils import (
    MemoryMapDatasetBackingStore,
    MemoryMapDatasetIndex,
)


@pytest.mark.parametrize("pretty", [False, True])
@pytest.mark.parametrize(
    "value",
    [
        param({"empty": [{}, [], ""], "null": None}, id="empty"),
        param([True, False, -(2**63), 2**64 - 1, 1e-7, -0.0, 1e20], id="scalars"),
        param({"text": '\"\\\n\t\x00é雪𝄞' * 20_000}, id="large-string"),
        param({"k\n" * 30_000: [1, {"x": (2, 3)}]}, id="large-key"),
        param({"rows": [{"x": i} for i in range(20_000)]}, id="many-rows"),
        param({"nested": [list(range(100_000))]}, id="batched-array"),
        param({"mixed": [0] * 1024 + [True, None, [1, 2]] * 20_000}, id="mixed-array"),
    ],
)  # fmt: skip
async def test_stream_matches_orjson(value: Any, pretty: bool) -> None:
    """Compact and indented chunks reproduce the original encoder bytes."""
    chunks = [chunk async for chunk in iter_json_bytes(value, pretty=pretty)]
    assert all(0 < len(chunk) <= _CHUNK_SIZE for chunk in chunks)
    assert b"".join(chunks) == orjson.dumps(
        value, option=orjson.OPT_INDENT_2 if pretty else 0
    )


async def test_concatenated_small_values_share_one_chunk() -> None:
    """Small turns share a thread handoff and still report their own sizes."""
    values = [{"turn": i, "text": "x" * i} for i in range(1_000)]
    sizes: list[int] = []
    chunks = [
        chunk async for chunk in iter_record_chunks(map(json_parts, values), sizes)
    ]
    encoded = [orjson.dumps(value) for value in values]
    assert len(chunks) == 1
    assert chunks[0] == b"".join(encoded)
    assert sizes == [len(data) for data in encoded]


@pytest.mark.parametrize("value", [{1: "bad key"}, "\ud800", 2**64, object()])
async def test_stream_rejects_invalid_values(value: Any) -> None:
    """Invalid JSON values retain the original encoder error type."""
    with pytest.raises(orjson.JSONEncodeError):
        _ = [chunk async for chunk in iter_json_bytes(value)]


_CYCLE_SNIPPETS: dict[str, str] = {
    "single-list": "value = []; value.append(value)",
    "fanout-list": "value = [None] * 7; value.append(value)",
    "fanout-dict": "value = {f'k{i}': i for i in range(20)}; value['self'] = value",
    "mutual-cycle": "a = [None] * 16; b = {'back': a}; a[-1] = b; value = a",
    "char-dict": "value = {'x' * 10_000: 1}; value['self'] = value",
}


@pytest.mark.parametrize(
    "kind",
    [
        param("single-list", id="single-list"),
        param("fanout-list", id="fanout-list-item-overflow"),
        param("fanout-dict", id="fanout-dict-item-overflow"),
        param("mutual-cycle", id="mutual-dict-list-cycle"),
        param("char-dict", id="dict-char-overflow-cycle"),
    ],
)  # fmt: skip
@pytest.mark.asyncio
async def test_stream_rejects_cycle(kind: str) -> None:
    """Container cycles fail cleanly in a terminable subprocess without hanging."""
    code = (
        "import asyncio, orjson\n"
        "from aiperf.dataset.json_stream import iter_json_bytes\n"
        "async def run():\n"
        f"    {_CYCLE_SNIPPETS[kind]}\n"
        "    try:\n"
        "        _ = [chunk async for chunk in iter_json_bytes(value)]\n"
        "    except orjson.JSONEncodeError as exc:\n"
        "        assert 'Recursion limit' in str(exc), str(exc)\n"
        "        return\n"
        "    raise AssertionError('Expected JSONEncodeError')\n"
        "asyncio.run(run())\n"
    )
    # The Windows selector loop cannot spawn subprocesses. Let run kill and
    # reap the child on timeout without blocking the event loop.
    proc = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


async def test_deep_indentation_keeps_native_calls_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Numeric batches stay bounded even with deeply nested indentation."""
    value = [[0] for _ in range(2100)]
    for _ in range(100):
        value = [value]
    expected = orjson.dumps(value, option=orjson.OPT_INDENT_2)
    original = orjson.dumps

    def bounded_dumps(value: Any, **kwargs: Any) -> bytes:
        data = original(value, **kwargs)
        assert len(data) <= _CHUNK_SIZE
        return data

    monkeypatch.setattr(orjson, "dumps", bounded_dumps)
    chunks = [chunk async for chunk in iter_json_bytes(value, pretty=True)]
    assert all(len(chunk) <= _CHUNK_SIZE for chunk in chunks)
    assert b"".join(chunks) == expected


@pytest.mark.parametrize("operation", ["inputs", "payload", "compressed-payload"])
async def test_large_payload_encoding_allows_heartbeats(
    operation: str,
    populated_dataset_manager: DatasetManager,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real encoding bounds every orjson call and allows heartbeat progress."""
    payloads = [
        {"text": 'é\n\\"' * 500_000, "items": list(range(10_000))},
        {"text": "end"},
    ]
    encoded_payloads = [orjson.dumps(payload) for payload in payloads]
    conversation = Conversation(
        session_id="large",
        turns=[Turn(role="user", raw_payload=payload) for payload in payloads],
    )
    manager = populated_dataset_manager
    manager.dataset = {"large": conversation}
    expected = (
        orjson.dumps(
            manager._generate_input_payloads(
                ModelEndpointInfo.from_run(manager.run)
            ).model_dump(exclude_none=True, mode="json"),
            option=orjson.OPT_INDENT_2,
        )
        if operation == "inputs"
        else b"".join(encoded_payloads)
    )
    monkeypatch.setenv("AIPERF_DATASET_MMAP_BASE_PATH", str(tmp_path))
    store = MemoryMapDatasetBackingStore(
        format=MemoryMapFormat.PAYLOAD_BYTES,
        compress_only=operation == "compressed-payload",
    )
    await store.initialize()
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    heartbeats = 0
    samples = []
    original = orjson.dumps

    def heartbeat() -> None:
        nonlocal heartbeats, handle
        heartbeats += 1
        handle = loop.call_soon(heartbeat)

    def bounded_dumps(value: Any, **kwargs: Any) -> bytes:
        assert threading.get_ident() != loop_thread
        if isinstance(value, str):
            assert len(value) <= _STRING_CHARS
        samples.append(heartbeats)
        encoded = original(value, **kwargs)
        assert len(encoded) <= _CHUNK_SIZE
        return encoded

    handle = loop.call_soon(heartbeat)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(orjson, "dumps", bounded_dumps)
            if operation == "inputs":
                await manager._generate_inputs_json_file()
            else:
                await store.add_conversation("large", conversation)
        assert samples[-1] > samples[0]
        if operation == "inputs":
            data = (
                manager.run.cfg.artifacts.dir / OutputDefaults.INPUTS_JSON_FILE
            ).read_bytes()
        else:
            await store.finalize()
            if store._compress_only:
                with (
                    store._compressed_data_path.open("rb") as file,
                    zstandard.ZstdDecompressor().stream_reader(file) as reader,
                ):
                    data = reader.read()
                index_data = zstandard.ZstdDecompressor().decompress(
                    store._compressed_index_path.read_bytes()
                )
            else:
                data = store._data_path.read_bytes()
                index_data = store._index_path.read_bytes()
            index = MemoryMapDatasetIndex.model_validate_json(index_data)
            position = 0
            for offset, encoded in zip(
                index.payload_offsets["large"], encoded_payloads, strict=True
            ):
                assert offset.offset == position
                assert offset.size == len(encoded)
                position += len(encoded)
            assert index.total_size == len(expected)
        assert data == expected
    finally:
        handle.cancel()
        await store.stop()


async def test_inputs_stream_preserves_model_serialization(
    populated_dataset_manager: DatasetManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session exports preserve omission and nested nulls outside the event loop."""
    inputs = InputsFile(data=[SessionPayloads(payloads=[{"value": None}])])
    expected = orjson.dumps(
        inputs.model_dump(exclude_none=True, mode="json"), option=orjson.OPT_INDENT_2
    )
    loop_thread = threading.get_ident()
    dump_threads = []
    original = SessionPayloads.model_dump

    def dump(self: SessionPayloads, **kwargs: Any) -> dict:
        dump_threads.append(threading.get_ident())
        return original(self, **kwargs)

    manager = populated_dataset_manager
    monkeypatch.setattr(manager, "_generate_input_payloads", lambda _: inputs)
    monkeypatch.setattr(SessionPayloads, "model_dump", dump)
    await manager._generate_inputs_json_file()
    assert len(dump_threads) == 1
    assert dump_threads[0] != loop_thread
    data = (
        manager.run.cfg.artifacts.dir / OutputDefaults.INPUTS_JSON_FILE
    ).read_bytes()
    assert data == expected


@pytest.mark.parametrize("pretty", [False, True])
async def test_small_subtree_uses_single_orjson_call(
    pretty: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Small bounded conversation payloads encode in a single native orjson call."""
    payload = {
        "session_id": "s-1",
        "payloads": [
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 64,
                "stream": True,
            }
        ],
    }
    expected = orjson.dumps(payload, option=orjson.OPT_INDENT_2 if pretty else 0)
    calls = 0
    original = orjson.dumps

    def counting_dumps(val: Any, **kwargs: Any) -> bytes:
        nonlocal calls
        calls += 1
        return original(val, **kwargs)

    monkeypatch.setattr(orjson, "dumps", counting_dumps)
    chunks = [chunk async for chunk in iter_json_bytes(payload, pretty=pretty)]
    assert calls == 1
    assert b"".join(chunks) == expected


@pytest.mark.parametrize("pretty", [False, True])
async def test_direct_fast_path_preserves_nested_pretty_indentation(
    pretty: bool,
) -> None:
    """Bounded subtrees nested inside large containers indent byte-identically."""
    value = {
        "data": [
            {
                "session_id": f"s-{i}",
                "payloads": [{"messages": [{"role": "user", "content": f"msg {i}"}]}],
            }
            for i in range(400)
        ]
    }
    expected = orjson.dumps(value, option=orjson.OPT_INDENT_2 if pretty else 0)
    chunks = [chunk async for chunk in iter_json_bytes(value, pretty=pretty)]
    assert all(0 < len(chunk) <= _CHUNK_SIZE for chunk in chunks)
    assert b"".join(chunks) == expected


@pytest.mark.parametrize("pretty", [False, True])
@pytest.mark.parametrize(
    "value",
    [
        param({"text": "\x00" * 400_000}, id="large-value"),
        param({"\x00" * 400_000: 1}, id="large-key"),
    ],
)  # fmt: skip
async def test_few_items_with_large_strings_keep_native_calls_bounded(
    value: Any, pretty: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The character budget bounds native calls even when the item count is small."""
    expected = orjson.dumps(value, option=orjson.OPT_INDENT_2 if pretty else 0)
    original = orjson.dumps

    def bounded_dumps(val: Any, **kwargs: Any) -> bytes:
        data = original(val, **kwargs)
        assert len(data) <= _CHUNK_SIZE
        return data

    monkeypatch.setattr(orjson, "dumps", bounded_dumps)
    chunks = [chunk async for chunk in iter_json_bytes(value, pretty=pretty)]
    assert all(0 < len(chunk) <= _CHUNK_SIZE for chunk in chunks)
    assert b"".join(chunks) == expected


@pytest.mark.parametrize(
    "leading_ints",
    [
        param(0, id="first-element"),
        param(1, id="after-int-direct"),
        param(300, id="after-ints-array-batch"),
    ],
)  # fmt: skip
async def test_str_subclass_with_overloaded_metaclass_eq_stays_bounded(
    leading_ints: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Custom metaclass __eq__/__hash__ matching int must not bypass chunk bounds."""

    class _EqIntMeta(type):
        def __hash__(cls) -> int:
            return hash(int)

        def __eq__(cls, other: object) -> bool:
            return other is int or super().__eq__(other)

    class _TrickyStr(str, metaclass=_EqIntMeta):
        pass

    tricky = _TrickyStr("x" * (2 * _CHUNK_SIZE))
    value = {"tokens": [0] * leading_ints + [tricky]}
    expected = orjson.dumps(value)
    original = orjson.dumps

    def bounded_dumps(val: Any, **kwargs: Any) -> bytes:
        data = original(val, **kwargs)
        assert len(data) <= _CHUNK_SIZE
        return data

    monkeypatch.setattr(orjson, "dumps", bounded_dumps)
    chunks = [chunk async for chunk in iter_json_bytes(value)]
    assert len(chunks) > 1
    assert all(0 < len(chunk) <= _CHUNK_SIZE for chunk in chunks)
    assert b"".join(chunks) == expected


async def test_small_numeric_array_payload_skips_element_stack_and_encodes_in_one_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-tokenized numeric arrays take the scalar fast path without pushing elements."""
    payload = {"input": list(range(240)), "model": "embed-v1"}
    expected = orjson.dumps(payload)
    stack: list[tuple[Any, int, int]] = []
    assert (
        json_stream._enqueue_direct_children(
            payload["input"],
            2,
            stack,
            items=241,
            chars=0,
            parents={},
            entry_stats={},
            skip_direct=set(),
        )
        == 0
    )
    assert stack == []

    calls = 0
    original = orjson.dumps

    def counting_dumps(val: Any, **kwargs: Any) -> bytes:
        nonlocal calls
        calls += 1
        return original(val, **kwargs)

    monkeypatch.setattr(orjson, "dumps", counting_dumps)
    chunks = [chunk async for chunk in iter_json_bytes(payload)]
    assert calls == 1
    assert b"".join(chunks) == expected


def test_scalar_sequence_respects_direct_depth_limit() -> None:
    """Non-empty containers at depth 32 reject direct encoding because children sit at 33."""
    assert json_stream._fits_direct_orjson([0], depth=31, skip_direct=set()) is True
    assert json_stream._fits_direct_orjson([], depth=32, skip_direct=set()) is True
    assert json_stream._fits_direct_orjson({}, depth=32, skip_direct=set()) is True
    assert json_stream._fits_direct_orjson([0], depth=32, skip_direct=set()) is False
    assert json_stream._fits_direct_orjson((0,), depth=32, skip_direct=set()) is False
    assert (
        json_stream._fits_direct_orjson({"a": 1}, depth=32, skip_direct=set()) is False
    )


@pytest.mark.parametrize(
    "inner",
    [
        param({"big": "a" * 140_000, "sibling": {"ok": [1, 2, 3]}}, id="single-big"),
        param(
            {"a": "x" * 70_000, "b": "y" * 70_000, "sibling": {"ok": [1, 2, 3]}},
            id="aggregate-chars",
        ),
    ],
)  # fmt: skip
async def test_overflowing_nested_subtrees_skip_ancestor_reprobes_but_fastpath_sibling(
    inner: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ancestors of oversized or aggregate-overflow subtrees skip redundant probes."""
    nested: Any = inner
    for _ in range(15):
        nested = {"wrap": nested}

    probe_calls: list[int] = []
    original_probe = json_stream._fits_direct_orjson

    def spy_probe(val: Any, *, depth: int, skip_direct: set[int]) -> bool:
        if depth <= json_stream._DIRECT_MAX_DEPTH and id(val) not in skip_direct:
            probe_calls.append(depth)
        return original_probe(val, depth=depth, skip_direct=skip_direct)

    monkeypatch.setattr(json_stream, "_fits_direct_orjson", spy_probe)
    chunks = [chunk async for chunk in iter_json_bytes(nested)]
    assert b"".join(chunks) == orjson.dumps(nested)
    # Only the root (depth 0) and the unrelated small sibling (depth 16) are probed.
    assert probe_calls == [0, 16]


async def test_deep_wrapper_chain_skips_ancestor_reprobes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 34-level wrapper chain probes once at root instead of rescanning every level."""
    nested: Any = {"leaf": 1}
    for _ in range(34):
        nested = {"wrap": nested}

    probe_calls: list[int] = []
    original_probe = json_stream._fits_direct_orjson

    def spy_probe(val: Any, *, depth: int, skip_direct: set[int]) -> bool:
        if depth <= json_stream._DIRECT_MAX_DEPTH and id(val) not in skip_direct:
            probe_calls.append(depth)
        return original_probe(val, depth=depth, skip_direct=skip_direct)

    monkeypatch.setattr(json_stream, "_fits_direct_orjson", spy_probe)
    chunks = [chunk async for chunk in iter_json_bytes(nested)]
    assert b"".join(chunks) == orjson.dumps(nested)
    assert probe_calls == [0]
