# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lazy HuggingFace reads and media conversion must leave heartbeats responsive."""

from __future__ import annotations

import asyncio
import hashlib
import io
import threading
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest
import zstandard
from PIL import Image as PILImage
from pytest import param

from aiperf.common.control_structs import Heartbeat
from aiperf.common.models import Conversation
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.dataset.composer.public import PublicDatasetComposer
from aiperf.dataset.dataset_manager import DatasetManager
from aiperf.dataset.loader import sharegpt as sharegpt_module
from aiperf.dataset.loader import spec_bench as spec_bench_module
from aiperf.dataset.loader.base_hf_dataset import BaseHFDatasetLoader
from aiperf.dataset.loader.h_cua_perf import HCuaPerfDatasetLoader
from aiperf.dataset.loader.hf_asr import HFASRDatasetLoader
from aiperf.dataset.loader.hf_conversation import HFConversationDatasetLoader
from aiperf.dataset.loader.hf_instruction_response import (
    HFInstructionResponseDatasetLoader,
)
from aiperf.dataset.loader.mmvu import MMVUDatasetLoader
from aiperf.dataset.loader.mt_bench import MTBenchDatasetLoader
from aiperf.dataset.loader.sharegpt import ShareGPTLoader
from aiperf.dataset.loader.spec_bench import SpecBenchLoader
from aiperf.dataset.loader.speed_bench_public import SpeedBenchPublicLoader
from aiperf.plugin.enums import PublicDatasetType
from tests.harness.optional_deps import HAS_SOUNDFILE
from tests.unit.conftest import make_run_from_cli
from tests.unit.dataset.loader._h_cua_perf_records import trajectory


@pytest.fixture(params=["conversation", "instruction", "asr", "mmvu", "mtbench"])
def loader_kind(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def manager() -> DatasetManager:
    """Use actual control heartbeats without starting service transports."""
    instance = DatasetManager(
        run=make_run_from_cli(
            CLIConfig(model_names=["test-model"], request_count=2, random_seed=42)
        )
    )
    instance.control_client.send = AsyncMock()
    instance._registration_complete = True
    return instance


@pytest.fixture
def make_loader(
    manager: DatasetManager, loader_kind: str
) -> Callable[[], BaseHFDatasetLoader]:
    """Create independent loaders so ordered serialized output can be compared."""
    if loader_kind == "asr" and not HAS_SOUNDFILE:
        pytest.skip("soundfile is unavailable on this platform")
    factories = {
        "conversation": lambda **kw: HFConversationDatasetLoader(
            conversation_column="messages", image_column="image", **kw
        ),
        "instruction": lambda **kw: HFInstructionResponseDatasetLoader(
            prompt_column="question",
            image_column="image",
            video_column="video",
            audio_column="audio",
            **kw,
        ),
        "asr": HFASRDatasetLoader,
        "mmvu": MMVUDatasetLoader,
        "mtbench": MTBenchDatasetLoader,
    }
    return lambda: factories[loader_kind](
        run=manager.run, hf_dataset_name="nvidia/local-fixture", streaming=True
    )


@pytest.fixture
def rows() -> list[dict[str, Any]]:
    """Use real JPEG/WAV conversion and distinct ordered text in each row."""
    audio = io.BytesIO()
    with wave.open(audio, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b"\x00\x00" * 80)
    return [
        {
            "messages": [{"role": "user", "content": f"NVIDIA GPU question {index}"}],
            "question": f"NVIDIA GPU question {index}",
            "prompt": [f"NVIDIA GPU question {index}", "Follow up"],
            "image": PILImage.new("RGB", (4, 4), color=(index, 0, 0)),
            "video": {"bytes": bytes([index, 1, 2]), "path": "fixture.mp4"},
            "audio": {
                "bytes": audio.getvalue(),
                "array": [0.0] * 80,
                "sampling_rate": 8000,
            },
        }
        for index in range(4)
    ]


class GatedRows:
    """A synchronous lazy iterator with one controllable remote-read boundary."""

    def __init__(
        self, rows: list[dict[str, Any]], block: Callable[[], None], phase: str
    ) -> None:
        self.rows = rows
        self.block = block
        self.phase = phase
        self.position = 0

    def __iter__(self) -> GatedRows:
        if self.phase == "iter":
            self.block()
        return self

    def __next__(self) -> dict[str, Any]:
        if self.position == 0 and self.phase == "next":
            self.block()
        if self.position >= len(self.rows):
            raise StopIteration
        row = self.rows[self.position]
        self.position += 1
        return row


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["iter", "next"])
async def test_lazy_hf_rows_allow_control_heartbeats_and_preserve_bytes(
    manager: DatasetManager,
    make_loader: Callable[[], BaseHFDatasetLoader],
    rows: list[dict[str, Any]],
    phase: str,
) -> None:
    """Do not materialize or advance the stream past the accepted output cap."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    threads = []

    def block() -> None:
        threads.append(threading.get_ident())
        loop.call_soon_threadsafe(started.set)
        if not release.wait(timeout=3):
            raise TimeoutError("lazy HF read blocked heartbeats")

    expected = await make_loader().convert_to_conversations({"dataset": rows})
    source = GatedRows(rows, block, phase)
    conversion = asyncio.create_task(
        make_loader().convert_to_conversations({"dataset": source})
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert not conversion.done()
        for _ in range(3):
            await manager._heartbeat_task()
        assert manager.control_client.send.await_count == 3
        assert all(
            isinstance(call.args[0], Heartbeat)
            for call in manager.control_client.send.await_args_list
        )
        assert not conversion.done()
        release.set()
        actual = await asyncio.wait_for(conversion, timeout=5)
        assert [conv.model_dump_json() for conv in actual] == [
            conv.model_dump_json() for conv in expected
        ]
        assert source.position == len(actual) == 2
        assert threads == [threads[0]]
        assert threads[0] != threading.get_ident()
    finally:
        release.set()
        await asyncio.gather(conversion, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("loader_kind", "method"),
    [
        param("conversation", "_extract_images", id="conversation-image"),
        param("instruction", "_extract_images", id="instruction-image"),
        param("instruction", "_extract_videos", id="instruction-video"),
        param("instruction", "_extract_audio", id="instruction-audio"),
        param("asr", "_audio_from_bytes", id="asr-codec"),
        param("mmvu", "_extract_videos", id="mmvu-video"),
    ],
)  # fmt: skip
async def test_hf_media_conversion_allows_control_heartbeats(
    manager: DatasetManager,
    make_loader: Callable[[], BaseHFDatasetLoader],
    rows: list[dict[str, Any]],
    method: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the real codecs after releasing a synchronous media gate."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    loader = make_loader()
    convert_media = getattr(loader, method)
    threads = []

    def block(*args: Any) -> Any:
        threads.append(threading.get_ident())
        loop.call_soon_threadsafe(started.set)
        if not release.wait(timeout=3):
            raise TimeoutError("HF media conversion blocked heartbeats")
        return convert_media(*args)

    expected = await make_loader().convert_to_conversations({"dataset": rows})
    monkeypatch.setattr(loader, method, block)
    conversion = asyncio.create_task(loader.convert_to_conversations({"dataset": rows}))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert not conversion.done()
        await manager._heartbeat_task()
        assert isinstance(manager.control_client.send.await_args.args[0], Heartbeat)
        release.set()
        actual = await asyncio.wait_for(conversion, timeout=5)
        assert [conv.model_dump_json() for conv in actual] == [
            conv.model_dump_json() for conv in expected
        ]
        assert threading.get_ident() not in threads
    finally:
        release.set()
        await asyncio.gather(conversion, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_lazy_hf_conversion_does_not_fetch_another_row(
    make_loader: Callable[[], BaseHFDatasetLoader], rows: list[dict[str, Any]]
) -> None:
    """A cancelled in-flight next may finish, but no later read is scheduled."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()

    def block() -> None:
        loop.call_soon_threadsafe(started.set)
        try:
            if not release.wait(timeout=3):
                raise TimeoutError("test did not release lazy read")
        finally:
            loop.call_soon_threadsafe(finished.set)

    source = GatedRows(rows, block, "next")
    conversion = asyncio.create_task(
        make_loader().convert_to_conversations({"dataset": source})
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        conversion.cancel()
        with pytest.raises(asyncio.CancelledError):
            await conversion
    finally:
        release.set()
        await asyncio.gather(conversion, return_exceptions=True)
        await asyncio.wait_for(finished.wait(), timeout=5)
    assert source.position <= 1


@pytest.fixture
def assert_threaded_stage(
    manager: DatasetManager, monkeypatch: pytest.MonkeyPatch
) -> Callable:
    """Gate an actual synchronous owner seam and send a real heartbeat."""

    async def check(target: Any, method: str, operation: Callable) -> Any:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        original = getattr(target, method)
        threads = []

        def gated(*args: Any, **kwargs: Any) -> Any:
            threads.append(threading.get_ident())
            loop.call_soon_threadsafe(started.set)
            if not release.wait(timeout=3):
                raise TimeoutError(f"{method} blocked heartbeats")
            return original(*args, **kwargs)

        monkeypatch.setattr(target, method, gated)
        task = asyncio.create_task(operation())
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert not task.done()
            await manager._heartbeat_task()
            assert isinstance(manager.control_client.send.await_args.args[0], Heartbeat)
            release.set()
            result = await asyncio.wait_for(task, timeout=5)
            assert threading.get_ident() not in threads
            return result
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)

    return check


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_hit", [False, True])
async def test_public_url_cache_io_allows_heartbeats(
    manager: DatasetManager,
    tmp_path: Path,
    cache_hit: bool,
    assert_threaded_stage: Callable,
) -> None:
    """Keep real cache reads/writes off-loop and the HTTP await on-loop."""

    loader = SpecBenchLoader(run=manager.run)
    loader.cache_filepath = tmp_path / "specbench.jsonl"
    payload = '{"turns":["NVIDIA question"]}\n'
    if cache_hit:
        loader.cache_filepath.write_text(payload)
    else:
        loader._http_client = AsyncMock()
        loader._http_client.get_request.return_value = SimpleNamespace(
            error=None, responses=[SimpleNamespace(text=payload)]
        )
    method = "_load_from_local" if cache_hit else "_save_to_local"
    result = await assert_threaded_stage(
        loader, method, lambda: loader._load_dataset(headers={})
    )
    assert result == payload
    assert loader.cache_filepath.read_text() == payload
    if not cache_hit:
        loader._http_client.get_request.assert_awaited_once()
        loader._http_client.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sharegpt", "specbench", "speedbench"])
async def test_materialized_public_conversion_allows_heartbeats(
    manager: DatasetManager,
    kind: str,
    assert_threaded_stage: Callable,
    mock_tokenizer_cls: type,
) -> None:
    """Exercise each real URL/cached public converter beyond its loading stage."""

    loaders = {
        "sharegpt": lambda: ShareGPTLoader(
            run=manager.run, tokenizer=mock_tokenizer_cls.from_pretrained("test-model")
        ),
        "specbench": lambda: SpecBenchLoader(run=manager.run),
        "speedbench": lambda: SpeedBenchPublicLoader(
            run=manager.run, hf_subset="qualitative"
        ),
    }
    data = {
        "sharegpt": [
            {
                "conversations": [
                    {"value": "NVIDIA parallel GPU processing question"},
                    {"value": "NVIDIA processors execute many parallel threads"},
                ]
            }
        ],
        "specbench": {"dataset": [{"turns": ["NVIDIA question"]}]},
        "speedbench": {"dataset": [{"messages": [{"content": "NVIDIA question"}]}]},
    }[kind]
    loader = loaders[kind]()
    expected = await loaders[kind]().convert_to_conversations(data)
    actual = await assert_threaded_stage(
        loader.session_id_generator,
        "next",
        lambda: loader.convert_to_conversations(data),
    )
    assert [conv.model_dump_json() for conv in actual] == [
        conv.model_dump_json() for conv in expected
    ]


@pytest.mark.asyncio
async def test_speedbench_warm_cache_validation_allows_heartbeats(
    manager: DatasetManager,
    tmp_path: Path,
    assert_threaded_stage: Callable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate and parse the actual existing JSONL without a resolver refetch."""

    path = tmp_path / "qualitative.jsonl"
    payload = '{"question_id":"a","messages":[{"content":"NVIDIA question"}]}\n'
    path.write_text(payload)
    monkeypatch.setattr(
        SpeedBenchPublicLoader, "cache_path_for", staticmethod(lambda _: path)
    )
    loader = SpeedBenchPublicLoader(run=manager.run, hf_subset="qualitative")
    data = await assert_threaded_stage(
        loader, "_reject_unresolved", loader.load_dataset
    )
    assert data["dataset"][0]["question_id"] == "a"
    assert path.read_text() == payload


@pytest.mark.asyncio
async def test_public_composer_finalization_allows_heartbeats(
    assert_threaded_stage: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise real finalization after a real registered HF loader converts."""

    run = make_run_from_cli(
        CLIConfig(model_names=["test-model"], public_dataset=PublicDatasetType.AIMO)
    )
    composer = PublicDatasetComposer(run=run, tokenizer=None)
    monkeypatch.setattr(
        BaseHFDatasetLoader,
        "_load_hf_dataset",
        lambda _: [{"problem": "NVIDIA question"}],
    )
    conversations = await assert_threaded_stage(
        composer, "_finalize_turn", composer.create_dataset_async
    )
    assert conversations[0].turns[0].model == "test-model"
    assert conversations[0].turns[0].texts[0].contents == ["NVIDIA question"]


@pytest.mark.asyncio
async def test_lazy_hf_cap_counts_accepted_rows(
    make_loader: Callable[[], BaseHFDatasetLoader], rows: list[dict[str, Any]]
) -> None:
    """Skipped rows do not consume the output cap or force a lookahead read."""
    invalid = {**rows[0], "messages": [], "question": "", "prompt": [], "audio": None}
    source = GatedRows([invalid, *rows], lambda: None, "none")
    conversations = await make_loader().convert_to_conversations({"dataset": source})
    assert len(conversations) == 2
    assert source.position == 3


@pytest.mark.asyncio
async def test_lazy_hf_iterator_preserves_original_error(
    make_loader: Callable[[], BaseHFDatasetLoader], rows: list[dict[str, Any]]
) -> None:
    """A remote iterator failure propagates unchanged after a successful row."""
    error = ValueError("remote iterator failed")

    def failing_rows() -> Iterator[dict[str, Any]]:
        yield rows[0]
        raise error

    with pytest.raises(ValueError, match="remote iterator failed") as caught:
        await make_loader().convert_to_conversations({"dataset": failing_rows()})
    assert caught.value is error


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sharegpt", "specbench"])
@pytest.mark.parametrize("padding", [0, 20_000], ids=["small", "large"])
async def test_public_json_parsing_allows_heartbeats(
    manager: DatasetManager,
    kind: str,
    padding: int,
    assert_threaded_stage: Callable,
    monkeypatch: pytest.MonkeyPatch,
    mock_tokenizer_cls: type,
) -> None:
    """Public document decoding runs in a thread for both small and large inputs."""
    if kind == "sharegpt":
        loader = ShareGPTLoader(
            run=manager.run, tokenizer=mock_tokenizer_cls.from_pretrained("test-model")
        )
        payload = '[{"conversations":[{"value":"NVIDIA question"}]}]'
        target, method = sharegpt_module.orjson, "loads"
    else:
        loader = SpecBenchLoader(run=manager.run)
        payload = '{"turns":["NVIDIA question"]}\n'
        target, method = spec_bench_module.orjson, "loads"
    payload = " " * padding + payload
    monkeypatch.setattr(loader, "_load_dataset", AsyncMock(return_value=payload))
    result = await assert_threaded_stage(target, method, loader.load_dataset)
    assert result


@pytest.mark.asyncio
async def test_hcua_manifest_planning_allows_heartbeats(
    manager: DatasetManager,
    tmp_path: Path,
    assert_threaded_stage: Callable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read a real manifest and verify/replay its selected compressed trace."""
    trace = tmp_path / "h_cua.jsonl.zst"
    records = trajectory("nvidia-fixture", 1)
    trace.write_bytes(
        zstandard.ZstdCompressor().compress(
            b"".join(orjson.dumps(row) + b"\n" for row in records)
        )
    )
    manifest = tmp_path / "h_cua.meta.json"
    manifest.write_bytes(
        orjson.dumps(
            {
                "session_turns": {"nvidia-fixture": 1},
                "sha256": {trace.name: hashlib.sha256(trace.read_bytes()).hexdigest()},
            }
        )
    )
    loader = HCuaPerfDatasetLoader(
        run=manager.run,
        hf_dataset_name="nvidia/local-fixture",
        prompt_generator=MagicMock(),
    )
    monkeypatch.setattr(loader, "_load_hf_dataset", lambda: (manifest, trace))
    result = await assert_threaded_stage(Path, "read_bytes", loader.load_dataset)
    assert list(result) == ["nvidia-fixture"]


@pytest.mark.asyncio
@pytest.mark.parametrize("loader_kind", ["conversation"])
async def test_public_multiturn_tokenization_allows_heartbeats(
    make_loader: Callable[[], BaseHFDatasetLoader],
    rows: list[dict[str, Any]],
    assert_threaded_stage: Callable,
    mock_tokenizer_cls: type,
) -> None:
    """Preserve public multi-turn completion caps while tokenizing off-loop."""
    loader = make_loader()
    loader.multi_turn = True
    loader.tokenizer = mock_tokenizer_cls.from_pretrained("test-model")
    row = {
        **rows[0],
        "messages": [
            {"role": "user", "content": "Explain NVIDIA GPU parallel processing"},
            {
                "role": "assistant",
                "content": "NVIDIA GPUs execute many parallel threads",
            },
        ],
    }
    result = await assert_threaded_stage(
        loader,
        "_pairs_pass_validation",
        lambda: loader.convert_to_conversations({"dataset": [row]}),
    )
    assert result[0].turns[0].max_tokens == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("row_count", [31, 32, 33, 64, 65])
async def test_hf_batches_preserve_order_with_one_executor_call_per_batch(
    manager: DatasetManager,
    monkeypatch: pytest.MonkeyPatch,
    row_count: int,
) -> None:
    loader = HFConversationDatasetLoader(
        run=manager.run,
        hf_dataset_name="nvidia/local-fixture",
        conversation_column="messages",
        image_column="image",
    )
    monkeypatch.setattr(loader, "_max_conversations", lambda: None)
    records = [
        {"messages": [{"role": "user", "content": f"NVIDIA question {index}"}]}
        for index in range(row_count)
    ]
    calls = []
    to_thread = asyncio.to_thread

    async def capture(function: Callable, *args: Any, **kwargs: Any) -> Any:
        calls.append(function)
        return await to_thread(function, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", capture)
    actual = await loader.convert_to_conversations({"dataset": records})
    assert [conv.turns[0].texts[0].contents[0] for conv in actual] == [
        f"NVIDIA question {index}" for index in range(row_count)
    ]
    # Iterator creation plus bounded batches, including one exhaustion probe
    # when the final complete batch did not encounter the end of the source.
    assert len(calls) == 2 + row_count // 32
    assert calls.count(loader._convert_row_batch) == 1 + row_count // 32


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [31, 32, 33, 64, 65])
async def test_hf_batch_caps_count_accepted_rows_without_lookahead(
    manager: DatasetManager,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
) -> None:
    loader = HFConversationDatasetLoader(
        run=manager.run,
        hf_dataset_name="nvidia/local-fixture",
        conversation_column="messages",
    )
    monkeypatch.setattr(loader, "_max_conversations", lambda: limit)
    records = [
        {"messages": [{"role": "user", "content": f"NVIDIA question {index}"}]}
        for index in range(70)
    ]
    records.insert(1, {"messages": []})
    source = GatedRows(records, lambda: None, "none")
    actual = await loader.convert_to_conversations({"dataset": source})
    assert len(actual) == limit
    assert source.position == limit + 1
    assert [conv.turns[0].texts[0].contents[0] for conv in actual] == [
        f"NVIDIA question {index}" for index in range(limit)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("loader_kind", ["conversation"])
async def test_cancelled_hf_batch_does_not_convert_the_pending_row(
    make_loader: Callable[[], BaseHFDatasetLoader],
    rows: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    converted = []
    loader = make_loader()

    def block() -> None:
        loop.call_soon_threadsafe(started.set)
        if not release.wait(timeout=3):
            raise TimeoutError("test did not release lazy read")

    source = GatedRows(rows, block, "next")
    convert = loader._extract_images

    def observe(*args: Any) -> Any:
        converted.append(args[0])
        return convert(*args)

    batch = loader._convert_row_batch

    def finish(*args: Any) -> Any:
        try:
            return batch(*args)
        finally:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(loader, "_extract_images", observe)
    monkeypatch.setattr(loader, "_convert_row_batch", finish)
    operation = asyncio.create_task(
        loader.convert_to_conversations({"dataset": source})
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        operation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await operation
    finally:
        release.set()
        await asyncio.gather(operation, return_exceptions=True)
        await asyncio.wait_for(finished.wait(), timeout=5)
    assert source.position == 1
    assert converted == []


@pytest.mark.asyncio
async def test_hf_callback_stop_iteration_is_not_source_exhaustion(
    manager: DatasetManager,
) -> None:
    loader = HFConversationDatasetLoader(
        run=manager.run,
        hf_dataset_name="nvidia/local-fixture",
        conversation_column="messages",
    )
    failure = StopIteration("bad row converter")

    def convert(row: dict[str, Any]) -> Conversation | None:
        raise failure

    with pytest.raises(
        RuntimeError, match="row conversion raised StopIteration"
    ) as caught:
        await loader._convert_dataset_rows([{}], convert)
    assert caught.value.__cause__ is failure


@pytest.mark.asyncio
async def test_cancelled_public_document_load_discards_the_late_parse(
    manager: DatasetManager,
    monkeypatch: pytest.MonkeyPatch,
    mock_tokenizer_cls: type,
) -> None:
    loader = ShareGPTLoader(
        run=manager.run, tokenizer=mock_tokenizer_cls.from_pretrained("test-model")
    )
    payload = '[{"conversations":[{"value":"NVIDIA question"}]}]'
    monkeypatch.setattr(loader, "_load_dataset", AsyncMock(return_value=payload))
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    parse = sharegpt_module.orjson.loads

    def hold(document: str) -> Any:
        loop.call_soon_threadsafe(started.set)
        try:
            if not release.wait(timeout=3):
                raise TimeoutError("test did not release the JSON decoder")
            return parse(document)
        finally:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(sharegpt_module.orjson, "loads", hold)
    operation = asyncio.create_task(loader.load_dataset())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        operation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await operation
    finally:
        release.set()
        await asyncio.gather(operation, return_exceptions=True)
        await asyncio.wait_for(finished.wait(), timeout=5)
    assert operation.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("padding", [0, 20_000], ids=["small", "large"])
async def test_public_document_load_preserves_native_decode_errors(
    manager: DatasetManager,
    monkeypatch: pytest.MonkeyPatch,
    mock_tokenizer_cls: type,
    padding: int,
) -> None:
    loader = ShareGPTLoader(
        run=manager.run, tokenizer=mock_tokenizer_cls.from_pretrained("test-model")
    )
    payload = " " * padding + '{"é":1,\r\n"x":}'
    monkeypatch.setattr(loader, "_load_dataset", AsyncMock(return_value=payload))
    with pytest.raises(orjson.JSONDecodeError) as expected:
        orjson.loads(payload)
    with pytest.raises(orjson.JSONDecodeError) as actual:
        await loader.load_dataset()
    for field in ("msg", "doc", "pos", "lineno", "colno", "args"):
        assert getattr(actual.value, field) == getattr(expected.value, field)
