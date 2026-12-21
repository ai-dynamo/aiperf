# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dataset composition must leave the service heartbeat loop responsive."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import orjson
import pytest
from pytest import param

from aiperf.common.control_structs import Command, Heartbeat
from aiperf.common.enums import CommandType, ConversationContextMode
from aiperf.common.environment import Environment
from aiperf.common.messages import (
    DatasetConfigurationFailedNotification,
    DatasetConfiguredNotification,
)
from aiperf.common.models import Conversation, ModelEndpointInfo, Text, Turn
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.dataset import payload_formatting
from aiperf.dataset.dataset_manager import DatasetManager
from aiperf.dataset.generator import corpus
from aiperf.dataset.memory_map_utils import MemoryMapDatasetBackingStore
from aiperf.plugin import plugins
from aiperf.plugin.enums import (
    ComposerType,
    CustomDatasetType,
    PluginType,
    PublicDatasetType,
)
from tests.harness import mock_plugin
from tests.unit.conftest import make_run_from_cli


@pytest.fixture(params=[ComposerType.CUSTOM, ComposerType.SYNTHETIC])
def composer_type(request: pytest.FixtureRequest) -> ComposerType:
    return request.param


@pytest.fixture
def public_dataset_type() -> PublicDatasetType:
    return PublicDatasetType.SHAREGPT


@pytest.fixture
def manager(
    composer_type: ComposerType,
    public_dataset_type: PublicDatasetType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> DatasetManager:
    """Create an isolated manager with deterministic, small datasets."""
    monkeypatch.setattr(Environment.DATASET, "MMAP_BASE_PATH", tmp_path / "mmap")
    monkeypatch.setattr(Environment.DATASET, "MMAP_CACHE_ENABLED", False)
    kwargs = {}
    if composer_type == ComposerType.CUSTOM:
        input_file = tmp_path / "input.jsonl"
        input_file.write_text('{"text": "hello"}\n')
        kwargs["input_file"] = str(input_file)
    elif composer_type == ComposerType.PUBLIC:
        kwargs["public_dataset"] = public_dataset_type
        if public_dataset_type == PublicDatasetType.MOONCAKE_HF:
            kwargs["hf_mooncake_dataset"] = "nvidia/test-trace"
        elif public_dataset_type == PublicDatasetType.WEKA_HF:
            kwargs["hf_weka_dataset"] = "nvidia/test-trace"
    else:
        kwargs.update(
            conversation_num_dataset_entries=3,
            prompt_input_tokens_mean=32,
            prompt_input_tokens_stddev=0,
        )
    instance = DatasetManager(
        run=make_run_from_cli(
            CLIConfig(
                model_names=["test-model"],
                artifact_directory=tmp_path,
                random_seed=42,
                **kwargs,
            )
        )
    )
    instance.publish = AsyncMock()
    instance.control_client.send = AsyncMock()
    instance._registration_complete = True
    return instance


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("composer_type", "slow_phase"),
    [
        param(ComposerType.CUSTOM, "constructor", id="custom-constructor"),
        param(ComposerType.CUSTOM, "create_dataset", id="custom-create"),
        param(ComposerType.SYNTHETIC, "constructor", id="synthetic-constructor"),
        param(ComposerType.SYNTHETIC, "create_dataset", id="synthetic-create"),
        param(ComposerType.PUBLIC, "constructor", id="public-constructor"),
    ],
)  # fmt: skip
async def test_composition_allows_control_heartbeats_and_preserves_payloads(
    manager: DatasetManager, composer_type: ComposerType, slow_phase: str
) -> None:
    """Send watchdog heartbeats while synchronous composition is blocked."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    loop_thread = threading.get_ident()
    thread_ids = []
    conversations = [
        Conversation(
            session_id=session_id,
            turns=[Turn(raw_payload={"text": text, "max_tokens": 7})],
        )
        for session_id, text in [("second", "héllo"), ("first", "world")]
    ]

    def block() -> None:
        loop.call_soon_threadsafe(started.set)
        # A real synchronous wait: the unit harness makes asyncio.sleep instant.
        if not release.wait(timeout=3):
            raise TimeoutError("composer blocked service heartbeats")

    class SlowComposer:
        detected_dataset_type = CustomDatasetType.RAW_PAYLOAD

        def __init__(self, **kwargs: object) -> None:
            thread_ids.append(threading.get_ident())
            if slow_phase == "constructor":
                block()

        def create_dataset(self) -> list[Conversation]:
            thread_ids.append(threading.get_ident())
            if slow_phase == "create_dataset":
                block()
            return conversations

        async def create_dataset_async(self) -> list[Conversation]:
            thread_ids.append(threading.get_ident())
            return conversations

        def get_default_context_mode(self) -> ConversationContextMode:
            return ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES

    with mock_plugin(PluginType.DATASET_COMPOSER, composer_type, SlowComposer):
        configure = asyncio.create_task(manager._configure_dataset())
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert not configure.done()
            for _ in range(3):
                await manager._heartbeat_task()
            heartbeats = [
                call.args[0] for call in manager.control_client.send.await_args_list
            ]
            assert len(heartbeats) == 3
            assert all(isinstance(message, Heartbeat) for message in heartbeats)
            assert not configure.done()
            assert manager._backing_store is None
            release.set()
            await asyncio.wait_for(configure, timeout=5)

            assert thread_ids[0] != loop_thread
            assert thread_ids[1] == {ComposerType.PUBLIC: loop_thread}.get(
                composer_type, thread_ids[0]
            )
            assert list(manager.dataset) == ["second", "first"]
            assert manager._default_context_mode == (
                ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES
            )
            assert manager._detected_dataset_type == {ComposerType.PUBLIC: None}.get(
                composer_type, CustomDatasetType.RAW_PAYLOAD
            )
            notifications = [
                call.args[0]
                for call in manager.publish.await_args_list
                if isinstance(call.args[0], DatasetConfiguredNotification)
            ]
            assert len(notifications) == 1
            assert [
                item.conversation_id for item in notifications[0].metadata.conversations
            ] == ["second", "first"]
            await manager._configure_dataset_client_and_free_memory()
            assert await asyncio.gather(
                *(
                    manager._dataset_client.get_payload_bytes(
                        conversation.session_id, 0
                    )
                    for conversation in conversations
                )
            ) == [orjson.dumps(conv.turns[0].raw_payload) for conv in conversations]
        finally:
            release.set()
            await asyncio.gather(configure, return_exceptions=True)
            await manager._cleanup()


@pytest.mark.asyncio
async def test_composer_exception_publishes_failure_without_readiness(
    manager: DatasetManager, composer_type: ComposerType
) -> None:
    """Propagate worker exceptions through the existing failure notification."""

    error = ValueError("invalid trace")

    class FailingComposer:
        def __init__(self, **kwargs: object) -> None:
            pass

        def create_dataset(self) -> list[Conversation]:
            raise error

    manager._configure_tokenizer = AsyncMock()
    with (
        mock_plugin(PluginType.DATASET_COMPOSER, composer_type, FailingComposer),
        pytest.raises(ValueError, match="invalid trace") as caught,
    ):
        await manager._profile_configure_command(
            Command(cid="configure", cmd=CommandType.PROFILE_CONFIGURE)
        )

    assert caught.value is error
    manager.publish.assert_awaited_once()
    assert isinstance(
        manager.publish.await_args.args[0], DatasetConfigurationFailedNotification
    )
    assert not manager.dataset_configured.is_set()
    assert manager._backing_store is None
    assert manager.dataset == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_via_stop", [False, True])
@pytest.mark.parametrize(
    "composer_type", [ComposerType.CUSTOM, ComposerType.SYNTHETIC, ComposerType.PUBLIC]
)
async def test_cancelled_composition_cannot_update_stopped_manager(
    manager: DatasetManager,
    composer_type: ComposerType,
    cancel_via_stop: bool,
) -> None:
    """Do not adopt results after configuration cancellation or service stop."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()

    class CancellableComposer:
        detected_dataset_type = CustomDatasetType.RAW_PAYLOAD

        def __init__(self, **kwargs: object) -> None:
            if composer_type == ComposerType.PUBLIC:
                self.create_dataset()

        async def create_dataset_async(self) -> list[Conversation]:
            pytest.fail("cancelled public construction must not start loading")

        def create_dataset(self) -> list[Conversation]:
            loop.call_soon_threadsafe(started.set)
            try:
                if not release.wait(timeout=3):
                    raise TimeoutError("test did not release composer")
                return [Conversation(session_id="late", turns=[Turn()])]
            finally:
                loop.call_soon_threadsafe(finished.set)

        def get_default_context_mode(self) -> ConversationContextMode:
            return ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES

    with mock_plugin(PluginType.DATASET_COMPOSER, composer_type, CancellableComposer):
        configure = manager.execute_async(manager._configure_dataset())
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert not configure.done()
            if cancel_via_stop:
                await manager.stop()
            else:
                configure.cancel()
            with pytest.raises(asyncio.CancelledError):
                await configure
            await manager.stop()
        finally:
            release.set()
            await asyncio.gather(configure, return_exceptions=True)
            await asyncio.wait_for(finished.wait(), timeout=5)

    assert manager._default_context_mode is None
    assert manager._detected_dataset_type is None
    assert manager.dataset == {}
    assert manager._backing_store is None
    assert not manager.dataset_configured.is_set()
    manager.publish.assert_not_awaited()


@pytest.mark.asyncio
async def test_composition_matches_synchronous_composer(
    manager: DatasetManager, composer_type: ComposerType, mock_tokenizer_cls: type
) -> None:
    """Keep seeded real-composer output identical across thread execution."""
    manager.tokenizer = mock_tokenizer_cls.from_pretrained("test-model")
    composer_class = plugins.get_class(PluginType.DATASET_COMPOSER, composer_type)
    expected_composer = composer_class(run=manager.run, tokenizer=manager.tokenizer)
    expected = expected_composer.create_dataset()

    actual, context_mode, detected_type = await manager._load_composed_dataset(
        composer_type
    )

    assert [conv.model_dump_json() for conv in actual] == [
        conv.model_dump_json() for conv in expected
    ]
    assert context_mode == expected_composer.get_default_context_mode()
    assert detected_type == getattr(expected_composer, "detected_dataset_type", None)
    assert manager._default_context_mode is None
    assert manager._detected_dataset_type is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "composition_error",
    [param(None, id="success"), param(ValueError("late failure"), id="failure")],
)  # fmt: skip
@pytest.mark.parametrize(
    ("composer_type", "slow_phase"),
    [
        param(ComposerType.CUSTOM, "create_dataset", id="custom"),
        param(ComposerType.SYNTHETIC, "create_dataset", id="synthetic"),
        param(ComposerType.PUBLIC, "constructor", id="public-constructor"),
        param(ComposerType.PUBLIC, "load", id="public-load"),
    ],
)  # fmt: skip
async def test_composition_finishing_during_shutdown_discards_result(
    manager: DatasetManager,
    composer_type: ComposerType,
    slow_phase: str,
    composition_error: Exception | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject results after cleanup starts, before lifecycle cancellation runs."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    release_loading = asyncio.Event()
    shutdown_paused = asyncio.Event()
    continue_shutdown = asyncio.Event()
    cancel_tasks = manager.cancel_all_tasks
    manager._configure_tokenizer = AsyncMock()
    finish = Mock(return_value=[], side_effect=composition_error)

    class SlowComposer:
        detected_dataset_type = CustomDatasetType.RAW_PAYLOAD

        def __init__(self, **kwargs: object) -> None:
            if composer_type == ComposerType.PUBLIC and slow_phase == "constructor":
                self.create_dataset()

        async def create_dataset_async(self) -> list[Conversation]:
            if slow_phase != "load":
                pytest.fail("public loading must not start during shutdown")
            started.set()
            await release_loading.wait()
            return finish()

        def create_dataset(self) -> list[Conversation]:
            loop.call_soon_threadsafe(started.set)
            if not release.wait(timeout=3):
                raise TimeoutError("test did not release composer")
            return finish()

        def get_default_context_mode(self) -> ConversationContextMode:
            return ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES

    async def pause_before_cancellation() -> None:
        shutdown_paused.set()
        await continue_shutdown.wait()
        await cancel_tasks()

    monkeypatch.setattr(manager, "cancel_all_tasks", pause_before_cancellation)
    with mock_plugin(PluginType.DATASET_COMPOSER, composer_type, SlowComposer):
        configure = manager.execute_async(
            manager._profile_configure_command(
                Command(cid="configure", cmd=CommandType.PROFILE_CONFIGURE)
            )
        )
        stop = None
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            stop = asyncio.create_task(manager.stop())
            await asyncio.wait_for(shutdown_paused.wait(), timeout=5)
            assert manager.stop_requested
            release.set()
            release_loading.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(configure, timeout=5)
        finally:
            release.set()
            release_loading.set()
            continue_shutdown.set()
            await asyncio.gather(configure, return_exceptions=True)
            if stop is not None:
                await stop

    assert manager._default_context_mode is None
    assert manager._detected_dataset_type is None
    assert manager._backing_store is None
    assert manager.dataset == {}
    assert not manager.dataset_configured.is_set()
    manager.publish.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("composer_type", [ComposerType.SYNTHETIC])
async def test_synthetic_rankings_uses_background_composition(
    manager: DatasetManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manager, "_is_rankings_endpoint", lambda _: True)
    expected = ([], None, None)
    load = AsyncMock(return_value=expected)
    monkeypatch.setattr(manager, "_load_composed_dataset", load)

    assert await manager._load_synthetic_dataset() == expected
    load.assert_awaited_once_with(ComposerType.SYNTHETIC_RANKINGS)


@pytest.mark.asyncio
@pytest.mark.parametrize("composer_type", [ComposerType.PUBLIC])
@pytest.mark.parametrize("fail_in_constructor", [False, True])
async def test_public_composition_failure_does_not_adopt_context(
    manager: DatasetManager, fail_in_constructor: bool
) -> None:
    """Keep context unset when either public construction or loading fails."""

    error = ValueError("invalid public dataset")

    class FailingComposer:
        def __init__(self, **kwargs: object) -> None:
            if fail_in_constructor:
                raise error

        async def create_dataset_async(self) -> list[Conversation]:
            raise error

        def get_default_context_mode(self) -> ConversationContextMode:
            return ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES

    manager._configure_tokenizer = AsyncMock()
    with (
        mock_plugin(PluginType.DATASET_COMPOSER, ComposerType.PUBLIC, FailingComposer),
        pytest.raises(ValueError, match="invalid public dataset") as caught,
    ):
        await manager._profile_configure_command(
            Command(cid="configure", cmd=CommandType.PROFILE_CONFIGURE)
        )

    assert caught.value is error
    assert manager._default_context_mode is None
    assert manager._backing_store is None
    assert not manager.dataset_configured.is_set()
    assert isinstance(
        manager.publish.await_args.args[0], DatasetConfigurationFailedNotification
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("composer_type", [ComposerType.PUBLIC])
async def test_public_async_loading_cancellation_does_not_adopt_context(
    manager: DatasetManager,
) -> None:
    """Preserve cancellation of public loading after construction completes."""
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class CancellableComposer:
        def __init__(self, **kwargs: object) -> None:
            pass

        async def create_dataset_async(self) -> list[Conversation]:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        def get_default_context_mode(self) -> ConversationContextMode:
            return ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES

    with mock_plugin(
        PluginType.DATASET_COMPOSER, ComposerType.PUBLIC, CancellableComposer
    ):
        configure = manager.execute_async(manager._configure_dataset())
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert manager._default_context_mode is None
            await manager.stop()
            with pytest.raises(asyncio.CancelledError):
                await configure
        finally:
            configure.cancel()
            await asyncio.gather(configure, return_exceptions=True)

    assert cancelled.is_set()
    assert manager._default_context_mode is None
    assert manager._backing_store is None
    assert manager.dataset == {}
    assert not manager.dataset_configured.is_set()
    manager.publish.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("composer_type", [ComposerType.PUBLIC])
@pytest.mark.parametrize(
    "public_dataset_type", [PublicDatasetType.MOONCAKE_HF, PublicDatasetType.WEKA_HF]
)
async def test_public_trace_prompt_generator_allows_control_heartbeats(
    manager: DatasetManager,
    public_dataset_type: PublicDatasetType,
    mock_tokenizer_cls: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the real second generator in public trace loader kwargs."""
    manager.tokenizer = mock_tokenizer_cls.from_pretrained("test-model")
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    started = asyncio.Event()
    release = threading.Event()
    generator_threads = []
    loader_threads = []
    resolve_generator = corpus.resolve_prompt_generator
    conversations = [Conversation(session_id="trace", turns=[Turn()])]

    def construct_generator(**kwargs: object) -> object:
        generator_threads.append(threading.get_ident())
        loop.call_soon_threadsafe(started.set)
        if not release.wait(timeout=3):
            raise TimeoutError("trace generator blocked service heartbeats")
        return resolve_generator(**kwargs)

    async def load_dataset(self: object) -> dict:
        loader_threads.append(threading.get_ident())
        return {}

    async def convert_to_conversations(self: object, data: dict) -> list[Conversation]:
        loader_threads.append(threading.get_ident())
        return conversations

    loader_class = plugins.get_class(
        PluginType.PUBLIC_DATASET_LOADER, public_dataset_type
    )
    monkeypatch.setattr(corpus, "resolve_prompt_generator", construct_generator)
    monkeypatch.setattr(loader_class, "load_dataset", load_dataset)
    monkeypatch.setattr(
        loader_class, "convert_to_conversations", convert_to_conversations
    )
    configure = asyncio.create_task(manager._configure_dataset())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert not configure.done()
        for _ in range(3):
            await manager._heartbeat_task()
        assert all(
            isinstance(call.args[0], Heartbeat)
            for call in manager.control_client.send.await_args_list
        )
        assert manager.control_client.send.await_count == 3
        assert manager._backing_store is None
        release.set()
        await asyncio.wait_for(configure, timeout=5)
        assert len(generator_threads) == 1
        assert loop_thread not in generator_threads
        assert loader_threads == [loop_thread, loop_thread]
        assert list(manager.dataset) == ["trace"]
    finally:
        release.set()
        await asyncio.gather(configure, return_exceptions=True)
        await manager._cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("composer_type", [ComposerType.CUSTOM])
async def test_preformatting_allows_heartbeats_before_dataset_adoption(
    manager: DatasetManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real endpoint payloads survive off-loop formatting and mmap storage."""
    monkeypatch.setattr(Environment.DATASET, "PREFORMAT_PAYLOADS", True)
    conversations = [
        Conversation(
            session_id=session_id,
            system_message="system",
            turns=[Turn(texts=[Text(contents=[text])], max_tokens=7)],
        )
        for session_id, text in [("second", "héllo"), ("first", "world")]
    ]
    manager._load_composed_dataset = AsyncMock(return_value=(conversations, None, None))
    format_payloads = payload_formatting.format_conversation_payloads
    expected = [
        orjson.dumps(payload)
        for _, _, payload in format_payloads(
            conversations, ModelEndpointInfo.from_run(manager.run)
        )
    ]
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    started = asyncio.Event()
    release = threading.Event()
    thread_ids = []

    def blocked_format(
        *args: Any,
    ) -> Iterator[tuple[str, int, dict[str, Any]]]:
        thread_ids.append(threading.get_ident())
        loop.call_soon_threadsafe(started.set)
        if not release.wait(timeout=3):
            raise TimeoutError("payload formatting blocked service heartbeats")
        yield from format_payloads(*args)

    monkeypatch.setattr(
        payload_formatting, "format_conversation_payloads", blocked_format
    )
    configure = asyncio.create_task(manager._configure_dataset())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert not configure.done()
        assert manager.dataset == {}
        assert manager._conversation_ids_cache == []
        assert manager._backing_store is None
        for _ in range(3):
            await manager._heartbeat_task()
        assert manager.control_client.send.await_count == 3
        assert all(
            isinstance(call.args[0], Heartbeat)
            for call in manager.control_client.send.await_args_list
        )
        release.set()
        await asyncio.wait_for(configure, timeout=5)
        assert len(thread_ids) == 1
        assert thread_ids[0] != loop_thread
        assert list(manager.dataset) == ["second", "first"]
        assert not manager._all_turns_source_loaded_payloads
        await manager._configure_dataset_client_and_free_memory()
        assert (
            await asyncio.gather(
                *(
                    manager._dataset_client.get_payload_bytes(
                        conversation.session_id, 0
                    )
                    for conversation in conversations
                )
            )
            == expected
        )
    finally:
        release.set()
        await asyncio.gather(configure, return_exceptions=True)
        await manager._cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("composer_type", [ComposerType.CUSTOM])
@pytest.mark.parametrize(
    "termination",
    ["cancel", "stop", "stop-before-cancellation", "stop-error", "failure"],
)
async def test_failed_or_cancelled_preformatting_cannot_adopt_dataset(
    manager: DatasetManager,
    termination: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A late worker result or error cannot initialize a stopped service."""
    monkeypatch.setattr(Environment.DATASET, "PREFORMAT_PAYLOADS", True)
    conversations = [
        Conversation(session_id="late", turns=[Turn(texts=[Text(contents=["hello"])])])
    ]
    previous_context = ConversationContextMode.DELTAS_WITHOUT_RESPONSES
    previous_type = CustomDatasetType.SINGLE_TURN
    manager._default_context_mode = previous_context
    manager._detected_dataset_type = previous_type
    manager._load_composed_dataset = AsyncMock(
        return_value=(
            conversations,
            ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES,
            CustomDatasetType.RAW_PAYLOAD,
        )
    )
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    shutdown_paused = asyncio.Event()
    continue_shutdown = asyncio.Event()
    release = threading.Event()
    format_payloads = payload_formatting.format_conversation_payloads
    cancel_tasks = manager.cancel_all_tasks

    def blocked_format(
        *args: Any,
    ) -> Iterator[tuple[str, int, dict[str, Any]]]:
        loop.call_soon_threadsafe(started.set)
        try:
            if not release.wait(timeout=3):
                raise TimeoutError("test did not release payload formatter")
            if termination in ("stop-error", "failure"):
                raise ValueError("late formatting failure")
            yield from format_payloads(*args)
        finally:
            loop.call_soon_threadsafe(finished.set)

    async def pause_before_cancellation() -> None:
        shutdown_paused.set()
        await continue_shutdown.wait()
        await cancel_tasks()

    monkeypatch.setattr(
        payload_formatting, "format_conversation_payloads", blocked_format
    )
    if termination.startswith("stop-"):
        monkeypatch.setattr(manager, "cancel_all_tasks", pause_before_cancellation)
    configure = manager.execute_async(manager._configure_dataset())
    stop = None
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        if termination == "failure":
            release.set()
        elif termination == "cancel":
            configure.cancel()
        elif termination == "stop":
            await manager.stop()
        else:
            stop = asyncio.create_task(manager.stop())
            await asyncio.wait_for(shutdown_paused.wait(), timeout=5)
            assert manager.stop_requested
            release.set()
        with pytest.raises(
            ValueError if termination == "failure" else asyncio.CancelledError
        ):
            await asyncio.wait_for(configure, timeout=5)
    finally:
        release.set()
        continue_shutdown.set()
        await asyncio.gather(configure, return_exceptions=True)
        try:
            if started.is_set():
                await asyncio.wait_for(finished.wait(), timeout=5)
        finally:
            try:
                if stop is not None:
                    await stop
            finally:
                await manager.stop()

    assert manager._default_context_mode == previous_context
    assert manager._detected_dataset_type == previous_type
    assert manager.dataset == {}
    assert manager._conversation_ids_cache == []
    assert not manager._all_turns_source_loaded_payloads
    assert manager._backing_store is None
    assert manager.dataset_metadata is None
    assert not manager.dataset_configured.is_set()
    manager.publish.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("composer_type", [ComposerType.CUSTOM, ComposerType.PUBLIC])
@pytest.mark.parametrize(
    ("phase", "compress_only"),
    [
        param("media", False, id="media"),
        param("finalize", False, id="local-finalize"),
        param("finalize", True, id="kubernetes-finalize"),
    ],
)  # fmt: skip
@pytest.mark.parametrize(
    "termination", ["cancel", "stop-success", "stop-error", "failure"]
)
async def test_interrupted_configuration_preserves_metadata_and_cleans_store(
    manager: DatasetManager,
    composer_type: ComposerType,
    phase: str,
    compress_only: bool,
    termination: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Late media/finalization cannot adopt state or announce readiness."""
    previous_context = ConversationContextMode.DELTAS_WITHOUT_RESPONSES
    previous_type = CustomDatasetType.SINGLE_TURN
    manager._default_context_mode = previous_context
    manager._detected_dataset_type = previous_type
    manager._compress_only = compress_only
    manager._configure_tokenizer = AsyncMock()
    started = asyncio.Event()
    release = asyncio.Event()
    shutdown_paused = asyncio.Event()
    continue_shutdown = asyncio.Event()
    cancel_tasks = manager.cancel_all_tasks
    stores = []
    original_finalize = MemoryMapDatasetBackingStore.finalize
    error = ValueError("late configuration failure")
    conversations = [Conversation(session_id="new", turns=[Turn(raw_payload={"x": 1})])]

    class Composer:
        detected_dataset_type = CustomDatasetType.RAW_PAYLOAD

        def __init__(self, **kwargs: object) -> None:
            pass

        def create_dataset(self) -> list[Conversation]:
            return conversations

        async def create_dataset_async(self) -> list[Conversation]:
            return conversations

        def get_default_context_mode(self) -> ConversationContextMode:
            return ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES

    async def finish() -> None:
        started.set()
        await release.wait()
        if termination in ("stop-error", "failure"):
            raise error

    async def media(_: list[Conversation]) -> None:
        await finish()

    async def finalize(store: MemoryMapDatasetBackingStore) -> None:
        stores.append(store)
        await original_finalize(store)
        if phase == "finalize":
            await finish()

    async def pause_before_cancellation() -> None:
        shutdown_paused.set()
        await continue_shutdown.wait()
        await cancel_tasks()

    endpoint_metadata = plugins.get_endpoint_metadata(manager.run.cfg.endpoint.type)
    monkeypatch.setattr(
        plugins,
        "get_endpoint_metadata",
        lambda _: endpoint_metadata.model_copy(update={"requires_inline_media": True}),
    )
    monkeypatch.setattr(manager, "_convert_media_urls_to_inline", media)
    monkeypatch.setattr(MemoryMapDatasetBackingStore, "finalize", finalize)
    if termination.startswith("stop-"):
        monkeypatch.setattr(manager, "cancel_all_tasks", pause_before_cancellation)
    if phase == "finalize":
        release_media = AsyncMock()
        monkeypatch.setattr(manager, "_convert_media_urls_to_inline", release_media)
    with mock_plugin(PluginType.DATASET_COMPOSER, composer_type, Composer):
        configure = manager.execute_async(
            manager._profile_configure_command(
                Command(cid="configure", cmd=CommandType.PROFILE_CONFIGURE)
            )
        )
        stop = None
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert manager._default_context_mode == previous_context
            assert manager._detected_dataset_type == previous_type
            assert manager.dataset == {}
            assert manager._backing_store is None
            if termination == "cancel":
                configure.cancel()
            elif termination.startswith("stop-"):
                stop = asyncio.create_task(manager.stop())
                await asyncio.wait_for(shutdown_paused.wait(), timeout=5)
                assert manager.stop_requested
                release.set()
            else:
                release.set()
            with pytest.raises(
                ValueError if termination == "failure" else asyncio.CancelledError
            ) as caught:
                await asyncio.wait_for(configure, timeout=5)
            if termination == "failure":
                assert caught.value is error
        finally:
            release.set()
            continue_shutdown.set()
            configure.cancel()
            await asyncio.gather(configure, return_exceptions=True)
            try:
                if stop is not None:
                    await stop
            finally:
                await manager.stop()

    assert manager._default_context_mode == previous_context
    assert manager._detected_dataset_type == previous_type
    assert manager.dataset == {}
    assert manager._conversation_ids_cache == []
    assert manager._backing_store is None
    assert manager.dataset_metadata is None
    assert manager._last_dataset_configured_notification is None
    assert not manager.dataset_configured.is_set()
    if termination == "failure":
        manager.publish.assert_awaited_once()
        assert isinstance(
            manager.publish.await_args.args[0], DatasetConfigurationFailedNotification
        )
    else:
        manager.publish.assert_not_awaited()
    assert len(stores) == (phase == "finalize")
    for store in stores:
        if compress_only:
            assert store._raw_data_file.closed
            assert store._stream_writer.closed
        else:
            assert store._data_file.closed
        assert not store._data_path.exists()
        assert not store._index_path.exists()
        assert not store._compressed_data_path.exists()
        assert not store._compressed_index_path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("composer_type", [ComposerType.CUSTOM])
@pytest.mark.parametrize(
    "failure",
    ["configuration", "configuration-cancel", "shutdown", "cleanup-cancel"],
)
async def test_backing_store_cleanup_does_not_mask_configuration_failure(
    manager: DatasetManager,
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report the original failure while allowing cleanup cancellation to escape."""
    primary = (
        asyncio.CancelledError("configuration cancelled")
        if failure == "configuration-cancel"
        else ValueError("invalid configuration")
    )
    cleanup_error = (
        asyncio.CancelledError("cleanup cancelled")
        if failure == "cleanup-cancel"
        else RuntimeError("cleanup failed")
    )
    manager._configure_tokenizer = AsyncMock()
    manager._load_composed_dataset = AsyncMock(
        return_value=([Conversation(session_id="new", turns=[Turn()])], None, None)
    )
    manager.exception = Mock()
    stores = []
    original_finalize = MemoryMapDatasetBackingStore.finalize
    original_stop = MemoryMapDatasetBackingStore.stop

    async def finalize(store: MemoryMapDatasetBackingStore) -> None:
        stores.append(store)
        await original_finalize(store)
        if failure == "shutdown":
            await manager.stop()
        raise primary

    async def stop(store: MemoryMapDatasetBackingStore) -> None:
        await original_stop(store)
        raise cleanup_error

    monkeypatch.setattr(MemoryMapDatasetBackingStore, "finalize", finalize)
    monkeypatch.setattr(MemoryMapDatasetBackingStore, "stop", stop)
    try:
        expected = ValueError if failure == "configuration" else asyncio.CancelledError
        with pytest.raises(expected) as caught:
            await manager._profile_configure_command(
                Command(cid="configure", cmd=CommandType.PROFILE_CONFIGURE)
            )
        if failure == "cleanup-cancel":
            assert caught.value is cleanup_error
        elif failure == "shutdown":
            assert caught.value.__cause__ is primary
        else:
            assert caught.value is primary
    finally:
        for store in stores:
            await original_stop(store)
        await manager.stop()

    assert len(stores) == 1
    assert stores[0]._data_file.closed
    assert not stores[0]._data_path.exists()
    assert not stores[0]._index_path.exists()
    assert manager.dataset == {}
    assert manager._backing_store is None
    assert manager.dataset_metadata is None
    assert manager._last_dataset_configured_notification is None
    assert not manager.dataset_configured.is_set()
    if failure == "cleanup-cancel":
        manager.exception.assert_not_called()
    else:
        assert any(
            "Backing store cleanup failed" in call.args[0]
            and "cleanup failed" in call.args[0]
            for call in manager.exception.call_args_list
        )
    if failure == "configuration":
        manager.publish.assert_awaited_once()
        notification = manager.publish.await_args.args[0]
        assert isinstance(notification, DatasetConfigurationFailedNotification)
        assert notification.error == "ValueError: invalid configuration"
    else:
        manager.publish.assert_not_awaited()
