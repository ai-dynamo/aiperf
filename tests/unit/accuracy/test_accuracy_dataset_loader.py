# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import threading
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from aiperf.accuracy.models import BenchmarkProblem
from aiperf.common.control_structs import Command, Heartbeat
from aiperf.common.enums import CommandType
from aiperf.common.environment import Environment
from aiperf.common.messages import DatasetConfigurationFailedNotification
from aiperf.common.models import Conversation, Turn
from aiperf.dataset.dataset_manager import DatasetManager
from aiperf.dataset.loader import accuracy_dataset_loader
from aiperf.dataset.loader.accuracy_dataset_loader import AccuracyDatasetLoader
from aiperf.endpoints.openai_completions import CompletionsEndpoint
from aiperf.plugin.enums import AccuracyBenchmarkType, EndpointType
from tests.unit.conftest import make_benchmark_run
from tests.unit.endpoints.conftest import (
    create_endpoint_with_mock_transport,
    create_model_endpoint,
    create_request_info,
)


def _make_run(system_prompt: str | None = None):
    accuracy: dict = {"benchmark": AccuracyBenchmarkType.MMLU}
    if system_prompt is not None:
        accuracy["system_prompt"] = system_prompt
    return make_benchmark_run(
        model_names=["test-model"],
        endpoint_type=EndpointType.COMPLETIONS,
        streaming=False,
        accuracy=accuracy,
    )


def _make_problem(
    prompt: str = "What is 2+2?", ground_truth: str = "A"
) -> BenchmarkProblem:
    return BenchmarkProblem(
        prompt=prompt,
        ground_truth=ground_truth,
        task="math",
    )


@pytest.fixture
def accuracy_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DatasetManager:
    monkeypatch.setattr(Environment.DATASET, "MMAP_BASE_PATH", tmp_path / "mmap")
    monkeypatch.setattr(Environment.DATASET, "MMAP_CACHE_ENABLED", False)
    run = make_benchmark_run(
        accuracy={"benchmark": AccuracyBenchmarkType.MMLU},
        extra={
            "datasets": [
                {"name": "default", "type": "synthetic", "sampling": "sequential"}
            ],
            "artifacts": {"dir": str(tmp_path / "artifacts")},
        },
    )
    run.random_seed = 42
    manager = DatasetManager(run=run)
    manager.publish = AsyncMock()
    manager.control_client.send = AsyncMock()
    manager._registration_complete = True
    manager._configure_tokenizer = AsyncMock()
    return manager


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_conversion", [False, True])
async def test_accuracy_finishing_during_shutdown_does_not_adopt_or_notify(
    accuracy_manager: DatasetManager,
    fail_conversion: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finish real threaded conversion after stop starts but before cancellation."""
    manager = accuracy_manager
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    shutdown_paused = asyncio.Event()
    continue_shutdown = asyncio.Event()
    cancel_tasks = manager.cancel_all_tasks
    original = AccuracyDatasetLoader._convert_to_conversations
    error = ValueError("late accuracy conversion failure")

    def convert(
        loader: AccuracyDatasetLoader, problems: list[BenchmarkProblem]
    ) -> list[Conversation]:
        loop.call_soon_threadsafe(started.set)
        try:
            if not release.wait(timeout=3):
                raise TimeoutError("test did not release accuracy conversion")
            if fail_conversion:
                raise error
            return original(loader, problems)
        finally:
            loop.call_soon_threadsafe(finished.set)

    async def pause_before_cancellation() -> None:
        shutdown_paused.set()
        await continue_shutdown.wait()
        await cancel_tasks()

    monkeypatch.setattr(
        accuracy_dataset_loader,
        "load_benchmark_problems",
        AsyncMock(return_value=[_make_problem()]),
    )
    monkeypatch.setattr(AccuracyDatasetLoader, "_convert_to_conversations", convert)
    monkeypatch.setattr(manager, "cancel_all_tasks", pause_before_cancellation)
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
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(configure, timeout=5)
        await asyncio.wait_for(finished.wait(), timeout=5)
    finally:
        release.set()
        continue_shutdown.set()
        await asyncio.gather(configure, return_exceptions=True)
        if stop is not None:
            await stop

    assert manager._backing_store is None
    assert manager.dataset == {}
    assert not manager.dataset_configured.is_set()
    manager.publish.assert_not_awaited()


@pytest.mark.asyncio
async def test_accuracy_configuration_preserves_ordinary_error_and_notification(
    accuracy_manager: DatasetManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = ValueError("invalid accuracy conversion")
    monkeypatch.setattr(
        accuracy_dataset_loader,
        "load_benchmark_problems",
        AsyncMock(return_value=[_make_problem()]),
    )
    with (
        patch.object(
            AccuracyDatasetLoader, "_convert_to_conversations", side_effect=error
        ),
        pytest.raises(ValueError) as caught,
    ):
        await accuracy_manager._profile_configure_command(
            Command(cid="configure", cmd=CommandType.PROFILE_CONFIGURE)
        )
    assert caught.value is error
    accuracy_manager.publish.assert_awaited_once()
    notification = accuracy_manager.publish.await_args.args[0]
    assert isinstance(notification, DatasetConfigurationFailedNotification)
    assert notification.error == "ValueError: invalid accuracy conversion"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_load_conversion_allows_heartbeats_and_cancellation(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    """Gate real model construction while the async caller remains responsive."""
    run = _make_run(system_prompt="Answer concisely.")
    run.random_seed = 42
    loader = AccuracyDatasetLoader(run=run)
    manager = DatasetManager(run=run)
    manager.control_client.send = AsyncMock()
    manager._registration_complete = True
    problems = [
        BenchmarkProblem(
            prompt=f"NVIDIA GPU question {index}",
            ground_truth=str(index),
            task=f"task-{index}",
            raw_messages=[{"role": "user", "content": f"Question {index}"}],
            metadata={"generation_size": index + 1, "stop_sequence": ["\n"]},
        )
        for index in range(3)
    ]
    expected = loader._convert_to_conversations(problems)
    load_problems = AsyncMock(return_value=problems)
    monkeypatch.setattr(
        accuracy_dataset_loader, "load_benchmark_problems", load_problems
    )
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    thread_ids: list[int] = []

    def gated_turn(**kwargs: Any) -> Turn:
        thread_ids.append(threading.get_ident())
        if len(thread_ids) == 1:
            loop.call_soon_threadsafe(started.set)
            if not release.wait(timeout=3):
                raise TimeoutError("accuracy conversion blocked heartbeats")
        turn = Turn(**kwargs)
        if len(thread_ids) == len(problems):
            finished.set()
        return turn

    monkeypatch.setattr(accuracy_dataset_loader, "Turn", gated_turn)
    loading = asyncio.create_task(loader.load())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert not loading.done()
        for _ in range(3):
            await manager._heartbeat_task()
        assert manager.control_client.send.await_count == 3
        assert all(
            isinstance(call.args[0], Heartbeat)
            for call in manager.control_client.send.await_args_list
        )
        assert not loading.done()
        if cancel:
            loading.cancel()
            with pytest.raises(asyncio.CancelledError):
                await loading
            assert not finished.is_set()
        release.set()
        if cancel:
            assert await asyncio.to_thread(finished.wait, 5)
            assert loading.cancelled()
        else:
            actual = await asyncio.wait_for(loading, timeout=5)
            assert [item.model_dump_json() for item in actual] == [
                item.model_dump_json() for item in expected
            ]
        assert len(thread_ids) == len(problems)
        assert len(set(thread_ids)) == 1
        assert thread_ids[0] != threading.get_ident()
        load_problems.assert_awaited_once_with(run)
    finally:
        release.set()
        await asyncio.gather(loading, return_exceptions=True)


@pytest.mark.asyncio
async def test_load_conversion_preserves_original_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = AccuracyDatasetLoader(run=_make_run())
    error = ValueError("invalid accuracy turn")
    monkeypatch.setattr(
        accuracy_dataset_loader,
        "load_benchmark_problems",
        AsyncMock(return_value=[_make_problem()]),
    )
    with (
        patch.object(accuracy_dataset_loader, "Turn", side_effect=error),
        pytest.raises(ValueError) as caught,
    ):
        await loader.load()
    assert caught.value is error


class TestAccuracyDatasetLoaderSystemPrompt:
    def test_system_prompt_prepended_to_texts_for_completions(self) -> None:
        """system_prompt is prepended to turn.texts so the completions endpoint receives it."""
        loader = AccuracyDatasetLoader(run=_make_run(system_prompt="Answer concisely."))
        conversations = loader._convert_to_conversations(
            [_make_problem(prompt="What is 2+2?")]
        )

        turn = conversations[0].turns[0]
        assert turn.texts[0].contents[0] == "Answer concisely.\n\nWhat is 2+2?"

    def test_loaded_turn_formats_on_completions_endpoint(self) -> None:
        """The turn also carries raw_messages, which completions must not reject."""
        loader = AccuracyDatasetLoader(run=_make_run(system_prompt="Answer concisely."))
        conversations = loader._convert_to_conversations(
            [_make_problem(prompt="What is 2+2?")]
        )
        model_endpoint = create_model_endpoint(EndpointType.COMPLETIONS)
        endpoint = create_endpoint_with_mock_transport(
            CompletionsEndpoint, model_endpoint
        )

        payload = endpoint.format_payload(
            create_request_info(
                model_endpoint=model_endpoint, turns=conversations[0].turns
            )
        )

        assert payload["prompt"] == "Answer concisely.\n\nWhat is 2+2?"

    def test_system_prompt_also_in_raw_messages_for_chat(self) -> None:
        """system_prompt is the first raw_message so the chat endpoint also receives it."""
        loader = AccuracyDatasetLoader(run=_make_run(system_prompt="Answer concisely."))
        conversations = loader._convert_to_conversations([_make_problem()])

        turn = conversations[0].turns[0]
        assert turn.raw_messages is not None
        assert turn.raw_messages[0] == {
            "role": "system",
            "content": "Answer concisely.",
        }

    def test_no_system_prompt_leaves_texts_unchanged(self) -> None:
        """Without a system_prompt, turn.texts contains only the problem prompt."""
        loader = AccuracyDatasetLoader(run=_make_run(system_prompt=None))
        conversations = loader._convert_to_conversations(
            [_make_problem(prompt="What is 2+2?")]
        )

        turn = conversations[0].turns[0]
        assert turn.texts[0].contents[0] == "What is 2+2?"

    def test_no_system_prompt_raw_messages_has_no_system_role(self) -> None:
        """Without a system_prompt, raw_messages contains only the user turn."""
        loader = AccuracyDatasetLoader(run=_make_run(system_prompt=None))
        conversations = loader._convert_to_conversations([_make_problem()])

        turn = conversations[0].turns[0]
        assert turn.raw_messages is not None
        roles = [m["role"] for m in turn.raw_messages]
        assert "system" not in roles

    @pytest.mark.asyncio
    async def test_load_raises_on_empty_problems(self) -> None:
        """load() raises ValueError when the benchmark returns no problems."""
        loader = AccuracyDatasetLoader(run=_make_run())

        with (
            patch(
                "aiperf.dataset.loader.accuracy_dataset_loader.load_benchmark_problems",
                return_value=[],
            ),
            pytest.raises(ValueError, match="returned 0 problems"),
        ):
            await loader.load()

    def test_system_prompt_applied_to_all_problems(self) -> None:
        """system_prompt is prepended to every problem's texts, not just the first."""
        loader = AccuracyDatasetLoader(run=_make_run(system_prompt="Be brief."))
        problems = [_make_problem(prompt=f"Q{i}") for i in range(3)]
        conversations = loader._convert_to_conversations(problems)

        for i, conv in enumerate(conversations):
            assert conv.turns[0].texts[0].contents[0] == f"Be brief.\n\nQ{i}"


class TestAccuracyDatasetLoaderRawMessages:
    def test_prebuilt_raw_messages_passed_through_unchanged(self) -> None:
        """When problem.raw_messages is set, Turn.raw_messages receives them as-is."""
        loader = AccuracyDatasetLoader(run=_make_run())
        problem = BenchmarkProblem(
            prompt="What is 2+2?",
            ground_truth="A",
            task="math",
            raw_messages=[
                {"role": "user", "content": "Q1?"},
                {"role": "assistant", "content": " A"},
                {"role": "user", "content": "What is 2+2?"},
            ],
        )

        conversations = loader._convert_to_conversations([problem])

        turn = conversations[0].turns[0]
        assert turn.raw_messages == [
            {"role": "user", "content": "Q1?"},
            {"role": "assistant", "content": " A"},
            {"role": "user", "content": "What is 2+2?"},
        ]

    def test_accuracy_ground_truth_stamped_on_conversation(self) -> None:
        """_convert_to_conversations stamps problem.ground_truth onto Conversation."""
        loader = AccuracyDatasetLoader(run=_make_run())
        problem = _make_problem(ground_truth="C")

        conversations = loader._convert_to_conversations([problem])

        assert conversations[0].accuracy_ground_truth == "C"

    def test_accuracy_task_stamped_on_conversation(self) -> None:
        """_convert_to_conversations stamps problem.task onto Conversation."""
        loader = AccuracyDatasetLoader(run=_make_run())
        problem = BenchmarkProblem(
            prompt="Q?", ground_truth="B", task="abstract_algebra"
        )

        conversations = loader._convert_to_conversations([problem])

        assert conversations[0].accuracy_task == "abstract_algebra"

    def test_metadata_propagates_accuracy_fields(self) -> None:
        """Conversation.metadata() carries accuracy fields into ConversationMetadata."""
        loader = AccuracyDatasetLoader(run=_make_run())
        problem = BenchmarkProblem(prompt="Q?", ground_truth="D", task="virology")

        conversations = loader._convert_to_conversations([problem])
        meta = conversations[0].metadata()

        assert meta.accuracy_ground_truth == "D"
        assert meta.accuracy_task == "virology"

    def test_system_prompt_prepended_to_prebuilt_raw_messages(self) -> None:
        """system_prompt is inserted at index 0 of pre-built raw_messages."""
        loader = AccuracyDatasetLoader(run=_make_run(system_prompt="Be concise."))
        problem = BenchmarkProblem(
            prompt="What is 2+2?",
            ground_truth="A",
            task="math",
            raw_messages=[
                {"role": "user", "content": "What is 2+2?"},
            ],
        )

        conversations = loader._convert_to_conversations([problem])

        turn = conversations[0].turns[0]
        assert turn.raw_messages is not None
        assert turn.raw_messages[0] == {"role": "system", "content": "Be concise."}
        assert turn.raw_messages[1] == {"role": "user", "content": "What is 2+2?"}


class TestDefaultSystemPromptResolution:
    """Per-benchmark ``default_system_prompt`` metadata injection.

    The trt-llm AIME recipe sets a ``Please reason step by step, and
    put your final answer within \\boxed{}.`` system prompt via its
    ``aime_test.json``. We mirror that by reading
    ``default_system_prompt`` from plugin metadata when the user
    hasn't passed ``--accuracy-system-prompt``. Documented in
    ``docs/accuracy/accuracy-benchmarking.md`` so users see what
    aiperf injects on their behalf.
    """

    def test_user_override_wins_over_metadata_default(self) -> None:
        loader = AccuracyDatasetLoader(run=_make_run(system_prompt="user-supplied"))
        problem = _make_problem()
        with patch(
            "aiperf.dataset.loader.accuracy_dataset_loader.plugins.get_metadata",
            return_value={"default_system_prompt": "metadata-default"},
        ):
            conversations = loader._convert_to_conversations([problem])
        turn = conversations[0].turns[0]
        assert turn.raw_messages is not None
        assert turn.raw_messages[0] == {
            "role": "system",
            "content": "user-supplied",
        }

    def test_metadata_default_used_when_user_unset(self) -> None:
        loader = AccuracyDatasetLoader(run=_make_run(system_prompt=None))
        problem = _make_problem()
        with patch(
            "aiperf.dataset.loader.accuracy_dataset_loader.plugins.get_metadata",
            return_value={
                "default_system_prompt": "Please reason step by step, "
                "and put your final answer within \\boxed{}."
            },
        ):
            conversations = loader._convert_to_conversations([problem])
        turn = conversations[0].turns[0]
        assert turn.raw_messages is not None
        assert turn.raw_messages[0]["role"] == "system"
        assert "reason step by step" in turn.raw_messages[0]["content"]

    def test_no_system_prompt_when_neither_set(self) -> None:
        loader = AccuracyDatasetLoader(run=_make_run(system_prompt=None))
        problem = _make_problem()
        with patch(
            "aiperf.dataset.loader.accuracy_dataset_loader.plugins.get_metadata",
            return_value={},
        ):
            conversations = loader._convert_to_conversations([problem])
        turn = conversations[0].turns[0]
        assert turn.raw_messages is not None
        roles = [m["role"] for m in turn.raw_messages]
        assert "system" not in roles

    def test_empty_string_metadata_default_treated_as_none(self) -> None:
        """Empty-string metadata default is dropped (not injected as a
        zero-length system message)."""
        loader = AccuracyDatasetLoader(run=_make_run(system_prompt=None))
        problem = _make_problem()
        with patch(
            "aiperf.dataset.loader.accuracy_dataset_loader.plugins.get_metadata",
            return_value={"default_system_prompt": ""},
        ):
            conversations = loader._convert_to_conversations([problem])
        turn = conversations[0].turns[0]
        roles = [m["role"] for m in turn.raw_messages]
        assert "system" not in roles
