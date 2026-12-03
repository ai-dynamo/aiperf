# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tool_executor plugin category: what runs between a session's turns."""

from unittest.mock import AsyncMock, Mock

from aiperf.common.models import LiveToolsRecord, Turn
from aiperf.config.dataset.live_tools import LiveToolsConfig
from aiperf.plugin import plugins
from aiperf.plugin.enums import PluginType
from aiperf.workers.live_tools import LiveToolRunner
from aiperf.workers.tool_executor import (
    RecordedDelayExecutor,
    ToolExecutorProtocol,
    tool_executor,
)
from tests.harness import mock_plugin


def _run(live_tools: LiveToolsConfig | None) -> Mock:
    run = Mock()
    run.cfg.get_default_dataset.return_value = Mock(live_tools=live_tools)
    return run


def test_recorded_delay_is_the_built_in_executor() -> None:
    assert plugins.has_entry(PluginType.TOOL_EXECUTOR, "recorded_delay")
    cls = plugins.get_class(PluginType.TOOL_EXECUTOR, "recorded_delay")
    assert cls is RecordedDelayExecutor


def test_executors_follow_the_protocol() -> None:
    assert isinstance(RecordedDelayExecutor(), ToolExecutorProtocol)
    assert isinstance(
        LiveToolRunner(LiveToolsConfig(driver="noop", image="i"), Mock()),
        ToolExecutorProtocol,
    )


def test_no_executor_without_live_tools() -> None:
    assert tool_executor(_run(None), "w1") is None


def test_the_configured_executor_is_built_per_worker() -> None:
    built = []

    class Executor(RecordedDelayExecutor):
        def __init__(self, run, worker_id: str) -> None:
            super().__init__(run, worker_id)
            built.append(worker_id)

    with mock_plugin(PluginType.TOOL_EXECUTOR, "custom", Executor):
        executor = tool_executor(_run(LiveToolsConfig(executor="custom")), "w1")
    assert isinstance(executor, Executor) and built == ["w1"]


async def test_recorded_delay_waits_the_turns_delay_and_reports_it(
    monkeypatch,
) -> None:
    sleep = AsyncMock()
    monkeypatch.setattr("aiperf.workers.tool_executor.asyncio.sleep", sleep)
    executor = RecordedDelayExecutor()
    await executor.start()
    executor.begin("x1", Mock())
    await executor.run_before("x1", Turn(recorded_delay_ms=1500), 1)

    sleep.assert_awaited_once_with(1.5)
    record = executor.take("x1")
    assert isinstance(record, LiveToolsRecord) and record.recorded_delay_ms == 1500
    assert executor.take("x1") is None
    executor.end("x1")
    await executor.close()
