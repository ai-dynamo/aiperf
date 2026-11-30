# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What happens in the gap between a session's turns, worker-side.

A recorded agent session pauses between its turns while the agent runs
tools. By default the timing strategy waits each turn's recorded delay. With
live tools set, a ``tool_executor`` plugin owns that gap instead:

- The loader clears the delays and keeps them on ``Turn.recorded_delay_ms``.
- The worker that owns the session calls the executor after each response,
  before the credit returns.
- The executor's record of the gap goes on the session's next request.

The executor runs in the worker rather than in the timing strategy because
the work scales with sessions. Workers are many processes, and sticky
routing keeps a session, and the sandbox next to it, on one of them. The
timing manager is a single process already busy at high concurrency.

A plugin registers under the ``tool_executor`` category of its package's
``plugins.yaml`` (entry point group ``aiperf.plugins``). AIPerf constructs
it once per worker as ``cls(run, worker_id)`` and selects it by name with
``--live-tools-executor``:

- ``recorded_delay`` is built in and waits each turn's recorded delay in the
  worker, the same pause the timing strategy would have made.
- ``dynamo_sandbox`` is registered by the dynamo-sandbox package. It runs
  the recorded tool calls in sandboxes, on ``aiperf.workers.live_tools.LiveToolRunner``.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from aiperf.common.models import Conversation, LiveToolsRecord, Turn
from aiperf.config.dataset.live_tools import live_tools_config

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun


@runtime_checkable
class ToolExecutorProtocol(Protocol):
    """One worker's handler of the gaps between its sessions' turns.

    Sessions are keyed by ``x_correlation_id``. ``root_correlation_id`` names
    a session's tree (an agent and the subagents it spawned), which may share
    state such as one sandbox. Calls for a session arrive in this order:
    ``begin`` on its first credit, then for each later turn ``take`` before
    the request and ``run_before`` after the previous response, and ``end``
    when it is over. Failures go on the records and are never raised.
    """

    async def start(self) -> None:
        """Before the worker takes credits."""
        ...

    def begin(
        self,
        x_correlation_id: str,
        conversation: Conversation,
        root_correlation_id: str | None = None,
    ) -> None:
        """A session's first credit on this worker."""
        ...

    async def run_before(
        self, x_correlation_id: str, turn: Turn, turn_index: int
    ) -> None:
        """The gap before ``turn``. Its recorded delay is ``turn.recorded_delay_ms``."""
        ...

    def take(self, x_correlation_id: str) -> LiveToolsRecord | None:
        """The record of the gap before this session's next request, once."""
        ...

    def end(self, x_correlation_id: str) -> None:
        """The session is over on this worker."""
        ...

    async def close(self) -> None:
        """The worker stops."""
        ...


class RecordedDelayExecutor:
    """Waits each turn's recorded delay in the worker: the timing strategy's
    pause, moved to the gap hook. A template for executors that stand in for
    the tools some other way."""

    def __init__(self, run: BenchmarkRun | None = None, worker_id: str = "") -> None:
        self._pending: dict[str, LiveToolsRecord] = {}

    async def start(self) -> None:
        pass

    def begin(
        self,
        x_correlation_id: str,
        conversation: Conversation,
        root_correlation_id: str | None = None,
    ) -> None:
        pass

    async def run_before(
        self, x_correlation_id: str, turn: Turn, turn_index: int
    ) -> None:
        began = time.perf_counter_ns()
        await asyncio.sleep((turn.recorded_delay_ms or 0) / 1000)
        self._pending[x_correlation_id] = LiveToolsRecord(
            recorded_delay_ms=turn.recorded_delay_ms,
            tool_time_ns=time.perf_counter_ns() - began,
        )

    def take(self, x_correlation_id: str) -> LiveToolsRecord | None:
        return self._pending.pop(x_correlation_id, None)

    def end(self, x_correlation_id: str) -> None:
        self._pending.pop(x_correlation_id, None)

    async def close(self) -> None:
        self._pending.clear()


def tool_executor(run: BenchmarkRun, worker_id: str) -> ToolExecutorProtocol | None:
    """The worker's tool executor, or None when live tools are off."""
    config = live_tools_config(run.cfg.get_default_dataset())
    if config is None:
        return None
    from aiperf.plugin import plugins
    from aiperf.plugin.enums import PluginType

    return plugins.get_class(PluginType.TOOL_EXECUTOR, config.executor)(run, worker_id)
