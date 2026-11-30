# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live-tool mode in the worker: run a recorded session's tool calls in a
sandbox in place of each turn's recorded delay.

A turn of an agentperf session carries the results of the tool calls the
assistant made just before it, and its recorded delay is the time those calls
took. The worker that owns the session runs them after the previous turn's
response and before returning that turn's credit; the loader cleared the
delays, so the next turn is issued as soon as the credit returns. The phase's
result is reported on the next turn's record, beside the recorded delay it
replaced. Tool output never reaches the model: the next request is the
recorded one.

Sandboxes live in the worker, one per session tree: an agent and the
subagents it spawns (DAG datasets) work in one filesystem, so they share the
sandbox of the tree's root (``root_correlation_id``). Sticky routing keeps
every turn of a session on one worker and starts a subagent on its agent's
worker while the agent runs, so the sandbox sits next to the session state,
needs no other process, and scales with the workers. A subagent that lands
on another worker has no sandbox there and waits its recorded delays.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import platform
import re
import tempfile
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import orjson

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.models import (
    Conversation,
    LiveToolCallRecord,
    LiveToolsRecord,
    Turn,
)
from aiperf.common.path_safety import safe_read_template_path
from aiperf.config.dataset.live_tools import LiveToolsConfig

_logger = AIPerfLogger(__name__)
_WORKDIR = re.compile(r"Working directory: (\S+)")
_NS = 1_000_000_000


class ToolTurn(Protocol):
    """One turn's calls as a tool session ran them."""

    records: list[dict[str, Any]]
    start_wait_s: float
    suspend_wait_s: float
    lost: bool


class ToolSession(Protocol):
    """One session's sandbox (``dynamo.sandbox.agent_tools.AgentSession``)."""

    async def start(self) -> str: ...

    async def run_turn(self, turn: int, calls: list[dict[str, Any]]) -> ToolTurn: ...

    async def close(self) -> None: ...


class ToolExecutor(Protocol):
    """Creates the sandboxes of the sessions on one worker."""

    async def start(self) -> None: ...

    def session(
        self,
        session_id: str,
        image: str,
        workdir: str,
        recorded_outputs: Iterable[str],
    ) -> ToolSession:
        """``recorded_outputs`` are the session's recorded tool results, which
        show the agent harness version whose output layouts the tools print."""
        ...

    async def close(self) -> None: ...


class DynamoSandboxExecutor:
    """A dynamo.sandbox service in this worker's process, with the configured driver."""

    def __init__(self, config: LiveToolsConfig, worker_id: str) -> None:
        self.config = config
        self.worker_id = worker_id
        self._service: Any = None
        self._tools: Any = None

    async def start(self) -> None:
        try:
            from dynamo.sandbox.agent_tools import AgentTools, ToolOptions
            from dynamo.sandbox.client import LocalSandboxClient
            from dynamo.sandbox.driver import load_driver
            from dynamo.sandbox.service import SandboxService
        except ImportError as e:
            raise RuntimeError(
                "live-tool mode needs the dynamo-sandbox package in AIPerf's "
                f"environment: {e}"
            ) from e
        options = dict(self.config.driver_options)
        # A starting driver removes sandboxes in its state directory that it
        # does not hold, so workers sharing one would destroy each other's.
        base = options.get("state_dir") or Path(tempfile.gettempdir()) / (
            f"aiperf-live-tools-{os.getuid()}"
        )
        options["state_dir"] = str(Path(base) / re.sub(r"[^\w.-]", "_", self.worker_id))
        self._service = SandboxService(load_driver(self.config.driver, options))
        await self._service.start()
        arch = "arm64" if platform.machine() in ("aarch64", "arm64") else "amd64"
        self._tools = AgentTools(
            LocalSandboxClient(self._service),
            ToolOptions(
                platform=f"linux/{arch}",
                tool_timeout_s=self.config.timeout,
                suspend=self.config.suspend,
                network=self.config.network,
                cpu_millicores=round(self.config.cpus * 1000),
                memory_gib=self.config.memory_gib,
            ),
            run_id=f"aiperf-{self.worker_id}",
        )

    def session(
        self,
        session_id: str,
        image: str,
        workdir: str,
        recorded_outputs: Iterable[str],
    ) -> ToolSession:
        from dynamo.sandbox.agent_tools import opencode_of

        return self._tools.session(
            session_id, image, workdir, opencode=opencode_of(recorded_outputs) or "0"
        )

    async def close(self) -> None:
        if self._service is not None:
            await self._service.close()


def workdir_of(messages: list[dict[str, Any]]) -> str | None:
    """The working directory opencode states in its system prompt."""
    for message in messages:
        if message.get("role") == "system":
            found = _WORKDIR.search(str(message.get("content") or ""))
            if found:
                return found.group(1)
    return None


def image_for(
    template: str,
    workdir: str | None,
    conversation_id: str,
    repos: dict[str, str] | None = None,
) -> str | None:
    """A session's image from the template; None when the template names a
    repository, the session works outside /home/user/<repo> and ``repos``
    names none for it."""
    repo = ""
    if workdir and workdir.startswith("/home/user/"):
        repo = workdir.split("/")[-1]
    elif repos:
        repo = repos.get(conversation_id, "")
    if not repo and ("{repo}" in template or "{repo_lower}" in template):
        return None
    return template.format(repo=repo, repo_lower=repo.lower(), id=conversation_id)


def recorded_outputs(conversation: Conversation) -> Iterator[str]:
    """The recorded tool results of a conversation, in order."""
    for turn in conversation.turns:
        for message in turn.raw_messages or []:
            if message.get("role") == "tool" and isinstance(
                message.get("content"), str
            ):
                yield message["content"]


def carried_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The tool calls whose results end this request: those of the assistant
    message just before the trailing tool messages, as dynamo.sandbox runs
    them (id, name, parsed arguments, recorded output size)."""
    end = len(messages)
    start = end
    while start > 0 and messages[start - 1].get("role") == "tool":
        start -= 1
    if start in (0, end) or messages[start - 1].get("role") != "assistant":
        return []
    outputs = {
        m.get("tool_call_id"): len(str(m.get("content") or "").encode())
        for m in messages[start:]
    }
    calls = []
    for call in messages[start - 1].get("tool_calls") or []:
        function = call.get("function") or {}
        raw = function.get("arguments") or ""
        try:
            args = raw if isinstance(raw, dict) else (orjson.loads(raw) if raw else {})
        except orjson.JSONDecodeError:
            args = {"_unparsed": raw}
        calls.append(
            {
                "id": call.get("id") or "",
                "name": function.get("name") or "",
                "args": args if isinstance(args, dict) else {"_unparsed": raw},
                "recorded_bytes": outputs.get(call.get("id")),
            }
        )
    return calls


@dataclass
class _Session:
    """The sandbox of one session tree on this worker."""

    conversation_id: str
    image: str | None
    workdir: str
    tools: ToolSession | None = None
    opening: asyncio.Task | None = None
    broken: str | None = None
    members: set[str] = field(default_factory=set)
    """The tree's sessions on this worker (x_correlation_id) that have not ended."""
    pending: dict[str, LiveToolsRecord] = field(default_factory=dict)
    """Per member, the tool phase that ran before its next request."""
    create_ns: int | None = None
    create_reported: bool = False


class LiveToolRunner:
    """The live-tool sessions of one worker."""

    def __init__(self, config: LiveToolsConfig, executor: ToolExecutor) -> None:
        self.config = config
        self.executor = executor
        self._sessions: dict[str, _Session] = {}
        """Sandbox state per session tree, by root correlation ID."""
        self._roots: dict[str, str] = {}
        """Each member session's tree root."""
        self._closing: set[asyncio.Task] = set()
        self._repos = _load_repos(config.repos)

    async def start(self) -> None:
        await self.executor.start()

    def begin(
        self,
        x_correlation_id: str,
        conversation: Conversation,
        root_correlation_id: str | None = None,
    ) -> None:
        """A session's first credit on this worker: join its tree's sandbox,
        or, for a tree's root, start creating one, so it is ready by the
        session's first tool phase."""
        if x_correlation_id in self._roots:
            return
        root = root_correlation_id or x_correlation_id
        self._roots[x_correlation_id] = root
        state = self._sessions.get(root)
        if state is not None:
            state.members.add(x_correlation_id)
            return
        if root != x_correlation_id:
            state = _Session(
                conversation_id=conversation.session_id,
                image=None,
                workdir="/",
                broken="its agent's sandbox is not on this worker",
                members={x_correlation_id},
            )
            self._sessions[root] = state
            _logger.warning(
                f"live tools: subagent {conversation.session_id} {state.broken}; "
                "it waits its recorded delays instead"
            )
            return
        messages = conversation.turns[0].raw_messages if conversation.turns else None
        workdir = workdir_of(messages or [])
        state = _Session(
            conversation_id=conversation.session_id,
            image=image_for(
                self.config.image, workdir, conversation.session_id, self._repos
            ),
            workdir=workdir or "/",
            members={x_correlation_id},
        )
        self._sessions[root] = state
        if state.image is None:
            state.broken = (
                f"no image: working directory {workdir!r} names no repository"
            )
            _logger.warning(
                f"live tools: session {conversation.session_id} {state.broken}; "
                "it waits its recorded delays instead"
            )
            return
        state.tools = self.executor.session(
            x_correlation_id, state.image, state.workdir, recorded_outputs(conversation)
        )
        state.opening = asyncio.ensure_future(_timed(state, state.tools.start()))

    def _state(self, x_correlation_id: str) -> _Session | None:
        root = self._roots.get(x_correlation_id)
        return None if root is None else self._sessions.get(root)

    def take(self, x_correlation_id: str) -> LiveToolsRecord | None:
        """The tool phase that ran before this session's next request."""
        state = self._state(x_correlation_id)
        return None if state is None else state.pending.pop(x_correlation_id, None)

    async def run_before(
        self, x_correlation_id: str, turn: Turn, turn_index: int
    ) -> None:
        """Run the recorded calls whose results ``turn`` carries, in place of
        its recorded delay. Failures are kept on the record, never raised."""
        state = self._state(x_correlation_id)
        if state is None:
            return
        began = time.perf_counter_ns()
        record = LiveToolsRecord(
            recorded_delay_ms=turn.recorded_delay_ms, tool_time_ns=0
        )
        if state.opening is not None and state.broken is None:
            try:
                await asyncio.shield(state.opening)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                state.broken = f"sandbox not created: {type(e).__name__}: {e}"
                _logger.warning(
                    f"live tools: session {state.conversation_id} {state.broken}"
                )
        record.start_wait_ns = time.perf_counter_ns() - began
        if state.create_ns is not None and not state.create_reported:
            record.create_ns = state.create_ns
            state.create_reported = True
        if state.broken is not None or state.tools is None:
            # No sandbox to spend the time in: keep the recorded pacing.
            record.error = state.broken
            await asyncio.sleep((turn.recorded_delay_ms or 0) / 1000)
        else:
            calls = carried_tool_calls(turn.raw_messages or [])
            try:
                result = await state.tools.run_turn(turn_index, calls)
                record.suspend_wait_ns = int(result.suspend_wait_s * _NS)
                record.calls = [_call_record(r) for r in result.records]
                if result.lost:
                    state.broken = "sandbox lost"
                    record.error = state.broken
            except asyncio.CancelledError:
                raise
            except Exception as e:
                record.error = f"{type(e).__name__}: {e}"
        record.tool_time_ns = time.perf_counter_ns() - began
        state.pending[x_correlation_id] = record

    def end(self, x_correlation_id: str) -> None:
        """The session is over on this worker. When it was the last of its
        tree here, destroy the tree's sandbox in the background."""
        root = self._roots.pop(x_correlation_id, None)
        state = None if root is None else self._sessions.get(root)
        if state is None:
            return
        state.members.discard(x_correlation_id)
        state.pending.pop(x_correlation_id, None)
        if state.members:
            return
        del self._sessions[root]
        if state.tools is None:
            return
        task = asyncio.ensure_future(self._close(state))
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    async def _close(self, state: _Session) -> None:
        if state.opening is not None and not state.opening.done():
            state.opening.cancel()
        if state.opening is not None:
            # Its failure was already reported by the tool phase that met it.
            with contextlib.suppress(BaseException):
                await state.opening
        try:
            await state.tools.close()  # type: ignore[union-attr]
        except Exception as e:
            _logger.warning(
                f"live tools: closing session {state.conversation_id}: {e!r}"
            )

    async def close(self) -> None:
        """Destroy every remaining sandbox, then stop the executor."""
        for x_correlation_id in list(self._roots):
            self.end(x_correlation_id)
        if self._closing:
            await asyncio.gather(*self._closing, return_exceptions=True)
        await self.executor.close()


async def _timed(state: _Session, opening: Any) -> Any:
    began = time.perf_counter_ns()
    result = await opening
    state.create_ns = time.perf_counter_ns() - began
    return result


def _load_repos(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    text = safe_read_template_path(path)
    if text is None:
        raise RuntimeError(f"live tools: cannot read the repos map {path!r}")
    repos = orjson.loads(text)
    if not isinstance(repos, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in repos.items()
    ):
        raise RuntimeError(
            f"live tools: {path!r} must map conversation IDs to repository names"
        )
    return repos


def _ns(seconds: Any) -> int | None:
    return None if seconds is None else max(0, int(seconds * _NS))


def _call_record(record: dict[str, Any]) -> LiveToolCallRecord:
    return LiveToolCallRecord(
        tool=str(record.get("tool") or ""),
        status=str(record.get("status") or "error"),
        exit_code=record.get("exit_code"),
        duration_ns=_ns(record.get("total_s")),
        queue_ns=_ns(record.get("queue_s")),
        resume_ns=_ns(record.get("resume_s")),
        run_ns=_ns(record.get("run_s")),
        guest_run_ns=_ns(record.get("guest_run_s")),
        error=record.get("error"),
        call_id=record.get("id") or None,
        out_bytes=record.get("out_bytes"),
    )


def live_tool_runner(config: LiveToolsConfig, worker_id: str) -> LiveToolRunner:
    """The runner a worker uses: dynamo.sandbox in its own process."""
    return LiveToolRunner(config, DynamoSandboxExecutor(config, worker_id))
