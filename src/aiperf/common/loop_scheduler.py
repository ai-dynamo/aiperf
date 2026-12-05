# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
High-performance coroutine scheduler for asyncio/uvloop with automatic cleanup.

Wraps asyncio's low-level scheduling (call_later, call_at, call_soon) and solves:

1. **Coroutine lifecycle**: Closes unawaited coroutines on cancellation to prevent
   "coroutine was never awaited" warnings and resource leaks.

2. **Time domain bridging**: Converts perf_counter_ns and perf_counter timestamps to loop.time()
   for precise absolute-time scheduling (e.g., trace replay).

3. **Centralized cleanup**: Cancel all pending/running work atomically on shutdown.

Example::

    scheduler = LoopScheduler()
    scheduler.schedule_later(1.5, send_request())
    scheduler.schedule_at_perf_ns(target_ns, send_request())

    # Shutdown
    cancelled_tasks = scheduler.cancel_all()
    await asyncio.gather(*cancelled_tasks, return_exceptions=True)
"""

import asyncio
import time
from collections.abc import Callable, Coroutine
from typing import TypeAlias

from aiperf.common.constants import NANOS_PER_SECOND

HandleId: TypeAlias = int
"""Unique identifier for a scheduled coroutine that can be used to cancel it."""


class LoopScheduler:
    """
    Schedule coroutines with automatic tracking and cleanup.

    Two-state model:
        - **Pending**: Timer scheduled, not yet fired (in _handles dict)
        - **Running**: Timer fired, coroutine executing (in _tasks set)

    Thread Safety: NOT thread-safe. Call from event loop thread only.
    Performance: O(1) tracking via dict/set, ~1μs overhead per schedule.
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop | None = None,
        exception_handler: Callable[[asyncio.Task], None] | None = None,
    ) -> None:
        """
        Args:
            loop: Event loop to use. If None, uses asyncio.get_running_loop().
                Must be called from within an async context if loop is not provided.
            exception_handler: Called when a task raises an unhandled exception.
        """
        self._loop: asyncio.AbstractEventLoop = loop or asyncio.get_running_loop()
        self._tasks: set[asyncio.Task] = set()
        # Logical group of each running task started for a grouped timer (or a
        # grouped zero-delay schedule). Lets callers ask whether a group still
        # has a coroutine in progress after its timers have all fired.
        self._task_groups: dict[asyncio.Task, str] = {}
        # Maps handle ID → (handle, coroutine) so we can close() coroutines when handles are cancelled.
        # Use id(handle) as key to avoid recursion when handles contain circular refs (handle_container).
        self._handles: dict[
            HandleId, tuple[asyncio.TimerHandle | asyncio.Handle, Coroutine]
        ] = {}
        # Optional logical replay-tree ownership for pending timers. Kept in a
        # parallel map so the long-standing ``_handles`` tuple contract remains
        # stable for tests and diagnostics.
        self._handle_groups: dict[HandleId, str] = {}
        # group_id -> its pending handle IDs in registration order (dict used as
        # an ordered set), so per-group lookups touch only that group's timers.
        self._group_handles: dict[str, dict[HandleId, None]] = {}
        self._exception_handler: Callable[[asyncio.Task], None] | None = (
            exception_handler
        )
        self._drain_observer: Callable[[], None] | None = None
        self._group_task_observer: Callable[[str], None] | None = None

    def set_exception_handler(self, handler: Callable[[asyncio.Task], None]) -> None:
        """Set callback for unhandled task exceptions."""
        self._exception_handler = handler

    def set_drain_observer(self, observer: Callable[[], None] | None) -> None:
        """Observe transitions from running work to no running work."""
        self._drain_observer = observer

    def set_group_task_observer(self, observer: Callable[[str], None] | None) -> None:
        """Observe each grouped timer's coroutine finishing (not when cancelled).

        The observer receives the timer's ``group_id``. It runs after the
        coroutine has returned, so anything the coroutine issued is already
        visible to the observer.
        """
        self._group_task_observer = observer

    def _notify_group_task_done(self, group_id: str, task: asyncio.Task) -> None:
        if task.cancelled() or self._group_task_observer is None:
            return
        try:
            self._group_task_observer(group_id)
        except Exception as exc:  # noqa: BLE001
            self._loop.call_exception_handler(
                {
                    "message": "LoopScheduler group task observer failed",
                    "exception": exc,
                    "task": task,
                }
            )

    def _done_callback(self, task: asyncio.Task) -> None:
        """Remove completed task from tracking; invoke exception handler if failed."""
        was_tracked = task in self._tasks
        self._tasks.discard(task)  # discard() is safe if already removed by cancel_all
        self._task_groups.pop(task, None)
        # Must check cancelled() first - calling exception() on a cancelled task raises CancelledError
        if (
            not task.cancelled()
            and task.exception() is not None
            and self._exception_handler is not None
        ):
            self._exception_handler(task)
        if was_tracked and not self._tasks and self._drain_observer is not None:
            try:
                self._drain_observer()
            except Exception as exc:  # noqa: BLE001
                self._loop.call_exception_handler(
                    {
                        "message": "LoopScheduler drain observer failed",
                        "exception": exc,
                        "task": task,
                    }
                )

    def _safe_callback(
        self,
        handle_container: list[asyncio.TimerHandle | asyncio.Handle],
        coro: Coroutine,
    ) -> None:
        """
        Timer callback: transition coroutine from pending to running.

        The handle_container is a single-element list [handle] used to solve a
        chicken-and-egg problem: we need to pass the handle to this callback,
        but the handle doesn't exist until call_later() returns. We pass a
        mutable list, then populate it after call_later() returns.
        """
        group_id = None
        if handle_container[0] is not None:
            group_id = self._untrack_handle(id(handle_container[0]))
        self.execute_async(coro, group_id=group_id)

    def _track_handle_and_return_id(
        self,
        handle: asyncio.TimerHandle | asyncio.Handle,
        coro: Coroutine,
        *,
        group_id: str | None = None,
    ) -> HandleId:
        """Track a handle and coroutine and return the handle ID.

        We use the handle ID as the key to avoid recursion when handles contain circular refs (handle_container).
        Also, we pass the handle id back to the caller instead of the original handle to ensure they
        do not keep a reference to the handle, and do not attempt to cancel it without stopping the coroutine.
        Returning the handle ID forces the caller to use the cancel_handle_id() method to cancel the coroutine.
        """
        handle_id = id(handle)
        self._handles[handle_id] = (handle, coro)
        if group_id is not None:
            self._handle_groups[handle_id] = group_id
            self._group_handles.setdefault(group_id, {})[handle_id] = None
        return handle_id

    def _untrack_handle(self, handle_id: HandleId) -> str | None:
        """Forget a pending handle; returns its group id, if any."""
        self._handles.pop(handle_id, None)
        group_id = self._handle_groups.pop(handle_id, None)
        if group_id is not None:
            members = self._group_handles.get(group_id)
            if members is not None:
                members.pop(handle_id, None)
                if not members:
                    del self._group_handles[group_id]
        return group_id

    def execute_async(
        self, coro: Coroutine, *, group_id: str | None = None
    ) -> asyncio.Task:
        """Execute coroutine asynchronously (creates a task and returns it immediately).

        Returns:
            The task that was created.
            The task will be automatically cleaned up when it completes.
        """
        task = self._loop.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._done_callback)
        if group_id is not None:
            self._task_groups[task] = group_id
        if group_id is not None and self._group_task_observer is not None:
            task.add_done_callback(
                lambda done, group_id=group_id: self._notify_group_task_done(
                    group_id, done
                )
            )
        return task

    def schedule_later(
        self,
        delay_sec: float,
        coro: Coroutine,
        *,
        group_id: str | None = None,
    ) -> HandleId | asyncio.Task:
        """
        Schedule coroutine after a relative delay (seconds).

        Internally, it calls loop.call_later() and returns the handle ID.

        Args:
            delay_sec: Seconds to wait. If <= 0, delegates to execute_async().
            coro: Coroutine object to execute.

        Returns:
            Handle for cancellation. Cancelled coroutines are properly closed.
        """
        if delay_sec <= 0:
            return self.execute_async(coro, group_id=group_id)

        handle_container = [None]
        handle = self._loop.call_later(
            delay_sec, self._safe_callback, handle_container, coro
        )
        handle_container[0] = handle
        return self._track_handle_and_return_id(handle, coro, group_id=group_id)

    def schedule_at(
        self,
        loop_time: float,
        coro: Coroutine,
        *,
        group_id: str | None = None,
    ) -> HandleId | asyncio.Task:
        """
        Schedule coroutine at an absolute loop.time() timestamp.

        Internally, it calls loop.call_at() and returns the handle ID.

        Args:
            loop_time: Target time from loop.time().
            coro: Coroutine object to execute.

        Returns:
            Handle for cancellation. Cancelled coroutines are properly closed.
        """
        handle_container = [None]
        handle = self._loop.call_at(
            loop_time, self._safe_callback, handle_container, coro
        )
        handle_container[0] = handle
        return self._track_handle_and_return_id(handle, coro, group_id=group_id)

    def schedule_at_perf_sec(
        self,
        perf_sec: float,
        coro: Coroutine,
        *,
        group_id: str | None = None,
    ) -> HandleId | asyncio.Task:
        """
        Schedule coroutine at an absolute perf_counter seconds timestamp.

        Bridges between time.perf_counter() (monotonic seconds) and
        loop.time() (event loop's monotonic seconds). Useful for replaying
        traces or scheduling at precise absolute times.

        Args:
            perf_sec: Target time from time.perf_counter().
                      If in the past, delegates to execute_async().
            coro: Coroutine object to execute.

        Returns:
            Handle for cancellation. Cancelled coroutines are properly closed.
            If in the past, returns the task that was created by execute_async().

        Precision: Input is float seconds, uvloop timer resolution is ~1ms.
        """
        # Always sample loop.time() FIRST to avoid early firing bias.
        cur_loop_time, cur_perf_sec = self._loop.time(), time.perf_counter()
        offset_sec = perf_sec - cur_perf_sec

        if offset_sec <= 0:
            return self.execute_async(coro, group_id=group_id)
        return self.schedule_at(cur_loop_time + offset_sec, coro, group_id=group_id)

    def schedule_at_perf_ns(
        self,
        perf_time_ns: int,
        coro: Coroutine,
        *,
        group_id: str | None = None,
    ) -> HandleId | asyncio.Task:
        """
        Schedule coroutine at an absolute perf_counter_ns timestamp.

        Bridges between time.perf_counter_ns() (monotonic nanoseconds) and
        loop.time() (event loop's monotonic seconds). Useful for replaying
        traces or scheduling at precise absolute times.

        Args:
            perf_time_ns: Target time from time.perf_counter_ns().
                          If in the past, delegates to execute_async().
            coro: Coroutine object to execute.

        Returns:
            Handle for cancellation. Cancelled coroutines are properly closed.
            If in the past, returns the task that was created by execute_async().

        Precision: Input is nanoseconds, but uvloop timer resolution is ~1ms.
        """
        # Always sample loop.time() FIRST to avoid early firing bias.
        cur_loop_time, cur_perf_ns = self._loop.time(), time.perf_counter_ns()
        offset_sec = (perf_time_ns - cur_perf_ns) / NANOS_PER_SECOND

        if offset_sec <= 0:
            return self.execute_async(coro, group_id=group_id)
        return self.schedule_at(cur_loop_time + offset_sec, coro, group_id=group_id)

    def cancel_handle_id(self, handle_id: HandleId) -> bool:
        """Cancel a scheduled coroutine by its handle ID.

        Args:
            handle_id: The ID of the handle to cancel. This is the ID returned by the schedule_* methods.

        Returns:
            True if the coroutine was cancelled, False if it was not found.
        """
        handle_data = self._handles.get(handle_id)
        if handle_data is None:
            return False
        self._untrack_handle(handle_id)
        handle, coro = handle_data
        handle.cancel()
        coro.close()
        return True

    def cancel_pending_coroutines(self, coroutines: set[Coroutine]) -> None:
        """Cancel timers by coroutine identity, even after their handles move."""
        for handle_id, (_, coro) in list(self._handles.items()):
            if coro in coroutines:
                self.cancel_handle_id(handle_id)

    def cancel_all_pending(self, *, keep: set[Coroutine] | None = None) -> None:
        """Cancel pending timers and close their coroutines, except those kept."""
        if keep:
            for handle_id, (_, coro) in list(self._handles.items()):
                if coro not in keep:
                    self.cancel_handle_id(handle_id)
            return

        items = list(self._handles.values())
        self._handles.clear()
        self._handle_groups.clear()
        self._group_handles.clear()

        # Cancel handles first, then close coroutines
        for handle, coro in items:
            handle.cancel()
            coro.close()

    def cancel_all_running(self) -> list[asyncio.Task]:
        """
        Cancel all running tasks.

        Returns cancelled tasks so caller can await cleanup::

            tasks = scheduler.cancel_all_running()
            await asyncio.gather(*tasks, return_exceptions=True)
        """
        tasks = list(self._tasks)
        self._tasks.clear()
        self._task_groups.clear()
        for task in tasks:
            task.cancel()
        return tasks

    def cancel_all(self) -> list[asyncio.Task]:
        """Cancel all pending timers and running tasks. Returns cancelled tasks."""
        self.cancel_all_pending()
        return self.cancel_all_running()

    def cap_pending_delay(self, max_delay_sec: float) -> float:
        """Shift every pending timer uniformly when the next is too far away.

        Running tasks are unaffected. Applying the same shift to every pending
        timer preserves their ordering and relative spacing.

        Args:
            max_delay_sec: Maximum delay from now to the earliest pending timer.

        Returns:
            Seconds removed from the pending schedule, or zero when no shift
            was needed.
        """
        if max_delay_sec < 0:
            raise ValueError("max_delay_sec must be non-negative")
        if not self._handles:
            return 0.0

        now = self._loop.time()
        # ``cap_pending_delay(0)`` deliberately moves due work into the
        # event loop's ready queue with ``call_soon``.  A second cap may run
        # before that callback gets a turn.  Such an asyncio.Handle has no
        # ``when()`` and already represents the minimum possible delay, so
        # it is excluded from the shift computation rather than aborting
        # the whole batch -- the other pending timers still need capping.
        # Use the timer protocol rather than ``isinstance(TimerHandle)``:
        # uvloop supplies its own compatible timer-handle implementation.
        timed = [
            (handle_id, handle, coro)
            for handle_id, (handle, coro) in self._handles.items()
            if callable(getattr(handle, "when", None))
        ]
        if not timed:
            return 0.0
        earliest = min(handle.when() for _, handle, _ in timed)
        shift_sec = earliest - now - max_delay_sec
        if shift_sec <= 0:
            return 0.0

        items = [
            (handle, coro, self._handle_groups.get(handle_id))
            for handle_id, handle, coro in timed
        ]
        for handle_id, _, _ in timed:
            self._untrack_handle(handle_id)
        for handle, coro, group_id in items:
            target = max(now, handle.when() - shift_sec)
            handle.cancel()
            handle_container = [None]
            if target <= now:
                # A timer advanced exactly to ``loop.time()`` can be stranded
                # in some event-loop implementations until another timed wake
                # occurs. Queue it as ready work explicitly; this also states
                # the max_delay_sec=0 contract directly.
                replacement = self._loop.call_soon(
                    self._safe_callback, handle_container, coro
                )
            else:
                replacement = self._loop.call_at(
                    target, self._safe_callback, handle_container, coro
                )
            handle_container[0] = replacement
            self._track_handle_and_return_id(replacement, coro, group_id=group_id)
        return shift_sec

    def pending_count_for_group(self, group_id: str) -> int:
        """Count ``group_id`` timers still waiting to fire.

        An entry is dropped when its timer fires or is cancelled, so a timer
        whose coroutine is already running is not counted.
        """
        return len(self._group_handles.get(group_id, ()))

    def running_count_for_group(self, group_id: str) -> int:
        """Count ``group_id`` coroutines that have started and not finished.

        The counterpart of ``pending_count_for_group``: a grouped timer moves
        from that count to this one when it fires. A task is removed in the
        scheduler's first done callback, so by the time a group task observer
        runs for it, the finished task is no longer counted.
        """
        return sum(1 for group in self._task_groups.values() if group == group_id)

    def cap_pending_delay_for_group(self, group_id: str, max_delay_sec: float) -> float:
        """Uniformly advance one logical group's pending replay timers.

        Other groups are untouched. Relative ordering and spacing among the
        selected group's timers are preserved exactly.
        """
        if max_delay_sec < 0:
            raise ValueError("max_delay_sec must be non-negative")
        selected = [
            (handle_id, *self._handles[handle_id])
            for handle_id in self._group_handles.get(group_id, ())
        ]
        if not selected:
            return 0.0

        now = self._loop.time()
        # Exclude handles mid-transition (no ``when()``, see cap_pending_delay)
        # from the shift computation rather than aborting the whole group.
        timed = [
            (handle_id, handle, coro)
            for handle_id, handle, coro in selected
            if callable(getattr(handle, "when", None))
        ]
        if not timed:
            return 0.0
        earliest = min(handle.when() for _, handle, _ in timed)
        shift_sec = earliest - now - max_delay_sec
        if shift_sec <= 0:
            return 0.0

        for handle_id, handle, coro in timed:
            self._untrack_handle(handle_id)
            target = max(now, handle.when() - shift_sec)
            handle.cancel()
            handle_container = [None]
            if target <= now:
                replacement = self._loop.call_soon(
                    self._safe_callback, handle_container, coro
                )
            else:
                replacement = self._loop.call_at(
                    target, self._safe_callback, handle_container, coro
                )
            handle_container[0] = replacement
            self._track_handle_and_return_id(replacement, coro, group_id=group_id)
        return shift_sec

    @property
    def pending_count(self) -> int:
        """Scheduled timers not yet fired."""
        return len(self._handles)

    @property
    def running_count(self) -> int:
        """Tasks currently executing (timer fired, not yet complete)."""
        return len(self._tasks)

    def is_idle(self) -> bool:
        """True if no pending timers and no running tasks."""
        return not self._handles and not self._tasks

    def __repr__(self) -> str:
        return (
            f"LoopScheduler(pending={self.pending_count}, running={self.running_count})"
        )
