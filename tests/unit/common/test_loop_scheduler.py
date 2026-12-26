# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for LoopScheduler.

LoopScheduler manages coroutine scheduling with:
- Automatic cleanup of pending/running coroutines
- Time domain bridging (perf_counter_ns → loop.time())
- Exception handling for failed tasks

Uses time_traveler_no_patch_sleep fixture which:
- Mocks time.perf_counter_ns() for LoopScheduler's time domain bridging
- Lets looptime handle asyncio.sleep() for virtual time advancement
"""

import asyncio
import gc
import time
import weakref
from collections.abc import Callable, Coroutine
from typing import Any

import pytest
from pytest import param

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.loop_scheduler import HandleId, LoopScheduler
from aiperf.common.utils import yield_to_event_loop

# =============================================================================
# Helpers
# =============================================================================


async def yield_to_scheduler(n: int = 2) -> None:
    """Yield to event loop n times to let scheduled callbacks/tasks run.

    LoopScheduler uses call_soon which requires TWO yields:
    - 1st: call_soon callback fires → creates task
    - 2nd: task runs to completion (or first await)

    Use n=3 for tasks that fail (extra yield for done_callback).
    Use n=4 for nested scheduling (outer schedules inner).
    """
    for _ in range(n):
        await yield_to_event_loop()


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
async def scheduler(time_traveler_no_patch_sleep):
    """Create a fresh LoopScheduler for each test.

    Depends on time_traveler_no_patch_sleep to:
    - Mock time.perf_counter_ns() for time domain bridging
    - Enable looptime for virtual time advancement via asyncio.sleep()
    """
    return LoopScheduler()


# =============================================================================
# Basic Scheduling Tests
# =============================================================================


class TestScheduleLater:
    """Tests for schedule_later (relative delay scheduling)."""

    async def test_executes_after_delay(self, scheduler: LoopScheduler):
        """Coroutine executes after specified delay."""
        loop = asyncio.get_running_loop()
        executed = []

        async def task():
            executed.append(loop.time())

        start = loop.time()
        scheduler.schedule_later(1.0, task())

        assert executed == []
        assert scheduler.pending_count == 1

        await asyncio.sleep(1.5)

        assert len(executed) == 1
        assert executed[0] - start >= 1.0

    @pytest.mark.parametrize(
        "delays",
        [
            pytest.param([0], id="zero"),
            pytest.param([-1.0], id="negative"),
            pytest.param([0, -1.0, -100], id="multiple"),
        ],
    )
    async def test_zero_or_negative_delay_uses_execute_async(
        self, scheduler: LoopScheduler, delays: list[float]
    ):
        """Zero or negative delay delegates to execute_async."""
        executed = []

        async def task():
            executed.append(True)

        for delay in delays:
            scheduler.schedule_later(delay, task())

        # execute_async creates tasks immediately (no pending handles)
        assert scheduler.pending_count == 0
        assert scheduler.running_count == len(delays)

        await yield_to_scheduler()

        assert len(executed) == len(delays)
        assert scheduler.running_count == 0

    async def test_multiple_tasks_execute_in_order(self, scheduler: LoopScheduler):
        """Multiple tasks execute in delay order."""
        order = []

        async def task(name: str):
            order.append(name)

        scheduler.schedule_later(0.3, task("third"))
        scheduler.schedule_later(0.1, task("first"))
        scheduler.schedule_later(0.2, task("second"))

        assert scheduler.pending_count == 3

        await asyncio.sleep(0.5)

        assert order == ["first", "second", "third"]

    async def test_cap_pending_delay_shifts_all_timers_uniformly(
        self, scheduler: LoopScheduler
    ):
        """The earliest timer is capped without changing relative spacing."""

        async def noop():
            pass

        loop = asyncio.get_running_loop()
        scheduler.schedule_later(5.0, noop())
        scheduler.schedule_later(8.0, noop())
        before = sorted(handle.when() for handle, _ in scheduler._handles.values())

        shifted = scheduler.cap_pending_delay(1.0)

        after = sorted(handle.when() for handle, _ in scheduler._handles.values())
        assert shifted == pytest.approx(4.0)
        assert after[0] - loop.time() == pytest.approx(1.0)
        assert after[1] - after[0] == pytest.approx(before[1] - before[0])
        scheduler.cancel_all_pending()

    async def test_cap_pending_delay_noops_when_next_timer_within_cap(
        self, scheduler: LoopScheduler
    ):
        async def noop():
            pass

        scheduler.schedule_later(1.0, noop())
        assert scheduler.cap_pending_delay(2.0) == 0.0
        scheduler.cancel_all_pending()

    async def test_cap_pending_delay_for_group_isolated_and_uniform(
        self, scheduler: LoopScheduler
    ):
        """A trace-local cap cannot move another trace's replay schedule."""

        async def noop():
            pass

        scheduler.schedule_later(5.0, noop(), group_id="root-a")
        scheduler.schedule_later(8.0, noop(), group_id="root-a")
        scheduler.schedule_later(6.0, noop(), group_id="root-b")
        before_a = sorted(
            handle.when()
            for handle_id, (handle, _) in scheduler._handles.items()
            if scheduler._handle_groups.get(handle_id) == "root-a"
        )
        before_b = [
            handle.when()
            for handle_id, (handle, _) in scheduler._handles.items()
            if scheduler._handle_groups.get(handle_id) == "root-b"
        ]

        shifted = scheduler.cap_pending_delay_for_group("root-a", 1.0)

        after_a = sorted(
            handle.when()
            for handle_id, (handle, _) in scheduler._handles.items()
            if scheduler._handle_groups.get(handle_id) == "root-a"
        )
        after_b = [
            handle.when()
            for handle_id, (handle, _) in scheduler._handles.items()
            if scheduler._handle_groups.get(handle_id) == "root-b"
        ]
        assert shifted == pytest.approx(4.0, abs=0.02)
        assert after_a[1] - after_a[0] == pytest.approx(before_a[1] - before_a[0])
        assert after_b == before_b
        scheduler.cancel_all_pending()

    async def test_pending_count_for_group_counts_only_unfired_group_timers(
        self, scheduler: LoopScheduler
    ):
        """The idle-cap diagnostics report only timers still waiting to fire."""
        fired = asyncio.Event()

        async def mark_fired():
            fired.set()

        async def noop():
            pass

        scheduler.schedule_later(0.01, mark_fired(), group_id="root-a")
        scheduler.schedule_later(5.0, noop(), group_id="root-a")
        scheduler.schedule_later(5.0, noop(), group_id="root-b")
        assert scheduler.pending_count_for_group("root-a") == 2

        await asyncio.wait_for(fired.wait(), timeout=1.0)

        assert scheduler.pending_count_for_group("root-a") == 1
        assert scheduler.pending_count_for_group("root-b") == 1
        assert scheduler.pending_count_for_group("missing") == 0
        scheduler.cancel_all_pending()
        assert scheduler.pending_count_for_group("root-a") == 0

    async def test_running_count_for_group_counts_started_unfinished_tasks(
        self, scheduler: LoopScheduler
    ):
        """A fired grouped timer still counts for its group until it returns.

        Firing moves a timer out of ``pending_count_for_group``, but its
        coroutine may still be waiting on a prefill slot or the credit send.
        The idle cap reads this count to tell that window apart from a truly
        idle tree, so it must cover the gap without counting ungrouped work or
        other groups.
        """
        started = asyncio.Event()
        release = asyncio.Event()

        async def hold():
            started.set()
            await release.wait()

        async def noop():
            pass

        scheduler.schedule_later(0.01, hold(), group_id="root-a")
        scheduler.schedule_later(5.0, noop(), group_id="root-a")
        scheduler.execute_async(noop())
        assert scheduler.running_count_for_group("root-a") == 0

        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert scheduler.running_count_for_group("root-a") == 1
        assert scheduler.pending_count_for_group("root-a") == 1
        assert scheduler.running_count_for_group("root-b") == 0

        release.set()
        await yield_to_scheduler(n=3)
        assert scheduler.running_count_for_group("root-a") == 0
        scheduler.cancel_all_pending()

    async def test_running_count_for_group_excludes_task_in_group_observer(
        self, scheduler: LoopScheduler
    ):
        """The finished task is no longer counted when the group observer runs.

        ``ReplayBarrierCoordinator._on_root_timer_done`` re-enforces the idle
        cap from this observer and defers while the root has running tasks.
        If the task that just returned still counted itself, the cap would
        always defer and never resume after a timer that issued nothing.
        """
        seen: list[int] = []
        scheduler.set_group_task_observer(
            lambda group: seen.append(scheduler.running_count_for_group(group))
        )

        async def noop():
            pass

        scheduler.schedule_later(0, noop(), group_id="root-a")
        await yield_to_scheduler(n=3)
        assert seen == [0]

    async def test_cancel_all_running_clears_group_running_counts(
        self, scheduler: LoopScheduler
    ):
        """Cancelling running tasks stops counting them right away.

        The count drops before the cancelled tasks finish unwinding, not only
        once their done callbacks run. A stale count would make the idle cap
        treat the root as busy and defer indefinitely.
        """

        async def hold():
            await asyncio.Event().wait()

        scheduler.schedule_later(0, hold(), group_id="root-a")
        await yield_to_scheduler(n=1)
        assert scheduler.running_count_for_group("root-a") == 1
        tasks = scheduler.cancel_all_running()
        assert scheduler.running_count_for_group("root-a") == 0
        await asyncio.gather(*tasks, return_exceptions=True)
        assert scheduler.running_count_for_group("root-a") == 0

    async def test_group_task_observer_reports_completed_grouped_timers_only(
        self, scheduler: LoopScheduler
    ):
        """The idle cap re-checks a tree only after its grouped timer returns."""
        seen: list[str] = []
        scheduler.set_group_task_observer(seen.append)
        done = asyncio.Event()
        started = asyncio.Event()

        async def noop():
            pass

        async def blocked():
            started.set()
            await asyncio.Event().wait()

        async def last():
            done.set()

        scheduler.schedule_later(0.01, blocked(), group_id="root-c")
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await asyncio.gather(*scheduler.cancel_all_running(), return_exceptions=True)

        scheduler.schedule_later(0.01, noop(), group_id="root-a")
        scheduler.schedule_later(0.01, noop())
        cancelled = scheduler.schedule_later(0.01, noop(), group_id="root-b")
        scheduler.cancel_handle_id(cancelled)
        scheduler.schedule_later(0.02, last())

        await asyncio.wait_for(done.wait(), timeout=1.0)
        await asyncio.sleep(0)

        assert seen == ["root-a"]

    @pytest.mark.parametrize(
        "schedule",
        [
            param(lambda s, c: s.schedule_later(0.0, c, group_id="root-a"), id="schedule_later"),
            param(lambda s, c: s.schedule_at_perf_sec(time.perf_counter() - 1.0, c, group_id="root-a"), id="schedule_at_perf_sec"),
            param(lambda s, c: s.schedule_at_perf_ns(time.perf_counter_ns() - NANOS_PER_SECOND, c, group_id="root-a"), id="schedule_at_perf_ns"),
            param(lambda s, c: s.execute_async(c, group_id="root-a"), id="execute_async"),
        ],
    )  # fmt: skip
    async def test_group_task_observer_reports_immediate_grouped_tasks(
        self,
        scheduler: LoopScheduler,
        schedule: Callable[[LoopScheduler, Coroutine], HandleId | asyncio.Task],
    ):
        seen: list[str] = []
        scheduler.set_group_task_observer(seen.append)

        async def noop():
            pass

        task = schedule(scheduler, noop())
        assert isinstance(task, asyncio.Task)
        await task
        await asyncio.sleep(0)

        assert seen == ["root-a"]

    async def test_global_cap_preserves_group_ownership(self, scheduler: LoopScheduler):
        """A global idle jump cannot erase later per-trace cap ownership."""

        async def noop():
            pass

        scheduler.schedule_later(5.0, noop(), group_id="root-a")
        scheduler.schedule_later(8.0, noop(), group_id="root-b")
        assert scheduler.cap_pending_delay(1.0) == pytest.approx(4.0, abs=0.02)

        groups = set(scheduler._handle_groups.values())
        assert groups == {"root-a", "root-b"}
        root_a_before = next(
            handle.when()
            for handle_id, (handle, _) in scheduler._handles.items()
            if scheduler._handle_groups.get(handle_id) == "root-a"
        )

        assert scheduler.cap_pending_delay_for_group("root-b", 0.0) == pytest.approx(
            4.0, abs=0.02
        )
        root_a_after = next(
            handle.when()
            for handle_id, (handle, _) in scheduler._handles.items()
            if scheduler._handle_groups.get(handle_id) == "root-a"
        )
        assert root_a_after == root_a_before
        scheduler.cancel_all_pending()

    async def test_cap_pending_delay_zero_queues_timer_as_ready_work(
        self, scheduler: LoopScheduler
    ):
        """A zero idle budget fires instead of stranding a timer at loop.time()."""
        fired = asyncio.Event()

        async def mark_fired():
            fired.set()

        scheduler.schedule_later(60.0, mark_fired())
        assert scheduler.cap_pending_delay(0.0) == pytest.approx(60.0, abs=0.02)
        # Re-entrant idle observations before the ready callback runs are a
        # no-op, not an AttributeError from treating Handle as TimerHandle.
        assert scheduler.cap_pending_delay(0.0) == 0.0

        await asyncio.wait_for(fired.wait(), timeout=0.1)
        await yield_to_scheduler()

        assert scheduler.pending_count == 0
        assert scheduler.running_count == 0

    async def test_cap_pending_delay_rejects_negative_cap(
        self, scheduler: LoopScheduler
    ):
        with pytest.raises(ValueError, match="non-negative"):
            scheduler.cap_pending_delay(-1.0)

    async def test_drain_observer_fires_after_last_running_task(
        self, scheduler: LoopScheduler
    ):
        observed: list[tuple[int, int]] = []
        scheduler.set_drain_observer(
            lambda: observed.append((scheduler.pending_count, scheduler.running_count))
        )

        async def noop():
            pass

        scheduler.schedule_later(0.01, noop())
        await asyncio.sleep(0.02)

        assert observed == [(0, 0)]

    async def test_drain_observer_does_not_fire_for_bulk_cancelled_tasks(
        self, scheduler: LoopScheduler
    ):
        observed: list[tuple[int, int]] = []
        started = asyncio.Event()
        started_count = 0
        scheduler.set_drain_observer(
            lambda: observed.append((scheduler.pending_count, scheduler.running_count))
        )

        async def wait_forever():
            nonlocal started_count
            started_count += 1
            if started_count == 2:
                started.set()
            await asyncio.Event().wait()

        scheduler.execute_async(wait_forever())
        scheduler.execute_async(wait_forever())
        await started.wait()

        tasks = scheduler.cancel_all_running()
        await asyncio.gather(*tasks, return_exceptions=True)

        assert observed == []


def assert_group_index_mirrors_handles(scheduler: LoopScheduler) -> None:
    """The per-group index lists each group's pending timers in registration order."""
    expected: dict[str, list[HandleId]] = {}
    for handle_id in scheduler._handles:
        group_id = scheduler._handle_groups.get(handle_id)
        if group_id is not None:
            expected.setdefault(group_id, []).append(handle_id)
    actual = {group: list(ids) for group, ids in scheduler._group_handles.items()}
    # Exact equality: no stale ids, no empty groups, registration order kept.
    assert actual == expected


class TestGroupTimerIndex:
    """The per-group pending-timer index stays in step with the handle maps."""

    async def test_index_follows_schedule_cancel_reschedule_and_fire(
        self, scheduler: LoopScheduler
    ):
        async def noop():
            pass

        a1 = scheduler.schedule_later(5.0, noop(), group_id="root-a")
        scheduler.schedule_later(6.0, noop(), group_id="root-b")
        a2 = scheduler.schedule_later(7.0, noop(), group_id="root-a")
        scheduler.schedule_later(8.0, noop())
        a3 = scheduler.schedule_later(9.0, noop(), group_id="root-a")
        assert list(scheduler._group_handles["root-a"]) == [a1, a2, a3]
        assert_group_index_mirrors_handles(scheduler)

        assert scheduler.cancel_handle_id(a2) is True
        assert list(scheduler._group_handles["root-a"]) == [a1, a3]
        assert_group_index_mirrors_handles(scheduler)

        # A cap re-registers the group's timers; a later cap must find them.
        assert scheduler.cap_pending_delay_for_group("root-a", 1.0) == pytest.approx(
            4.0, abs=0.02
        )
        assert scheduler.pending_count_for_group("root-a") == 2
        assert_group_index_mirrors_handles(scheduler)
        assert scheduler.cap_pending_delay(0.5) == pytest.approx(0.5, abs=0.02)
        assert_group_index_mirrors_handles(scheduler)

        # Firing the last timer of a group prunes the group.
        scheduler.cap_pending_delay_for_group("root-b", 0.0)
        await yield_to_scheduler()
        assert "root-b" not in scheduler._group_handles
        assert_group_index_mirrors_handles(scheduler)

        scheduler.cancel_all_pending()
        assert scheduler._group_handles == {}

    async def test_cancelled_group_timer_is_not_seen_by_a_later_cap(
        self, scheduler: LoopScheduler
    ):
        async def noop():
            pass

        first = scheduler.schedule_later(5.0, noop(), group_id="root-a")
        scheduler.schedule_later(8.0, noop(), group_id="root-a")
        only = scheduler.schedule_later(5.0, noop(), group_id="root-b")

        scheduler.cancel_handle_id(first)
        scheduler.cancel_handle_id(only)

        assert scheduler.cap_pending_delay_for_group("root-a", 1.0) == pytest.approx(
            7.0, abs=0.02
        )
        assert scheduler.cap_pending_delay_for_group("root-b", 1.0) == 0.0
        assert "root-b" not in scheduler._group_handles
        assert_group_index_mirrors_handles(scheduler)
        scheduler.cancel_all_pending()

    async def test_group_cap_fires_due_timers_in_registration_order(
        self, scheduler: LoopScheduler
    ):
        fired: list[int] = []

        async def record(index: int):
            fired.append(index)

        due = asyncio.get_running_loop().time() + 5.0
        for index in range(4):
            scheduler.schedule_at(due, record(index), group_id="root-a")

        assert scheduler.cap_pending_delay_for_group("root-a", 0.0) == pytest.approx(
            5.0, abs=0.02
        )
        await yield_to_scheduler()

        assert fired == [0, 1, 2, 3]

    async def test_second_group_cap_before_ready_callbacks_run(
        self, scheduler: LoopScheduler
    ):
        fired: list[str] = []

        async def record(name: str):
            fired.append(name)

        scheduler.schedule_later(5.0, record("first"), group_id="root-a")
        scheduler.schedule_later(8.0, record("second"), group_id="root-a")

        assert scheduler.cap_pending_delay_for_group("root-a", 0.0) == pytest.approx(
            5.0, abs=0.02
        )
        # "first" is now ready work with no when(); the second cap skips it
        # and advances only "second".
        assert scheduler.cap_pending_delay_for_group("root-a", 0.0) == pytest.approx(
            3.0, abs=0.02
        )
        assert scheduler.cap_pending_delay_for_group("root-a", 0.0) == 0.0
        assert scheduler.pending_count_for_group("root-a") == 2
        assert_group_index_mirrors_handles(scheduler)

        await yield_to_scheduler()

        assert fired == ["first", "second"]
        assert scheduler._group_handles == {}

    @pytest.mark.parametrize("finish", ["complete", "cancel"])
    async def test_group_timer_moves_from_pending_to_running_to_done(
        self, scheduler: LoopScheduler, finish: str
    ):
        started = asyncio.Event()
        release = asyncio.Event()

        async def hold():
            started.set()
            await release.wait()

        scheduler.schedule_later(5.0, hold(), group_id="root-a")
        assert scheduler.pending_count_for_group("root-a") == 1
        assert scheduler.running_count_for_group("root-a") == 0

        scheduler.cap_pending_delay_for_group("root-a", 0.0)
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert scheduler.pending_count_for_group("root-a") == 0
        assert scheduler.running_count_for_group("root-a") == 1
        assert scheduler._group_handles == {}

        if finish == "complete":
            release.set()
            await yield_to_scheduler(n=3)
        else:
            tasks = scheduler.cancel_all_running()
            await asyncio.gather(*tasks, return_exceptions=True)
        assert scheduler.running_count_for_group("root-a") == 0
        assert scheduler.pending_count_for_group("root-a") == 0


class TestExecuteAsync:
    """Tests for execute_async (immediate task execution)."""

    async def test_executes_on_next_iteration(self, scheduler: LoopScheduler):
        """Coroutine executes on next event loop iteration."""
        executed = []

        async def task():
            executed.append(True)

        scheduler.execute_async(task())
        assert executed == []

        await yield_to_scheduler()

        assert executed == [True]

    async def test_tracked_in_pending(self, scheduler: LoopScheduler):
        """execute_async tasks are tracked in running_count (no pending handle)."""

        async def noop():
            pass

        scheduler.execute_async(noop())
        assert scheduler.pending_count == 0
        assert scheduler.running_count == 1
        await yield_to_scheduler()
        assert scheduler.running_count == 0


class TestScheduleAtPerfNs:
    """Tests for schedule_at_perf_ns (absolute time scheduling)."""

    async def test_executes_at_target_time(self, scheduler: LoopScheduler):
        """Coroutine scheduled at future perf_counter_ns timestamp executes."""
        executed = []

        async def task():
            executed.append(True)

        target_ns = time.perf_counter_ns() + int(1.0 * NANOS_PER_SECOND)
        scheduler.schedule_at_perf_ns(target_ns, task())

        assert scheduler.pending_count == 1
        assert executed == []

        await asyncio.sleep(1.5)

        assert len(executed) == 1

    async def test_past_time_uses_execute_async(self, scheduler: LoopScheduler):
        """Past timestamps delegate to execute_async."""
        executed = []

        async def task():
            executed.append(True)

        past_ns = time.perf_counter_ns() - int(1.0 * NANOS_PER_SECOND)
        scheduler.schedule_at_perf_ns(past_ns, task())

        # Past time → execute_async → no pending handle, task is running
        assert scheduler.pending_count == 0
        assert scheduler.running_count == 1

        await yield_to_scheduler()

        assert executed == [True]
        assert scheduler.running_count == 0

    async def test_multiple_execute_in_order(self, scheduler: LoopScheduler):
        """Multiple tasks scheduled at different perf_ns times execute in order."""
        order = []

        async def task(name: str):
            order.append(name)

        base = time.perf_counter_ns()
        scheduler.schedule_at_perf_ns(base + int(0.3 * NANOS_PER_SECOND), task("third"))
        scheduler.schedule_at_perf_ns(base + int(0.1 * NANOS_PER_SECOND), task("first"))
        scheduler.schedule_at_perf_ns(
            base + int(0.2 * NANOS_PER_SECOND), task("second")
        )

        await asyncio.sleep(0.5)

        assert order == ["first", "second", "third"]


# =============================================================================
# Cancellation Tests
# =============================================================================


class TestCancelAllPending:
    """Tests for cancel_all_pending."""

    async def test_cancels_timers(self, scheduler: LoopScheduler):
        """Pending timers are cancelled and coroutines closed."""
        executed = []

        async def task(name: str):
            executed.append(name)

        scheduler.schedule_later(1.0, task("one"))
        scheduler.schedule_later(2.0, task("two"))

        assert scheduler.pending_count == 2

        scheduler.cancel_all_pending()

        assert scheduler.pending_count == 0

        # Advance time past when they would have fired
        await asyncio.sleep(3.0)

        assert executed == []

    async def test_closes_coroutines(self, scheduler: LoopScheduler):
        """Cancelled coroutines have their cleanup handled."""
        finally_ran = []

        async def task_with_finally():
            try:
                await asyncio.sleep(10)
            finally:
                finally_ran.append(True)

        scheduler.schedule_later(1.0, task_with_finally())

        # Cancel before timer fires - coroutine is closed, not awaited
        # Note: close() runs finally blocks for generators but not coroutines
        # that haven't started. This is Python's coroutine semantics.
        scheduler.cancel_all_pending()

        assert scheduler.pending_count == 0


class TestCancelAllRunning:
    """Tests for cancel_all_running."""

    async def test_cancels_tasks(self, scheduler: LoopScheduler):
        """Running tasks are cancelled."""
        started = asyncio.Event()
        completed = []

        async def long_task():
            started.set()
            try:
                await asyncio.sleep(100)
                completed.append("done")
            except asyncio.CancelledError:
                completed.append("cancelled")
                raise

        scheduler.execute_async(long_task())
        await yield_to_scheduler()
        await started.wait()

        assert scheduler.running_count == 1

        tasks = scheduler.cancel_all_running()

        assert len(tasks) == 1
        assert scheduler.running_count == 0

        await asyncio.gather(*tasks, return_exceptions=True)

        assert completed == ["cancelled"]

    async def test_returns_tasks_for_cleanup(self, scheduler: LoopScheduler):
        """Returned tasks can be awaited for cleanup."""
        cleanup_done = []

        async def task_with_cleanup():
            try:
                await asyncio.sleep(100)
            except asyncio.CancelledError:
                cleanup_done.append(True)
                raise

        scheduler.execute_async(task_with_cleanup())
        await yield_to_scheduler()

        tasks = scheduler.cancel_all_running()
        await asyncio.gather(*tasks, return_exceptions=True)

        assert cleanup_done == [True]


class TestCancelAll:
    """Tests for cancel_all (both pending and running)."""

    async def test_cancels_everything(self, scheduler: LoopScheduler):
        """Both pending timers and running tasks are cancelled."""
        results = []

        async def quick_task():
            results.append("quick")

        async def slow_task():
            await asyncio.sleep(100)
            results.append("slow")

        scheduler.execute_async(quick_task())
        scheduler.schedule_later(1.0, slow_task())
        scheduler.schedule_later(2.0, slow_task())

        await yield_to_scheduler()

        assert scheduler.pending_count == 2

        tasks = scheduler.cancel_all()

        assert scheduler.pending_count == 0
        assert scheduler.running_count == 0

        await asyncio.gather(*tasks, return_exceptions=True)

        assert results == ["quick"]


# =============================================================================
# State Property Tests
# =============================================================================


class TestStateProperties:
    """Tests for pending_count, running_count, is_idle."""

    async def test_pending_count_tracks_scheduled_timers(
        self, scheduler: LoopScheduler
    ):
        """pending_count reflects scheduled but not-yet-fired timers."""

        async def noop():
            pass

        assert scheduler.pending_count == 0

        scheduler.schedule_later(1.0, noop())
        assert scheduler.pending_count == 1

        scheduler.schedule_later(2.0, noop())
        assert scheduler.pending_count == 2

        await asyncio.sleep(2.5)

        assert scheduler.pending_count == 0

    async def test_running_count_tracks_executing_tasks(self, scheduler: LoopScheduler):
        """running_count reflects currently executing tasks."""
        started = asyncio.Event()
        release = asyncio.Event()

        async def blocking_task():
            started.set()
            await release.wait()

        assert scheduler.running_count == 0

        scheduler.execute_async(blocking_task())
        await yield_to_scheduler()
        await started.wait()

        assert scheduler.running_count == 1

        release.set()
        await yield_to_scheduler()

        assert scheduler.running_count == 0

    async def test_is_idle_when_nothing_pending_or_running(
        self, scheduler: LoopScheduler
    ):
        """is_idle() returns True only when completely empty."""

        async def noop():
            pass

        assert scheduler.is_idle() is True

        scheduler.schedule_later(1.0, noop())
        assert scheduler.is_idle() is False

        scheduler.cancel_all_pending()
        assert scheduler.is_idle() is True


# =============================================================================
# Exception Handling Tests
# =============================================================================


class TestExceptionHandling:
    """Tests for task exception handling."""

    async def test_exception_handler_called_on_task_failure(
        self, scheduler: LoopScheduler
    ):
        """Exception handler is invoked when a task raises."""
        exceptions = []

        def handler(task: asyncio.Task):
            exceptions.append(task.exception())

        scheduler.set_exception_handler(handler)

        async def failing_task():
            raise ValueError("test error")

        scheduler.execute_async(failing_task())
        await yield_to_scheduler(n=3)  # Extra yield for done callback

        assert len(exceptions) == 1
        assert isinstance(exceptions[0], ValueError)
        assert str(exceptions[0]) == "test error"

    async def test_no_exception_handler_is_safe(self, scheduler: LoopScheduler):
        """Tasks can fail without exception handler (no crash)."""

        async def failing_task():
            raise ValueError("test error")

        scheduler.execute_async(failing_task())
        await yield_to_scheduler()

    async def test_cancelled_tasks_dont_trigger_exception_handler(
        self, scheduler: LoopScheduler
    ):
        """CancelledError is not passed to exception handler."""
        exceptions = []

        def handler(task: asyncio.Task):
            exceptions.append(task.exception())

        scheduler.set_exception_handler(handler)

        async def slow_task():
            await asyncio.sleep(100)

        scheduler.execute_async(slow_task())
        await yield_to_scheduler()

        tasks = scheduler.cancel_all_running()
        await asyncio.gather(*tasks, return_exceptions=True)

        assert exceptions == []


# =============================================================================
# Edge Cases and Integration
# =============================================================================


class TestEdgeCases:
    """Edge cases and integration tests."""

    async def test_repr_shows_counts(self, scheduler: LoopScheduler):
        """__repr__ includes pending and running counts."""

        async def noop():
            pass

        assert "pending=0" in repr(scheduler)
        assert "running=0" in repr(scheduler)

        scheduler.schedule_later(1.0, noop())
        assert "pending=1" in repr(scheduler)

        scheduler.cancel_all_pending()

    async def test_schedule_from_within_scheduled_task(self, scheduler: LoopScheduler):
        """Tasks can schedule more tasks."""
        order = []

        async def outer():
            order.append("outer_start")
            scheduler.execute_async(inner())
            order.append("outer_end")

        async def inner():
            order.append("inner")

        scheduler.execute_async(outer())
        await yield_to_scheduler(n=3)  # Allow outer to run and inner to complete

        assert order == ["outer_start", "outer_end", "inner"]

    async def test_high_volume_scheduling(self, scheduler: LoopScheduler):
        """Handles many scheduled tasks efficiently."""
        count = [0]

        async def increment():
            count[0] += 1

        # Schedule 100 tasks at various times (start at 0.01 to avoid zero-delay execute_async path)
        for i in range(100):
            scheduler.schedule_later((i + 1) * 0.01, increment())

        assert scheduler.pending_count == 100

        await asyncio.sleep(2.0)

        assert count[0] == 100
        assert scheduler.pending_count == 0

    @pytest.mark.parametrize(
        "mode",
        [
            param("relative", id="relative"),
            param("absolute", id="absolute"),
            param("capped_immediate", id="capped-immediate"),
            param("capped_delayed", id="capped-delayed"),
            param("group_capped_immediate", id="group-capped-immediate"),
            param("group_capped_delayed", id="group-capped-delayed"),
        ],
    )  # fmt: skip
    async def test_fired_handle_released_with_gc_disabled(
        self,
        time_traveler_no_patch_sleep,
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
    ) -> None:
        """Fired handles must not stay alive in callback cycles when GC is disabled."""
        loop = asyncio.get_running_loop()
        local_scheduler = LoopScheduler(loop)
        completed = asyncio.Event()
        handles: list[weakref.ReferenceType[asyncio.Handle]] = []
        orig_call_at = loop.call_at
        orig_call_later = loop.call_later
        orig_call_soon = loop.call_soon

        def track(handle: asyncio.Handle) -> asyncio.Handle:
            handles.append(weakref.ref(handle))
            return handle

        def capture_call_at(*args: Any, **kwargs: Any) -> asyncio.TimerHandle:
            return track(orig_call_at(*args, **kwargs))  # type: ignore[return-value]

        def capture_call_later(*args: Any, **kwargs: Any) -> asyncio.TimerHandle:
            return track(orig_call_later(*args, **kwargs))  # type: ignore[return-value]

        def capture_call_soon(*args: Any, **kwargs: Any) -> asyncio.Handle:
            return track(orig_call_soon(*args, **kwargs))

        async def work() -> None:
            completed.set()

        gc_was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            with monkeypatch.context() as patch:
                patch.setattr(loop, "call_at", capture_call_at)
                patch.setattr(loop, "call_later", capture_call_later)
                patch.setattr(loop, "call_soon", capture_call_soon)
                if mode == "relative":
                    local_scheduler.schedule_later(0.01, work(), group_id="g1")
                elif mode == "absolute":
                    local_scheduler.schedule_at_perf_sec(
                        time.perf_counter() + 0.05, work(), group_id="g1"
                    )
                elif mode == "capped_immediate":
                    local_scheduler.schedule_later(10.0, work(), group_id="g1")
                    local_scheduler.cap_pending_delay(0.0)
                elif mode == "capped_delayed":
                    local_scheduler.schedule_later(10.0, work(), group_id="g1")
                    local_scheduler.cap_pending_delay(0.01)
                elif mode == "group_capped_immediate":
                    local_scheduler.schedule_later(10.0, work(), group_id="g1")
                    local_scheduler.cap_pending_delay_for_group("g1", 0.0)
                else:
                    local_scheduler.schedule_later(10.0, work(), group_id="g1")
                    local_scheduler.cap_pending_delay_for_group("g1", 0.01)

            assert local_scheduler.pending_count == 1
            await completed.wait()
            await yield_to_scheduler()

            assert local_scheduler.is_idle()
            assert handles
            assert handles[-1]() is None
        finally:
            if gc_was_enabled:
                gc.enable()
            gc.collect()
