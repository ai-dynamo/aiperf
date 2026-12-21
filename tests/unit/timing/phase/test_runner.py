# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pytest import param

from aiperf.common.enums import BaselineKind, ConversationBranchMode, CreditPhase
from aiperf.common.environment import Environment
from aiperf.common.models import (
    ConversationMetadata,
    CreditPhaseStats,
    DatasetMetadata,
    TurnMetadata,
)
from aiperf.common.models.branch import ConversationBranchInfo
from aiperf.common.monotonic_clock import MonotonicClock
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.rate_series import RateSeriesConfig
from aiperf.credit.sticky_router import StickyCreditRouter
from aiperf.credit.structs import Credit, TurnToSend
from aiperf.plugin.enums import (
    ArrivalPattern,
    DatasetSamplingStrategy,
    EndpointType,
    TimingMode,
)
from aiperf.timing.config import CreditPhaseConfig
from aiperf.timing.phase.runner import PhaseRunner
from tests.unit.conftest import make_run_from_cli

pytestmark = pytest.mark.looptime


def make_dataset_metadata(conversations: list[tuple[str, int]]) -> DatasetMetadata:
    """Create dataset metadata with specified conversations.

    Args:
        conversations: List of (conversation_id, num_turns) tuples.
    """
    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id=conv_id,
                turns=[TurnMetadata() for _ in range(num_turns)],
            )
            for conv_id, num_turns in conversations
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


@dataclass
class MockStrategy:
    setup_called: bool = False
    execute_called: bool = False
    handle_credit_return_calls: list[Credit] = field(default_factory=list)
    execute_delay: float = 0.0
    _execute_event: asyncio.Event = field(default_factory=asyncio.Event)

    async def setup_phase(self) -> None:
        self.setup_called = True

    async def execute_phase(self) -> None:
        self.execute_called = True
        if self.execute_delay > 0:
            await asyncio.sleep(self.execute_delay)
        self._execute_event.set()

    async def handle_credit_return(self, credit: Credit) -> None:
        self.handle_credit_return_calls.append(credit)


@dataclass
class MockRateSettableStrategy(MockStrategy):
    rate_updates: list[float] = field(default_factory=list)

    def set_request_rate(self, rate: float) -> None:
        self.rate_updates.append(rate)


def mock_conc_mgr() -> MagicMock:
    m = MagicMock()
    m.configure_for_phase = MagicMock()
    m.acquire_session_slot = AsyncMock(return_value=True)
    m.acquire_prefill_slot = AsyncMock(return_value=True)
    m.release_session_slot = m.release_prefill_slot = MagicMock()
    m.set_session_limit = m.set_prefill_limit = MagicMock()
    m.release_stuck_slots = MagicMock(return_value=(0, 0, 0))
    return m


def mock_cancel_policy() -> MagicMock:
    m = MagicMock()
    m.next_cancellation_delay_ns = MagicMock(return_value=None)
    return m


def mock_callback() -> MagicMock:
    m = MagicMock()
    m.register_phase = m.unregister_phase = MagicMock()
    m.on_credit_return = m.on_first_token = AsyncMock()
    return m


def cfg(
    phase: CreditPhase = CreditPhase.PROFILING,
    mode: TimingMode = TimingMode.REQUEST_RATE,
    reqs: int | None = 10,
    dur: float | None = None,
    conc: int | None = None,
    prefill_conc: int | None = None,
    rate: float | None = 10.0,
    grace: float | None = 1.0,
    seamless: bool = False,
    conc_ramp: float | None = None,
    prefill_ramp: float | None = None,
    rate_ramp: float | None = None,
    rate_series: RateSeriesConfig | None = None,
) -> CreditPhaseConfig:
    return CreditPhaseConfig(
        phase=phase,
        timing_mode=mode,
        total_expected_requests=reqs,
        expected_duration_sec=dur,
        concurrency=conc,
        prefill_concurrency=prefill_conc,
        request_rate=rate,
        arrival_pattern=ArrivalPattern.POISSON,
        grace_period_sec=grace,
        seamless=seamless,
        concurrency_ramp_duration_sec=conc_ramp,
        prefill_concurrency_ramp_duration_sec=prefill_ramp,
        request_rate_ramp_duration_sec=rate_ramp,
        request_rate_series=rate_series,
    )


def make_runner(
    config: CreditPhaseConfig,
    conv_src: MagicMock,
    pub: MagicMock,
    router: MagicMock,
    conc: MagicMock,
    cancel: MagicMock,
    cb: MagicMock,
    run=None,
) -> PhaseRunner:
    return PhaseRunner(
        config=config,
        conversation_source=conv_src,
        phase_publisher=pub,
        credit_router=router,
        concurrency_manager=conc,
        cancellation_policy=cancel,
        callback_handler=cb,
        run=run,
    )


@pytest.fixture
def conv_src() -> MagicMock:
    m = MagicMock()
    m.next = MagicMock()
    return m


@pytest.fixture
def pub() -> MagicMock:
    m = MagicMock()
    m.publish_phase_start = AsyncMock()
    m.publish_phase_baseline_request = AsyncMock()
    m.publish_phase_sending_complete = AsyncMock()
    m.publish_phase_complete = AsyncMock()
    m.publish_progress = AsyncMock()
    m.publish_credits_complete = AsyncMock()
    m.clear_warmup_boundary_ready = MagicMock()
    m.wait_for_warmup_boundary_ready = AsyncMock(return_value=True)
    # Default inactive: barrier requires a positive runtime-active signal.
    m.server_metrics_runtime_active = False
    m.server_metrics_collector_count = 0
    return m


@pytest.fixture
def router() -> MagicMock:
    m = MagicMock()
    m.clock = MonotonicClock()
    m.send_credit = m.cancel_all_credits = AsyncMock()
    m.wait_for_workers = AsyncMock()
    m.mark_credits_complete = MagicMock()
    return m


@pytest.fixture
def conc() -> MagicMock:
    return mock_conc_mgr()


@pytest.fixture
def cancel() -> MagicMock:
    return mock_cancel_policy()


@pytest.fixture
def cb() -> MagicMock:
    return mock_callback()


@pytest.fixture
async def runner(
    conv_src: MagicMock,
    pub: MagicMock,
    router: MagicMock,
    conc: MagicMock,
    cancel: MagicMock,
    cb: MagicMock,
) -> PhaseRunner:
    return make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)


class TestPhaseRunnerLifecycle:
    async def test_fatal_control_node_failure_is_reraised_not_swallowed(
        self, runner: PhaseRunner
    ) -> None:
        """A recorded request-free control-node failure must be re-raised. The
        fatal-error callback also sets all_credits_returned_event, which drives
        the wait's "all returned" early-return fast path -- so the surfacing
        check must run AFTER the wait (never bypassed by that early return)."""
        runner._raise_if_phase_failed()  # no fatal error -> no-op
        err = RuntimeError("virtual return callback blew up")
        runner._progress.record_fatal_error(err)
        with pytest.raises(RuntimeError, match="blew up"):
            runner._raise_if_phase_failed()

    async def test_seamless_return_wait_fatal_error_forwards_not_completes(
        self, runner: PhaseRunner
    ) -> None:
        """Seamless mode: ``run()`` never awaits the detached return-wait task,
        so its done-callback must FORWARD a recorded fatal phase error
        (via the error callback) instead of only logging and reporting a clean
        completion -- otherwise the run reports success on a fatal failure."""
        errors: list[BaseException] = []
        completed: list[bool] = []
        runner.set_phase_error_callback(errors.append)
        runner.set_phase_complete_callback(lambda: completed.append(True))

        err = RuntimeError("virtual return callback blew up")
        runner._progress.record_fatal_error(err)

        task = MagicMock()
        task.cancelled.return_value = False
        task.exception.return_value = None
        runner._on_return_wait_complete(task)

        assert errors == [err]  # forwarded so the orchestrator can fail the run
        assert completed == [True]  # cleanup still runs

    async def test_seamless_return_wait_task_exception_is_retrieved(
        self, runner: PhaseRunner
    ) -> None:
        """If the detached wait task itself raised (not routed through the fatal
        sink), the done-callback must retrieve ``task.exception()`` -- both so it
        is not left as an unretrieved-task-exception and so it fails the run."""
        errors: list[BaseException] = []
        runner.set_phase_error_callback(errors.append)

        boom = RuntimeError("background wait crashed")
        task = MagicMock()
        task.cancelled.return_value = False
        task.exception.return_value = boom
        runner._on_return_wait_complete(task)

        task.exception.assert_called_once()  # retrieved, not swallowed
        assert errors == [boom]

    async def test_seamless_return_wait_clean_completion_does_not_forward(
        self, runner: PhaseRunner
    ) -> None:
        """No fatal error and no task exception: the seamless done-callback must
        report a clean completion and NOT invoke the error callback."""
        errors: list[BaseException] = []
        completed: list[bool] = []
        runner.set_phase_error_callback(errors.append)
        runner.set_phase_complete_callback(lambda: completed.append(True))

        task = MagicMock()
        task.cancelled.return_value = False
        task.exception.return_value = None
        runner._on_return_wait_complete(task)

        assert errors == []
        assert completed == [True]

    async def test_baseline_boundary_capture_is_fire_and_forget(
        self, runner: PhaseRunner, pub: MagicMock
    ) -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_publish(*args, **kwargs):
            started.set()
            await release.wait()

        pub.publish_phase_baseline_request = AsyncMock(side_effect=slow_publish)

        boundary_ns = runner._capture_baseline_boundary("phase-1", BaselineKind.START)

        assert isinstance(boundary_ns, int)
        await asyncio.wait_for(started.wait(), timeout=0.1)
        pub.publish_phase_baseline_request.assert_called_once_with(
            runner._config, "phase-1", BaselineKind.START
        )
        release.set()
        await asyncio.sleep(0)

    async def test_return_complete_waits_for_end_baseline_publish_before_phase_complete(
        self, runner: PhaseRunner, pub: MagicMock
    ) -> None:
        events: list[str] = []
        release_baseline = asyncio.Event()

        async def slow_baseline_publish(*args, **kwargs):
            events.append("baseline_start")
            await release_baseline.wait()
            events.append("baseline_done")

        async def record_phase_complete(*args, **kwargs):
            events.append("phase_complete")

        pub.publish_phase_baseline_request = AsyncMock(
            side_effect=slow_baseline_publish
        )
        pub.publish_phase_complete = AsyncMock(side_effect=record_phase_complete)
        runner._baseline_start_ns = None
        runner._baseline_end_ns = None
        runner._lifecycle.start()
        runner._lifecycle.mark_sending_complete(timeout_triggered=False)
        runner._progress.all_credits_returned_event.set()

        task = asyncio.create_task(
            runner._wait_for_returning_complete(phase_id="phase-1")
        )
        await asyncio.wait_for(asyncio.sleep(0), timeout=0.1)

        assert events == ["baseline_start"]
        assert not task.done()
        pub.publish_phase_complete.assert_not_called()

        release_baseline.set()
        await asyncio.wait_for(task, timeout=0.1)

        assert events == ["baseline_start", "baseline_done", "phase_complete"]
        pub.publish_phase_baseline_request.assert_called_once_with(
            runner._config, "phase-1", BaselineKind.END
        )

    async def test_run_creates_strategy_via_factory(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        strategy = MockStrategy()
        captured_kwargs = {}

        def mock_class(**kwargs):
            captured_kwargs.update(kwargs)
            return strategy

        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=mock_class,
        ) as f:
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            await r.run(is_final_phase=True)
            f.assert_called_once()
            assert (
                "scheduler" in captured_kwargs
                and "stop_checker" in captured_kwargs
                and "credit_issuer" in captured_kwargs
                and "lifecycle" in captured_kwargs
            )

    async def test_run_registers_phase_with_callback_handler(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        strategy = MockStrategy()
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: strategy,
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            await r.run(is_final_phase=True)
            cb.register_phase.assert_called_once()
            assert cb.register_phase.call_args.kwargs["phase"] == CreditPhase.PROFILING

    async def test_run_configures_concurrency_manager(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        c = cfg(conc=10)
        r = make_runner(c, conv_src, pub, router, conc, cancel, cb)
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            await r.run(is_final_phase=True)
            conc.configure_for_phase.assert_called_once_with(
                c.phase, c.concurrency, c.prefill_concurrency, c.request_concurrency
            )

    async def test_run_publishes_start_and_complete(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            await r.run(is_final_phase=True)
            pub.publish_phase_start.assert_called_once()
            pub.publish_phase_complete.assert_called_once()

    async def test_run_returns_stats(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            result = await r.run(is_final_phase=True)
            assert (
                isinstance(result, CreditPhaseStats)
                and result.phase == CreditPhase.PROFILING
            )


class TestRamperCreation:
    async def test_no_rampers_without_ramp_duration(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(
            cfg(conc=10, rate=100.0), conv_src, pub, router, conc, cancel, cb
        )
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            await r.run(is_final_phase=True)
            assert len(r._rampers) == 0

    async def test_session_concurrency_ramper_created(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(
            cfg(conc=10, conc_ramp=5.0), conv_src, pub, router, conc, cancel, cb
        )
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            await r.run(is_final_phase=True)
            assert len(r._rampers) >= 1

    async def test_prefill_concurrency_ramper_created(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(
            cfg(prefill_conc=5, prefill_ramp=3.0),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
        )
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            await r.run(is_final_phase=True)
            assert len(r._rampers) >= 1

    async def test_rate_ramper_requires_rate_settable_strategy(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(
            cfg(rate=100.0, rate_ramp=10.0), conv_src, pub, router, conc, cancel, cb
        )
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            await r.run(is_final_phase=True)
            assert len(r._rampers) == 0

    async def test_rate_series_controller_created_for_rate_settable_strategy(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        rate_series = RateSeriesConfig(
            points=[{"time_s": 0, "qps": 5}, {"time_s": 10, "qps": 15}]
        )
        r = make_runner(
            cfg(rate=5.0, rate_series=rate_series),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
        )
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockRateSettableStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            await r.run(is_final_phase=True)
            assert len(r._rampers) == 1

    async def test_rate_series_requires_rate_settable_strategy(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        rate_series = RateSeriesConfig(
            points=[{"time_s": 0, "qps": 5}, {"time_s": 10, "qps": 15}]
        )
        r = make_runner(
            cfg(rate=5.0, rate_series=rate_series),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
        )
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            await r.run(is_final_phase=True)
            assert len(r._rampers) == 0


class TestPhaseRunnerCancellation:
    async def test_cancel_sets_flag(self, runner: PhaseRunner) -> None:
        assert runner._was_cancelled is False
        runner.cancel()
        assert runner._was_cancelled is True

    async def test_cancel_cancels_lifecycle(self, runner: PhaseRunner) -> None:
        runner.cancel()
        assert runner._lifecycle.was_cancelled is True

    async def test_cancel_stops_rampers(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(
            cfg(conc=10, conc_ramp=5.0), conv_src, pub, router, conc, cancel, cb
        )
        mock_ramper = MagicMock()
        r._rampers = [mock_ramper]
        r.cancel()
        mock_ramper.stop.assert_called_once()

    async def test_cancel_cancels_scheduler(self, runner: PhaseRunner) -> None:
        async def dummy() -> None:
            await asyncio.sleep(10)

        runner._scheduler.schedule_later(10.0, dummy())
        assert runner._scheduler.pending_count > 0
        runner.cancel()
        assert runner._scheduler.pending_count == 0

    async def test_cancelled_phase_is_not_a_grace_period_timeout(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """A cancelled phase must not be reported as a grace-period timeout.

        Regression guard: the full-port re-port inherited origin/main's
        ``grace_period_triggered=True`` on the cancellation completion path,
        which mislabelled every cancelled phase (warmup early-abort, Ctrl-C,
        ``--request-count`` cutoff) as a grace-period timeout in the console
        phase-complete line, the OTEL metric, and the aggregated
        ``ProfileResults`` flag. Cancellation is tracked via ``was_cancelled``.
        """
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._was_cancelled = True
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            result = await r.run(is_final_phase=True)

        assert r._lifecycle.grace_period_triggered is False
        assert result.grace_period_timeout_triggered is False


class TestSendingCompleteExecutionTaskFailure:
    async def test_request_count_phase_raises_instead_of_hanging(
        self, runner: PhaseRunner
    ) -> None:
        """A request-count phase has no ``expected_duration_sec``, so the
        sending-complete wait has no timeout to fall back on. If the execution
        task raises before the last credit is sent, the wait must fail fast and
        the failure must propagate out of ``_wait_for_sending_complete`` (not
        be logged and swallowed), matching ``run()``'s existing
        except -> phase-failure path (#1041)."""
        runner._lifecycle.start()
        assert runner._lifecycle.time_left_in_seconds() is None

        async def boom() -> None:
            raise RuntimeError("send_credit: no workers available for routing")

        runner._execution_task = runner.execute_async(boom())

        with pytest.raises(RuntimeError, match="no workers available"):
            await asyncio.wait_for(
                runner._wait_for_sending_complete(MockStrategy()), timeout=5.0
            )

        # The finally block still ran: sending is marked complete so the rest
        # of teardown (returning-wait, stats) does not also hang.
        assert runner._lifecycle.is_sending_complete

    async def test_duration_phase_still_times_out_normally(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
        time_traveler: MagicMock,
    ) -> None:
        """Duration-based phases keep their existing bounded-timeout behavior:
        an execution task that never finishes still surfaces as a normal
        timeout, not an exception, since #1041 only affects the timeout=None
        (request-count) branch."""
        r = make_runner(
            cfg(reqs=None, dur=0.001), conv_src, pub, router, conc, cancel, cb
        )
        r._lifecycle.start()
        never = asyncio.Event()
        r._execution_task = r.execute_async(never.wait())

        await r._wait_for_sending_complete(MockStrategy())

        assert r._lifecycle.is_sending_complete
        assert r._lifecycle.timeout_triggered


class TestTimeoutHandling:
    async def test_returns_false_when_event_set(
        self, runner: PhaseRunner, time_traveler: MagicMock
    ) -> None:
        event = asyncio.Event()
        event.set()
        result = await runner._wait_for_event_with_timeout(
            name="t", event=event, timeout=10.0, task_to_cancel=None
        )
        assert result is False

    async def test_returns_true_on_timeout(
        self, runner: PhaseRunner, time_traveler: MagicMock
    ) -> None:
        event = asyncio.Event()
        result = await runner._wait_for_event_with_timeout(
            name="t", event=event, timeout=0.001, task_to_cancel=None
        )
        assert result is True

    async def test_cancels_task_on_timeout(
        self, runner: PhaseRunner, time_traveler: MagicMock
    ) -> None:
        event, never = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(never.wait())
        await runner._wait_for_event_with_timeout(
            name="t", event=event, timeout=0.001, task_to_cancel=task
        )
        await asyncio.sleep(0)
        assert task.cancelled()

    async def test_sets_event_on_timeout_when_configured(
        self, runner: PhaseRunner, time_traveler: MagicMock
    ) -> None:
        event = asyncio.Event()
        await runner._wait_for_event_with_timeout(
            name="t",
            event=event,
            timeout=0.001,
            task_to_cancel=None,
            set_event_on_timeout=True,
        )
        assert event.is_set()

    async def test_returns_true_when_timeout_zero(
        self, runner: PhaseRunner, time_traveler: MagicMock
    ) -> None:
        event = asyncio.Event()
        result = await runner._wait_for_event_with_timeout(
            name="t", event=event, timeout=0, task_to_cancel=None
        )
        assert result is True

    async def test_waits_indefinitely_when_timeout_none(
        self, runner: PhaseRunner, time_traveler: MagicMock
    ) -> None:
        event = asyncio.Event()

        async def set_later() -> None:
            await asyncio.sleep(0.01)
            event.set()

        asyncio.create_task(set_later())
        result = await runner._wait_for_event_with_timeout(
            name="t", event=event, timeout=None, task_to_cancel=None
        )
        assert result is False

    async def test_indefinite_wait_raises_task_exception_instead_of_hanging(
        self, runner: PhaseRunner
    ) -> None:
        """timeout=None has no bound to fall back on, so a raced task that
        raises before the event is set must fail the wait fast (#1041) rather
        than hang forever."""
        event = asyncio.Event()

        async def boom() -> None:
            raise RuntimeError("send_credit: no workers available for routing")

        task = asyncio.create_task(boom())

        with pytest.raises(RuntimeError, match="no workers available"):
            await asyncio.wait_for(
                runner._wait_for_event_with_timeout(
                    name="t", event=event, timeout=None, task_to_cancel=task
                ),
                timeout=5.0,
            )

    async def test_indefinite_wait_prioritizes_task_exception_over_simultaneous_event(
        self, runner: PhaseRunner
    ) -> None:
        """If the event is already set and the raced task has already failed
        by the time the wait begins, both futures can complete on the same
        tick; the failure must still win, or the phase reports success on a
        task that raised (CodeRabbit finding on #1041's own fix)."""
        event = asyncio.Event()
        event.set()

        async def boom() -> None:
            raise RuntimeError("send_credit: no workers available for routing")

        task = asyncio.create_task(boom())
        await asyncio.sleep(0)
        assert task.done()

        with pytest.raises(RuntimeError, match="no workers available"):
            await asyncio.wait_for(
                runner._wait_for_event_with_timeout(
                    name="t", event=event, timeout=None, task_to_cancel=task
                ),
                timeout=5.0,
            )

    async def test_indefinite_wait_ignores_cancelled_task_and_keeps_waiting(
        self, runner: PhaseRunner, time_traveler: MagicMock
    ) -> None:
        """A cancelled raced task is not a failure: the wait must keep
        waiting for the event rather than raising CancelledError."""
        event = asyncio.Event()
        never = asyncio.Event()
        task = asyncio.create_task(never.wait())
        task.cancel()

        async def set_later() -> None:
            await asyncio.sleep(0.01)
            event.set()

        asyncio.create_task(set_later())
        result = await runner._wait_for_event_with_timeout(
            name="t", event=event, timeout=None, task_to_cancel=task
        )
        assert result is False

    async def test_indefinite_wait_falls_through_when_task_finishes_cleanly(
        self, runner: PhaseRunner, time_traveler: MagicMock
    ) -> None:
        """A raced task that finishes with no exception is not a failure
        either: the wait must keep waiting for the event rather than
        returning early just because the task is done."""
        event = asyncio.Event()

        async def finish_quietly() -> None:
            return None

        task = asyncio.create_task(finish_quietly())

        async def set_later() -> None:
            await asyncio.sleep(0.01)
            event.set()

        asyncio.create_task(set_later())
        result = await runner._wait_for_event_with_timeout(
            name="t", event=event, timeout=None, task_to_cancel=task
        )
        assert result is False


class TestStuckSlotsRelease:
    async def test_release_calls_concurrency_manager(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        r._release_stuck_slots()
        conc.release_stuck_slots.assert_called_once_with(CreditPhase.PROFILING)


class TestProgressReporting:
    async def test_progress_loop_publishes_stats(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
        time_traveler: MagicMock,
    ) -> None:
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        task = asyncio.create_task(r._progress_report_loop())
        # Use longer sleep to ensure at least one progress publish in CI environments
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert pub.publish_progress.call_count >= 1


class TestSeamlessMode:
    async def test_router_phase_state_waits_for_detached_return_drain(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(cfg(seamless=True), conv_src, pub, router, conc, cancel, cb)
        r._router_phase_started = True
        pending_wait = MagicMock()
        pending_wait.done.return_value = False
        r._return_wait_task = pending_wait

        r._detach_orchestrator_and_cleanup(MagicMock())

        router.end_phase.assert_not_called()

        completed_wait = MagicMock()
        completed_wait.cancelled.return_value = False
        completed_wait.exception.return_value = None
        r._on_return_wait_complete(completed_wait)

        router.end_phase.assert_called_once_with(CreditPhase.PROFILING, None)

    async def test_returns_early_for_non_final_phase(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            result = await asyncio.wait_for(
                r.run(is_final_phase=False, seamless_to_next=True), timeout=1.0
            )
            assert isinstance(result, CreditPhaseStats)

    async def test_waits_for_returns_on_final_phase(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            await r.run(is_final_phase=True)
            pub.publish_phase_complete.assert_called_once()


class TestComponentOwnership:
    def test_phase_property_returns_configured_phase(self, runner: PhaseRunner) -> None:
        assert runner.phase == CreditPhase.PROFILING


class TestPhaseTypes:
    @pytest.mark.parametrize("phase", [CreditPhase.WARMUP, CreditPhase.PROFILING])
    async def test_runner_works_with_both_phases(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
        phase: CreditPhase,
    ) -> None:
        r = make_runner(cfg(phase=phase), conv_src, pub, router, conc, cancel, cb)
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            result = await r.run(is_final_phase=True)
            assert result.phase == phase


class TestEdgeCases:
    async def test_already_complete_returns_immediately(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: MockStrategy(),
        ):
            r._progress.all_credits_sent_event.set()
            r._progress.all_credits_returned_event.set()
            r._progress._counter._final_requests_sent = 0
            result = await r.run(is_final_phase=True)
            assert isinstance(result, CreditPhaseStats)

    async def test_cleanup_runs_on_exception(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        mock_ramper = MagicMock()
        r._rampers = [mock_ramper]
        strategy = MagicMock()
        strategy.setup_phase = AsyncMock(side_effect=RuntimeError("Test error"))
        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: strategy,
        ):
            with pytest.raises(RuntimeError):
                await r.run(is_final_phase=True)
            mock_ramper.stop.assert_called_once()

    async def test_timeout_skips_cancel_drain_when_all_credits_returned(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(cfg(dur=1.0), conv_src, pub, router, conc, cancel, cb)
        stats = CreditPhaseStats(
            phase=CreditPhase.PROFILING,
            start_ns=1,
            sent_end_ns=2,
            requests_end_ns=3,
            final_requests_sent=94,
            requests_sent=94,
            requests_completed=94,
            requests_cancelled=0,
            final_requests_completed=94,
            final_requests_cancelled=0,
            final_request_errors=0,
            final_sent_sessions=1,
            final_completed_sessions=1,
            final_cancelled_sessions=0,
        )
        r._progress.create_stats = MagicMock(return_value=stats)
        # Force the post-timeout cancel branch: pretend credits are still
        # outstanding at the initial check, time out the wait, then recompute
        # need == 0 so the empty-drain guard sets the event without waiting.
        r._progress.check_all_returned_or_cancelled = MagicMock(return_value=False)
        r._lifecycle.start()
        r._lifecycle.mark_sending_complete()

        with patch.object(
            r,
            "_wait_for_event_with_timeout",
            new=AsyncMock(return_value=True),
        ):
            await r._wait_for_returning_complete(MagicMock())

        router.cancel_all_credits.assert_awaited_once()
        assert r._progress.all_credits_returned_event.is_set()
        r._concurrency_manager.release_stuck_slots.assert_not_called()

    async def test_timeout_cancels_preserved_child_timers_before_draining(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """Grace-period timeout stops preserved child timers and waits for sent children."""
        r = make_runner(
            CreditPhaseConfig(
                phase=CreditPhase.PROFILING,
                timing_mode=TimingMode.REQUEST_RATE,
                expected_num_sessions=1,
                grace_period_sec=1.0,
            ),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
        )
        orchestrator = MagicMock()
        orchestrator.has_pending_branch_work.return_value = True
        orchestrator.expire_replay_deadlines = AsyncMock()
        r._branch_orchestrator = orchestrator

        # Root sent and frozen, then one preserved child already fired while another
        # timer is still pending on the scheduler.
        r._progress.increment_sent(
            TurnToSend(
                conversation_id="root",
                turn_index=0,
                num_turns=1,
                x_correlation_id="r1",
            )
        )
        r._progress.freeze_sent_counts()
        r._progress.increment_sent(
            TurnToSend(
                conversation_id="child-a",
                turn_index=0,
                num_turns=1,
                x_correlation_id="ca",
                agent_depth=1,
                counts_toward_phase_target=False,
            )
        )
        r._progress.increment_returned(is_final_turn=True, cancelled=False)

        async def _never_fire() -> None:
            raise AssertionError("pending child timer must be cancelled on timeout")

        r._scheduler.schedule_later(60.0, _never_fire())
        r._lifecycle.start()
        r._lifecycle.mark_sending_complete()

        async def _complete_child_on_cancel() -> None:
            # child-a returns cancelled asynchronously after cancel_all_credits,
            # so runner must compute need == 1 and wait for the drain event.
            def _return_child() -> None:
                if r._progress.increment_returned(
                    is_final_turn=True, cancelled=True, is_child=True
                ):
                    r._progress.all_credits_returned_event.set()

            asyncio.get_running_loop().call_soon(_return_child)

        router.cancel_all_credits.side_effect = _complete_child_on_cancel

        with patch.object(
            r,
            "_wait_for_event_with_timeout",
            new=AsyncMock(return_value=True),
        ):
            await r._wait_for_returning_complete(MagicMock())

        assert not r._credit_issuer.can_dispatch_child_turn()
        assert r._scheduler.pending_count == 0
        orchestrator.expire_replay_deadlines.assert_awaited_once_with(
            preserve_child_dispatches=False
        )
        router.cancel_all_credits.assert_awaited_once()
        final_stats = r._progress.create_stats(r._lifecycle)
        assert final_stats.final_requests_sent == 2
        assert final_stats.final_requests_completed == 1
        assert final_stats.final_requests_cancelled == 1
        assert r._progress.all_credits_returned_event.is_set()

    async def test_timeout_cancels_credits_before_blocked_orchestrator_rollback(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """Timeout must call cancel_all_credits() even if rollback is blocked on
        a parent lock held by a sibling waiting for a prefill slot."""
        r = make_runner(
            CreditPhaseConfig(
                phase=CreditPhase.PROFILING,
                timing_mode=TimingMode.REQUEST_RATE,
                expected_num_sessions=1,
                grace_period_sec=1.0,
            ),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
        )
        parent_lock = asyncio.Lock()
        await parent_lock.acquire()
        events: list[str] = []

        async def _rollback_needs_parent_lock(
            *, preserve_child_dispatches: bool = False
        ) -> None:
            assert preserve_child_dispatches is False
            events.append("rollback_started")
            async with parent_lock:
                events.append("rollback_finished")

        orchestrator = MagicMock()
        orchestrator.has_pending_branch_work.return_value = True
        orchestrator.expire_replay_deadlines = AsyncMock(
            side_effect=_rollback_needs_parent_lock
        )
        r._branch_orchestrator = orchestrator

        r._progress.increment_sent(
            TurnToSend(
                conversation_id="root",
                turn_index=0,
                num_turns=1,
                x_correlation_id="r1",
            )
        )
        r._progress.freeze_sent_counts()
        r._lifecycle.start()
        r._lifecycle.mark_sending_complete()

        async def _cancel_releases_sibling_lock() -> None:
            events.append("cancel_all_credits")
            parent_lock.release()

            def _return_root() -> None:
                if r._progress.increment_returned(is_final_turn=True, cancelled=True):
                    r._progress.all_credits_returned_event.set()

            asyncio.get_running_loop().call_soon(_return_root)

        router.cancel_all_credits.side_effect = _cancel_releases_sibling_lock

        with patch.object(
            r,
            "_wait_for_event_with_timeout",
            new=AsyncMock(return_value=True),
        ):
            await asyncio.wait_for(
                r._wait_for_returning_complete(MagicMock()), timeout=1.0
            )
        await asyncio.sleep(0)

        assert events[0] == "cancel_all_credits"
        assert "rollback_finished" in events
        assert r._progress.all_credits_returned_event.is_set()

    async def test_retained_child_timers_cancelled_when_request_cap_closes_gate(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """With sessions=1 and requests=2, a sibling reaching the request cap
        cancels and abandons another retained child's 1-hour timer immediately."""
        r = make_runner(
            CreditPhaseConfig(
                phase=CreditPhase.PROFILING,
                timing_mode=TimingMode.REQUEST_RATE,
                expected_num_sessions=1,
                total_expected_requests=2,
            ),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
        )
        orchestrator = MagicMock()
        orchestrator.expire_replay_deadlines = AsyncMock()
        r._branch_orchestrator = orchestrator

        # Root turn 0 satisfies expected_num_sessions=1 while requests=2 remains open.
        r._lifecycle.start()
        r._progress.increment_sent(
            TurnToSend(
                conversation_id="root",
                turn_index=0,
                num_turns=1,
                x_correlation_id="r1",
            )
        )
        r._progress.freeze_sent_counts()
        r._progress.all_credits_sent_event.set()

        async def _hour_long_child() -> None:
            raise AssertionError("1-hour retained child timer should be cancelled")

        retained_timer = _hour_long_child()
        r._scheduler.schedule_later(3600.0, retained_timer)
        orchestrator.pending_child_dispatches.return_value = {retained_timer}

        r._credit_issuer.replay_gate.cancel = AsyncMock()

        await r._wait_for_sending_complete(MagicMock())
        assert r._scheduler.pending_count == 1
        orchestrator.expire_replay_deadlines.assert_awaited_once_with(
            preserve_child_dispatches=True
        )
        r._credit_issuer.replay_gate.cancel.assert_not_awaited()

        # First child now dispatches and hits total_expected_requests=2.
        await r._credit_issuer._issue_credit_internal(
            TurnToSend(
                conversation_id="child-a",
                turn_index=0,
                num_turns=1,
                x_correlation_id="ca",
                agent_depth=1,
                counts_toward_phase_target=False,
            )
        )
        await asyncio.sleep(0)

        assert r._scheduler.pending_count == 0
        r._credit_issuer.replay_gate.cancel.assert_awaited_once_with(
            notify_refused=True
        )
        assert orchestrator.expire_replay_deadlines.await_count == 2
        orchestrator.expire_replay_deadlines.assert_awaited_with(
            preserve_child_dispatches=False
        )

    async def test_retained_child_timers_cancelled_when_duration_expires(
        self,
        time_traveler,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """With sessions=1 and expected_duration_sec=0.2, expiring duration
        cancels and abandons a retained 1-hour child timer without waiting."""
        r = make_runner(
            CreditPhaseConfig(
                phase=CreditPhase.PROFILING,
                timing_mode=TimingMode.REQUEST_RATE,
                expected_num_sessions=1,
                expected_duration_sec=0.2,
                grace_period_sec=10.0,
            ),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
        )
        orchestrator = MagicMock()
        orchestrator.expire_replay_deadlines = AsyncMock()
        r._branch_orchestrator = orchestrator

        r._lifecycle.start()
        r._progress.increment_sent(
            TurnToSend(
                conversation_id="root",
                turn_index=0,
                num_turns=1,
                x_correlation_id="r1",
            )
        )
        r._progress.freeze_sent_counts()
        r._progress.all_credits_sent_event.set()

        async def _hour_long_child() -> None:
            raise AssertionError("1-hour retained child timer should be cancelled")

        retained_timer = _hour_long_child()
        r._scheduler.schedule_later(3600.0, retained_timer)
        orchestrator.pending_child_dispatches.return_value = {retained_timer}

        await r._wait_for_sending_complete(MagicMock())
        assert r._scheduler.pending_count == 1
        assert r._credit_issuer.can_dispatch_child_turn()

        # Advance virtual clock past expected_duration_sec=0.2s (well before 10s grace).
        await time_traveler.sleep(0.25)

        assert not r._credit_issuer.can_dispatch_child_turn()
        assert r._scheduler.pending_count == 0
        assert orchestrator.expire_replay_deadlines.await_count == 2
        orchestrator.expire_replay_deadlines.assert_awaited_with(
            preserve_child_dispatches=False
        )

    async def test_seamless_non_final_phase_keeps_preserved_child_timers_until_return_wait_done(
        self,
        time_traveler_no_patch_sleep,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """A seamless non-final profiling phase must not cancel preserved child
        timers or tear down the orchestrator before its background return wait ends."""
        r = make_runner(
            CreditPhaseConfig(
                phase=CreditPhase.PROFILING,
                timing_mode=TimingMode.REQUEST_RATE,
                expected_num_sessions=1,
            ),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
        )
        orchestrator = MagicMock()
        orchestrator.has_pending_branch_work.return_value = True
        orchestrator.dispatch_pre_session_branches = AsyncMock()
        orchestrator.expire_replay_deadlines = AsyncMock()
        r._branch_orchestrator = orchestrator

        child_fired = asyncio.Event()

        async def _delayed_child() -> None:
            child_fired.set()
            orchestrator.has_pending_branch_work.return_value = False
            r._progress.all_credits_returned_event.set()

        class _RootDoneStrategy(MockStrategy):
            async def execute_phase(self) -> None:
                self.execute_called = True
                r._progress.increment_sent(
                    TurnToSend(
                        conversation_id="root",
                        turn_index=0,
                        num_turns=1,
                        x_correlation_id="r1",
                    )
                )
                r._progress.freeze_sent_counts()
                timer = _delayed_child()
                r._scheduler.schedule_later(0.1, timer)
                orchestrator.pending_child_dispatches.return_value = {timer}
                r._progress.all_credits_sent_event.set()

        with patch(
            "aiperf.timing.phase.runner.plugins.get_class",
            return_value=lambda **kw: _RootDoneStrategy(),
        ):
            await r.run(is_final_phase=False, seamless_to_next=True)

        # Seamless run() returned immediately while the delayed child is still pending.
        assert r._return_wait_task is not None
        assert not r._return_wait_task.done()
        assert r._scheduler.pending_count == 1
        assert not child_fired.is_set()
        orchestrator.cleanup.assert_not_called()

        await asyncio.sleep(0.15)
        await r._return_wait_task

        assert child_fired.is_set()
        orchestrator.cleanup.assert_called_once()
        router.end_phase.assert_called_once_with(CreditPhase.PROFILING, None)

    async def test_accelerated_warmup_drain_cancels_paced_sends_first(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """Queued paced sends give their slots back before any forced release."""
        r = make_runner(cfg(dur=1.0), conv_src, pub, router, conc, cancel, cb)
        calls: list[str] = []
        r._credit_issuer = MagicMock()
        r._credit_issuer.cancel_paced_sends.side_effect = lambda: calls.append("paced")
        router.cancel_all_credits.side_effect = lambda: calls.append("credits")

        await r._cancel_accelerated_warmup_drain(timeout=1.0)

        assert calls == ["paced", "credits"]
        r._concurrency_manager.release_stuck_slots.assert_not_called()

    async def test_cancel_drops_queued_paced_sends(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """A cancelled phase must not send turns still queued behind a lane slot."""
        r = make_runner(cfg(dur=1.0), conv_src, pub, router, conc, cancel, cb)
        r._credit_issuer = MagicMock()

        r.cancel()

        r._credit_issuer.cancel_paced_sends.assert_called_once_with()


class TestFixedScheduleConfigCorrection:
    """Tests for FIXED_SCHEDULE mode config correction using actual dataset size."""

    async def test_fixed_schedule_updates_config_from_dataset_metadata(
        self,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """FIXED_SCHEDULE should use dataset metadata size, not config values."""
        # Config says 100 requests/sessions, but dataset only has 2 conversations
        config = cfg(mode=TimingMode.FIXED_SCHEDULE, reqs=100)
        config = config.model_copy(update={"expected_num_sessions": 100})

        conv_src = MagicMock()
        conv_src.dataset_metadata = make_dataset_metadata([("c1", 3), ("c2", 2)])

        r = make_runner(config, conv_src, pub, router, conc, cancel, cb)

        # Config should be updated to reflect actual dataset size
        assert r._config.total_expected_requests == 5  # 3 + 2 turns
        assert r._config.expected_num_sessions == 2  # 2 conversations

    @pytest.mark.parametrize(
        "request_cap,expected_requests",
        [
            param(3, 3, id="request_cap"),
            param(None, 5, id="whole_trace"),
        ],
    )  # fmt: skip
    async def test_fixed_schedule_preserves_user_request_limit(
        self,
        request_cap: int | None,
        expected_requests: int,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        config = cfg(mode=TimingMode.FIXED_SCHEDULE, reqs=request_cap)
        conv_src = MagicMock()
        conv_src.dataset_metadata = make_dataset_metadata([("c1", 3), ("c2", 2)])

        runner = make_runner(config, conv_src, pub, router, conc, cancel, cb)

        assert runner._config.total_expected_requests == expected_requests
        assert runner._config.expected_num_sessions == 2

    @pytest.mark.parametrize(
        "request_cap,expected_requests", [(None, 3), (2, 2), (10, 3)]
    )
    async def test_fixed_schedule_excludes_virtual_turns_from_expected_requests(
        self,
        request_cap: int | None,
        expected_requests: int,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        metadata = make_dataset_metadata([("root", 2), ("child", 2)])
        metadata.conversations[0].turns[0].no_request = True
        metadata.conversations[1].is_root = False
        metadata.conversations[0].branches = [
            ConversationBranchInfo(
                branch_id="root:0",
                child_conversation_ids=["child"],
                mode=ConversationBranchMode.SPAWN,
            )
        ]
        metadata.conversations[0].turns[0].branch_ids = ["root:0"]
        conv_src = MagicMock()
        conv_src.dataset_metadata = metadata

        runner = make_runner(
            cfg(mode=TimingMode.FIXED_SCHEDULE, reqs=request_cap),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
        )

        assert metadata.total_turn_count == 4
        assert metadata.total_request_count == 3
        assert runner._config.total_expected_requests == expected_requests
        assert runner._config.expected_num_sessions == 2

    async def test_fixed_schedule_last_root_send_preserves_pending_child_turn(
        self,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        metadata = make_dataset_metadata([("root", 2), ("child", 2)])
        metadata.conversations[1].is_root = False
        metadata.conversations[0].branches = [
            ConversationBranchInfo(
                branch_id="root:0",
                child_conversation_ids=["child"],
                mode=ConversationBranchMode.SPAWN,
            )
        ]
        metadata.conversations[0].turns[0].branch_ids = ["root:0"]
        conv_src = MagicMock()
        conv_src.dataset_metadata = metadata
        runner = make_runner(
            cfg(mode=TimingMode.FIXED_SCHEDULE, reqs=None),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
        )
        counter = runner._progress.counter

        def turn(conv: str, index: int, depth: int = 0) -> TurnToSend:
            return TurnToSend(
                conversation_id=conv,
                x_correlation_id=conv,
                turn_index=index,
                num_turns=2,
                agent_depth=depth,
            )

        assert counter.increment_sent(turn("root", 0))[1] is False
        assert counter.increment_sent(turn("child", 0, 1))[1] is False
        assert counter.increment_sent(turn("root", 1))[1] is False
        assert counter.increment_sent(turn("child", 1, 1))[1] is True

    @pytest.mark.parametrize("cap,expected", [(None, 2), (1, 1), (10, 2)])
    async def test_fixed_shared_spawn_keeps_both_request_instances(
        self, cap: int | None, expected: int, pub, router, conc, cancel, cb
    ) -> None:
        metadata = make_dataset_metadata([("p1", 1), ("p2", 1), ("shared", 1)])
        for parent in metadata.conversations[:2]:
            parent.turns[0].no_request = True
            parent.turns[0].timestamp_ms = 0
            parent.turns[0].branch_ids = [f"{parent.conversation_id}:0"]
            parent.branches = [
                ConversationBranchInfo(
                    branch_id=parent.turns[0].branch_ids[0],
                    child_conversation_ids=["shared"],
                    mode=ConversationBranchMode.SPAWN,
                )
            ]
        metadata.conversations[2].is_root = False
        source = MagicMock(dataset_metadata=metadata)
        runner = make_runner(
            cfg(mode=TimingMode.FIXED_SCHEDULE, reqs=cap),
            source,
            pub,
            router,
            conc,
            cancel,
            cb,
        )
        assert metadata.total_request_count == 2
        assert runner._config.total_expected_requests == expected
        counter = runner._progress.counter
        first = TurnToSend(
            conversation_id="shared",
            x_correlation_id="first-instance",
            turn_index=0,
            num_turns=1,
            agent_depth=1,
        )
        assert runner._credit_issuer.can_dispatch_child_turn()
        assert counter.increment_sent(first)[1] is (expected == 1)
        assert runner._credit_issuer.can_dispatch_child_turn() is (expected > 1)
        if expected > 1:
            second = TurnToSend(
                conversation_id="shared",
                x_correlation_id="second-instance",
                turn_index=0,
                num_turns=1,
                agent_depth=1,
            )
            assert counter.increment_sent(second)[1] is True
            assert not runner._credit_issuer.can_dispatch_child_turn()

    async def test_fixed_reused_post_descriptor_admits_its_second_child(
        self, pub, router, conc, cancel, cb
    ) -> None:
        metadata = make_dataset_metadata([("root", 2), ("child", 1)])
        root, child = metadata.conversations
        root.branches = [
            ConversationBranchInfo(
                branch_id="root:0",
                child_conversation_ids=["child"],
                mode=ConversationBranchMode.SPAWN,
                is_background=True,
            )
        ]
        for index, turn in enumerate(root.turns):
            turn.branch_ids = ["root:0"]
            turn.timestamp_ms = index
        child.is_root = False
        runner = make_runner(
            cfg(mode=TimingMode.FIXED_SCHEDULE, reqs=None),
            MagicMock(dataset_metadata=metadata),
            pub,
            router,
            conc,
            cancel,
            cb,
        )
        assert runner._config.total_expected_requests == 4
        counter = runner._progress.counter
        for conv, corr, index, num_turns, depth in [
            ("root", "parent", 0, 2, 0),
            ("child", "first-child", 0, 1, 1),
            ("root", "parent", 1, 2, 0),
        ]:
            assert (
                counter.increment_sent(
                    TurnToSend(
                        conversation_id=conv,
                        x_correlation_id=corr,
                        turn_index=index,
                        num_turns=num_turns,
                        agent_depth=depth,
                    )
                )[1]
                is False
            )
        assert runner._credit_issuer.can_dispatch_child_turn()
        assert (
            counter.increment_sent(
                TurnToSend(
                    conversation_id="child",
                    x_correlation_id="second-child",
                    turn_index=0,
                    num_turns=1,
                    agent_depth=1,
                )
            )[1]
            is True
        )

    async def test_fixed_schedule_without_metadata_uses_config(
        self,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """FIXED_SCHEDULE without metadata falls back to config values."""
        config = cfg(mode=TimingMode.FIXED_SCHEDULE, reqs=100)

        conv_src = MagicMock()
        conv_src.dataset_metadata = None

        r = make_runner(config, conv_src, pub, router, conc, cancel, cb)

        # Config should remain unchanged
        assert r._config.total_expected_requests == 100

    async def test_request_rate_mode_ignores_dataset_metadata(
        self,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """REQUEST_RATE mode should use config values even with metadata."""
        config = cfg(mode=TimingMode.REQUEST_RATE, reqs=100)

        conv_src = MagicMock()
        conv_src.dataset_metadata = make_dataset_metadata([("c1", 1)])

        r = make_runner(config, conv_src, pub, router, conc, cancel, cb)

        # Config should remain unchanged for REQUEST_RATE
        assert r._config.total_expected_requests == 100

    async def test_user_centric_rate_mode_ignores_dataset_metadata(
        self,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """USER_CENTRIC_RATE mode should use config values even with metadata."""
        config = cfg(mode=TimingMode.USER_CENTRIC_RATE, reqs=100)

        conv_src = MagicMock()
        conv_src.dataset_metadata = make_dataset_metadata([("c1", 1)])

        r = make_runner(config, conv_src, pub, router, conc, cancel, cb)

        # Config should remain unchanged for USER_CENTRIC_RATE
        assert r._config.total_expected_requests == 100

    async def test_sessions_from_dataset_resolves_to_conversation_count(
        self,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """``sessions: all`` targets every loaded conversation, not the turn count."""
        config = cfg(reqs=None).model_copy(update={"sessions_from_dataset": True})

        conv_src = MagicMock()
        conv_src.dataset_metadata = make_dataset_metadata(
            [("c1", 2), ("c2", 2), ("c3", 1)]
        )

        r = make_runner(config, conv_src, pub, router, conc, cancel, cb)

        assert r._config.expected_num_sessions == 3
        assert r._config.total_expected_requests is None
        conv_src.start_full_pass.assert_called_once_with()

    async def test_sessions_from_dataset_counts_only_root_conversations(
        self,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """DAG children run inside their root's session, so only roots count."""
        config = cfg(reqs=None).model_copy(update={"sessions_from_dataset": True})
        metadata = make_dataset_metadata(
            [("root", 1), ("branch_a", 2), ("branch_b", 2)]
        )
        for child in metadata.conversations[1:]:
            child.is_root = False

        conv_src = MagicMock()
        conv_src.dataset_metadata = metadata

        r = make_runner(config, conv_src, pub, router, conc, cancel, cb)

        assert r._config.expected_num_sessions == 1

    async def test_sessions_from_dataset_without_metadata_leaves_config(
        self,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        config = cfg(reqs=None).model_copy(update={"sessions_from_dataset": True})

        conv_src = MagicMock()
        conv_src.dataset_metadata = None

        r = make_runner(config, conv_src, pub, router, conc, cancel, cb)

        assert r._config.expected_num_sessions is None

    async def test_fixed_schedule_filtered_dataset_scenario(
        self,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """Simulates start/end offset filtering that reduces dataset size."""
        # Original file had 1000 conversations, config reflects that
        config = cfg(mode=TimingMode.FIXED_SCHEDULE, reqs=1000)
        config = config.model_copy(update={"expected_num_sessions": 1000})

        # But filtering reduced to just 2 conversations
        conv_src = MagicMock()
        conv_src.dataset_metadata = make_dataset_metadata(
            [("filtered_1", 1), ("filtered_2", 1)]
        )

        r = make_runner(config, conv_src, pub, router, conc, cancel, cb)

        # Config should reflect the filtered dataset, not the original
        assert r._config.total_expected_requests == 2
        assert r._config.expected_num_sessions == 2


class TestPhaseRunnerWorkerReadiness:
    """The phase must gate credit issuance on worker readiness. Regression
    coverage for the startup-race deadlock (see PhaseRunner._run_strategy)."""

    async def test_run_strategy_awaits_wait_for_workers_with_start_timeout(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        # Pins the barrier's timeout to START_TIMEOUT. Gating is proven by the
        # real-router test below; the mock barrier here never blocks.
        r = make_runner(cfg(), conv_src, pub, router, conc, cancel, cb)
        r._progress.all_credits_sent_event.set()
        r._progress.all_credits_returned_event.set()

        await r._run_strategy(MockStrategy(), is_final_phase=True)

        router.wait_for_workers.assert_awaited_once_with(
            timeout=Environment.SERVICE.START_TIMEOUT
        )

    async def test_run_strategy_blocks_execution_until_worker_registers(
        self,
        benchmark_run,
        conv_src: MagicMock,
        pub: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        # Regression guard for the startup-race deadlock. Uses the REAL
        # StickyCreditRouter barrier (not a mock), so it actually gates
        # execution: with no workers, _run_strategy must block before running
        # execute_phase. A barrier placed after execute_async (the original
        # bug) would let execute_phase run here and fail the first assert.
        real_router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        r = make_runner(cfg(), conv_src, pub, real_router, conc, cancel, cb)

        class GatedStrategy(MockStrategy):
            async def execute_phase(self) -> None:
                self.execute_called = True
                r._progress.all_credits_sent_event.set()
                r._progress.all_credits_returned_event.set()

        strategy = GatedStrategy()
        run_task = asyncio.create_task(r._run_strategy(strategy, is_final_phase=True))

        # Advance to the barrier. With no worker registered the phase must block
        # there, before kicking off the issuance task. ``_execution_task`` stays
        # None iff the barrier precedes issuance; if it has been created here the
        # barrier was placed after ``execute_async`` (the original deadlock).
        await asyncio.sleep(0.1)
        assert r._execution_task is None, (
            "issuance task was created before the worker-readiness barrier "
            "released: the barrier is not gating execution (startup-race "
            "regression)"
        )
        assert not run_task.done()

        # First worker registers -> barrier releases -> phase runs to completion.
        real_router._register_worker("worker-1")
        await asyncio.wait_for(run_task, timeout=5.0)
        assert strategy.execute_called


@pytest.mark.parametrize(
    "phase",
    [
        param(CreditPhase.WARMUP, id="warmup"),
        param(CreditPhase.PROFILING, id="profiling"),
    ],
)  # fmt: skip
def test_phase_completion_labels_worker_errors(phase: CreditPhase) -> None:
    runner = PhaseRunner.__new__(PhaseRunner)
    stats = CreditPhaseStats(
        phase=phase,
        final_requests_completed=3,
        final_requests_cancelled=0,
        final_request_errors=1,
    )

    message = runner._format_phase_complete(stats)

    assert f"Phase {phase} ({phase}) complete" in message
    assert "completed=3, cancelled=0, worker_errors=1" in message


class TestWarmupProgressHeartbeat:
    """Warmup emits a throttled INFO heartbeat in _progress_report_loop
    (AIPERF_SERVICE_WARMUP_PROGRESS_LOG_INTERVAL, default 30s, 0 disables) so
    headless warmup stays observable when no interactive UI consumes progress.
    """

    def test_format_warmup_progress_includes_returned_target_and_elapsed(self):
        stats = CreditPhaseStats(
            phase=CreditPhase.WARMUP,
            requests_sent=40,
            requests_completed=30,
            requests_cancelled=2,
            request_errors=1,
            total_expected_requests=50,
        )
        msg = PhaseRunner._format_warmup_progress(stats)
        assert "Phase warmup progress" in msg
        assert "returned=32/50" in msg  # completed + cancelled / target
        assert "sent=40" in msg
        assert " | worker_errors=1 | " in msg
        assert "elapsed=" in msg

    def test_format_warmup_progress_prefers_final_requests_sent(self):
        # When both are populated, final_requests_sent is the primary target;
        # total_expected_requests is only the fallback. Guards a regression
        # that would silently prefer the fallback.
        stats = CreditPhaseStats(
            phase=CreditPhase.WARMUP,
            requests_sent=40,
            requests_completed=30,
            requests_cancelled=2,
            final_requests_sent=42,
            total_expected_requests=50,
        )
        msg = PhaseRunner._format_warmup_progress(stats)
        assert "returned=32/42" in msg  # completed + cancelled / final_requests_sent
        assert "/50" not in msg

    def test_format_warmup_progress_without_target(self):
        stats = CreditPhaseStats(
            phase=CreditPhase.WARMUP,
            requests_sent=5,
            requests_completed=3,
        )
        msg = PhaseRunner._format_warmup_progress(stats)
        assert "returned=3" in msg and "returned=3/" not in msg  # no target

    def test_warmup_log_interval_env_field_exists(self):
        # 0 disables; default is a positive heartbeat cadence.
        assert Environment.SERVICE.WARMUP_PROGRESS_LOG_INTERVAL >= 0.0

    async def _drive_progress_loop(
        self,
        runner: PhaseRunner,
        pub: MagicMock,
        monotonic_values: list[float],
        stop_after_publishes: int,
    ) -> MagicMock:
        """Run _progress_report_loop with a controlled clock and stop it after
        a fixed number of publish_progress calls. Returns the patched info mock.
        """
        stats = CreditPhaseStats(phase=runner._config.phase, requests_sent=1)
        runner._progress.create_stats = MagicMock(return_value=stats)

        publishes = 0

        async def _publish(_stats: CreditPhaseStats) -> None:
            nonlocal publishes
            publishes += 1
            if publishes >= stop_after_publishes:
                raise asyncio.CancelledError

        pub.publish_progress = AsyncMock(side_effect=_publish)

        clock = iter(monotonic_values)
        last = [monotonic_values[-1]]

        def _monotonic() -> float:
            try:
                return next(clock)
            except StopIteration:
                return last[0]

        info_mock = MagicMock()
        with (
            patch("aiperf.timing.phase.runner.time.monotonic", new=_monotonic),
            patch.object(runner, "info", new=info_mock),
            pytest.raises(asyncio.CancelledError),
        ):
            await runner._progress_report_loop()
        return info_mock

    async def test_warmup_heartbeat_throttled_to_once_per_interval(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(
            cfg(phase=CreditPhase.WARMUP), conv_src, pub, router, conc, cancel, cb
        )
        # interval=10; setup reads 0 (next_at=10). Loop reads now at 1,5,11,15,22:
        # fires at 11 (next_at=21) and 22 (next_at=32) -> exactly 2 heartbeats.
        with patch.object(Environment.SERVICE, "WARMUP_PROGRESS_LOG_INTERVAL", 10.0):
            info_mock = await self._drive_progress_loop(
                r, pub, [0, 1, 5, 11, 15, 22], stop_after_publishes=6
            )
        assert info_mock.call_count == 2

    async def test_warmup_heartbeat_disabled_when_interval_zero(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(
            cfg(phase=CreditPhase.WARMUP), conv_src, pub, router, conc, cancel, cb
        )
        with patch.object(Environment.SERVICE, "WARMUP_PROGRESS_LOG_INTERVAL", 0.0):
            info_mock = await self._drive_progress_loop(
                r, pub, [0, 100, 200, 300], stop_after_publishes=3
            )
        info_mock.assert_not_called()

    async def test_no_heartbeat_when_phase_not_warmup(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        r = make_runner(
            cfg(phase=CreditPhase.PROFILING), conv_src, pub, router, conc, cancel, cb
        )
        with patch.object(Environment.SERVICE, "WARMUP_PROGRESS_LOG_INTERVAL", 10.0):
            info_mock = await self._drive_progress_loop(
                r, pub, [0, 11, 22, 33], stop_after_publishes=3
            )
        info_mock.assert_not_called()


class TestWarmupServerMetricsFlushBarrier:
    async def test_warmup_waits_for_flush_before_phase_complete(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        events: list[object] = []

        async def record_sleep(delay: float) -> None:
            events.append(("flush", delay))

        async def record_phase_complete(*args, **kwargs) -> None:
            events.append("phase_complete")

        run = make_run_from_cli(
            CLIConfig(
                model_names=["test-model"],
                endpoint_type=EndpointType.CHAT,
                urls=["http://localhost:8000/v1/chat"],
            )
        )
        run.cfg.server_metrics.enabled = True
        pub.server_metrics_runtime_active = True
        pub.server_metrics_collector_count = 1

        runner = make_runner(
            cfg(phase=CreditPhase.WARMUP),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
            run=run,
        )
        pub.publish_phase_complete = AsyncMock(side_effect=record_phase_complete)
        runner._lifecycle.start()
        runner._lifecycle.mark_sending_complete(timeout_triggered=False)
        runner._progress.all_credits_returned_event.set()

        original_flush = Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD
        Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = 1.25
        try:
            with patch(
                "aiperf.timing.phase.runner.asyncio.sleep",
                side_effect=record_sleep,
            ):
                await runner._wait_for_returning_complete(phase_id="phase-warmup")
        finally:
            Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = original_flush

        assert events[0][0] == "flush"
        assert events[0][1] == pytest.approx(1.25, abs=0.05)
        assert "phase_complete" in events
        assert events.index("phase_complete") > 0

    async def test_profiling_skips_warmup_flush_barrier(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        events: list[object] = []

        async def record_sleep(delay: float) -> None:
            events.append(("flush", delay))

        run = make_run_from_cli(
            CLIConfig(
                model_names=["test-model"],
                endpoint_type=EndpointType.CHAT,
                urls=["http://localhost:8000/v1/chat"],
            )
        )
        run.cfg.server_metrics.enabled = True
        runner = make_runner(
            cfg(phase=CreditPhase.PROFILING),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
            run=run,
        )
        runner._lifecycle.start()
        runner._lifecycle.mark_sending_complete(timeout_triggered=False)
        runner._progress.all_credits_returned_event.set()

        original_flush = Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD
        Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = 1.25
        try:
            with patch(
                "aiperf.timing.phase.runner.asyncio.sleep",
                side_effect=record_sleep,
            ):
                await runner._wait_for_returning_complete(phase_id="phase-profile")
        finally:
            Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = original_flush

        assert events == []
        pub.publish_phase_complete.assert_awaited_once()

    async def test_warmup_waits_for_boundary_ready_after_phase_complete(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        events: list[str] = []

        async def record_phase_complete(*args, **kwargs) -> None:
            events.append("phase_complete")

        async def record_ready(timeout: float, cancel_event=None) -> bool:
            events.append("boundary_ready_wait")
            return True

        run = make_run_from_cli(
            CLIConfig(
                model_names=["test-model"],
                endpoint_type=EndpointType.CHAT,
                urls=["http://localhost:8000/v1/chat"],
            )
        )
        run.cfg.server_metrics.enabled = True
        pub.server_metrics_runtime_active = True
        pub.server_metrics_collector_count = 1
        runner = make_runner(
            cfg(phase=CreditPhase.WARMUP),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
            run=run,
        )
        pub.publish_phase_complete = AsyncMock(side_effect=record_phase_complete)
        pub.wait_for_warmup_boundary_ready = AsyncMock(side_effect=record_ready)
        runner._lifecycle.start()
        runner._lifecycle.mark_sending_complete(timeout_triggered=False)
        runner._progress.all_credits_returned_event.set()

        original_flush = Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD
        Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = 0.0
        try:
            await runner._wait_for_returning_complete(phase_id="phase-warmup")
        finally:
            Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = original_flush

        assert events == ["phase_complete", "boundary_ready_wait"]
        pub.clear_warmup_boundary_ready.assert_called()

    async def test_warmup_boundary_ready_timeout_aborts_before_profiling(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """Missing drain ack must fail the warmup phase, not soft-continue."""
        run = make_run_from_cli(
            CLIConfig(
                model_names=["test-model"],
                endpoint_type=EndpointType.CHAT,
                urls=["http://localhost:8000/v1/chat"],
            )
        )
        run.cfg.server_metrics.enabled = True
        pub.server_metrics_runtime_active = True
        pub.server_metrics_collector_count = 2
        runner = make_runner(
            cfg(phase=CreditPhase.WARMUP),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
            run=run,
        )
        pub.publish_phase_complete = AsyncMock()
        pub.wait_for_warmup_boundary_ready = AsyncMock(return_value=False)
        runner._lifecycle.start()
        runner._lifecycle.mark_sending_complete(timeout_triggered=False)
        runner._progress.all_credits_returned_event.set()

        original_flush = Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD
        original_scrape = Environment.SERVER_METRICS.SCRAPE_TIMEOUT
        original_override = Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT
        Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = 0.2
        Environment.SERVER_METRICS.SCRAPE_TIMEOUT = 8.0
        Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT = None
        try:
            with pytest.raises(TimeoutError, match="warmup boundary ready"):
                await runner._wait_for_returning_complete(phase_id="phase-warmup")
            # flush(0.2) + scrape(8) * (runtime_count 2 + 2) + 5 = 37.2
            pub.wait_for_warmup_boundary_ready.assert_awaited_once_with(
                37.2, cancel_event=runner._cancel_event
            )
        finally:
            Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = original_flush
            Environment.SERVER_METRICS.SCRAPE_TIMEOUT = original_scrape
            Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT = original_override

    async def test_cancel_during_boundary_wait_leaves_via_cancel_path(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """cancel() during the ack wait must not surface as a boundary TimeoutError."""
        run = make_run_from_cli(
            CLIConfig(
                model_names=["test-model"],
                endpoint_type=EndpointType.CHAT,
                urls=["http://localhost:8000/v1/chat"],
            )
        )
        run.cfg.server_metrics.enabled = True
        pub.server_metrics_runtime_active = True
        pub.server_metrics_collector_count = 2
        runner = make_runner(
            cfg(phase=CreditPhase.WARMUP),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
            run=run,
        )
        pub.publish_phase_complete = AsyncMock()

        async def wait_then_cancel(timeout: float, cancel_event=None) -> bool:
            asyncio.get_running_loop().call_soon(runner.cancel)
            await asyncio.wait_for(cancel_event.wait(), timeout=5.0)
            return False

        pub.wait_for_warmup_boundary_ready = AsyncMock(side_effect=wait_then_cancel)
        runner._lifecycle.start()
        runner._lifecycle.mark_sending_complete(timeout_triggered=False)
        runner._progress.all_credits_returned_event.set()

        original_flush = Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD
        original_scrape = Environment.SERVER_METRICS.SCRAPE_TIMEOUT
        original_override = Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT
        Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = 0.2
        Environment.SERVER_METRICS.SCRAPE_TIMEOUT = 8.0
        Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT = None
        try:
            await runner._publish_phase_complete_with_server_metrics_gate(
                runner._create_final_stats()
            )
            assert runner._was_cancelled
            pub.wait_for_warmup_boundary_ready.assert_awaited_once()
        finally:
            Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = original_flush
            Environment.SERVER_METRICS.SCRAPE_TIMEOUT = original_scrape
            Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT = original_override

    async def test_warmup_skips_boundary_wait_when_runtime_inactive(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """No reachable collectors: skip flush/ack (restore main exit-0 path)."""
        events: list[object] = []

        async def record_sleep(delay: float) -> None:
            events.append(("flush", delay))

        run = make_run_from_cli(
            CLIConfig(
                model_names=["test-model"],
                endpoint_type=EndpointType.CHAT,
                urls=["http://localhost:8000/v1/chat"],
            )
        )
        # Static config still enabled (Frank's repro), but runtime inactive.
        run.cfg.server_metrics.enabled = True
        pub.server_metrics_runtime_active = False
        pub.server_metrics_collector_count = 0
        runner = make_runner(
            cfg(phase=CreditPhase.WARMUP),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
            run=run,
        )
        pub.publish_phase_complete = AsyncMock()
        pub.wait_for_warmup_boundary_ready = AsyncMock(return_value=False)
        runner._lifecycle.start()
        runner._lifecycle.mark_sending_complete(timeout_triggered=False)
        runner._progress.all_credits_returned_event.set()

        original_flush = Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD
        Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = 1.25
        try:
            with patch(
                "aiperf.timing.phase.runner.asyncio.sleep",
                side_effect=record_sleep,
            ):
                await runner._wait_for_returning_complete(phase_id="phase-warmup")
        finally:
            Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = original_flush

        assert events == []
        pub.wait_for_warmup_boundary_ready.assert_not_awaited()
        pub.publish_phase_complete.assert_awaited_once()

    async def test_warmup_boundary_timeout_uses_runtime_collector_count(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """Budget uses reachable collector count, not cfg.server_metrics.urls."""
        run = make_run_from_cli(
            CLIConfig(
                model_names=["test-model"],
                endpoint_type=EndpointType.CHAT,
                urls=["http://localhost:8000/v1/chat"],
            )
        )
        run.cfg.server_metrics.enabled = True
        run.cfg.server_metrics.urls = []  # common path: endpoints from endpoint.urls
        pub.server_metrics_runtime_active = True
        pub.server_metrics_collector_count = 3
        runner = make_runner(
            cfg(phase=CreditPhase.WARMUP),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
            run=run,
        )
        original_flush = Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD
        original_scrape = Environment.SERVER_METRICS.SCRAPE_TIMEOUT
        original_override = Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT
        Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = 0.2
        Environment.SERVER_METRICS.SCRAPE_TIMEOUT = 8.0
        Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT = None
        try:
            # flush(0.2) + scrape(8) * (3 + 2) + 5 = 45.2
            assert runner._server_metrics_warmup_boundary_ready_timeout() == 45.2
        finally:
            Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = original_flush
            Environment.SERVER_METRICS.SCRAPE_TIMEOUT = original_scrape
            Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT = original_override

    async def test_warmup_boundary_timeout_env_override(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """AIPERF_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT replaces the derived budget."""
        run = make_run_from_cli(
            CLIConfig(
                model_names=["test-model"],
                endpoint_type=EndpointType.CHAT,
                urls=["http://localhost:8000/v1/chat"],
            )
        )
        run.cfg.server_metrics.enabled = True
        pub.server_metrics_runtime_active = True
        pub.server_metrics_collector_count = 10
        runner = make_runner(
            cfg(phase=CreditPhase.WARMUP),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
            run=run,
        )
        original_override = Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT
        Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT = 12.5
        try:
            assert runner._server_metrics_warmup_boundary_ready_timeout() == 12.5
        finally:
            Environment.SERVER_METRICS.WARMUP_BOUNDARY_TIMEOUT = original_override

    async def test_warmup_to_seamless_profiling_awaits_return_and_flush(
        self,
        conv_src: MagicMock,
        pub: MagicMock,
        router: MagicMock,
        conc: MagicMock,
        cancel: MagicMock,
        cb: MagicMock,
    ) -> None:
        """Warmup must not detach its return wait when the next phase is seamless."""
        run = make_run_from_cli(
            CLIConfig(
                model_names=["test-model"],
                endpoint_type=EndpointType.CHAT,
                urls=["http://localhost:8000/v1/chat"],
            )
        )
        run.cfg.server_metrics.enabled = True
        runner = make_runner(
            cfg(phase=CreditPhase.WARMUP, reqs=1, rate=100.0, grace=0.05),
            conv_src,
            pub,
            router,
            conc,
            cancel,
            cb,
            run=run,
        )
        strategy = MockStrategy()

        original_flush = Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD
        Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = 0.0
        try:
            with (
                patch.object(runner, "_create_rampers", MagicMock()),
                patch.object(runner, "_wait_for_sending_complete", AsyncMock()),
                patch.object(
                    runner, "_wait_for_returning_complete", AsyncMock()
                ) as wait_returning,
            ):
                await runner._run_strategy(
                    strategy, is_final_phase=False, seamless_to_next=True
                )
        finally:
            Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = original_flush

        wait_returning.assert_awaited_once()
        assert runner.return_wait_task is None
