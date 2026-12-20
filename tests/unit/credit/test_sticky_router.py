# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import itertools
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pytest import param

from aiperf.common.enums import ConversationBranchMode, CreditPhase
from aiperf.credit.messages import CreditReturn, FirstToken, TransportDispatched
from aiperf.credit.sticky_router import StickyCreditRouter, _StickyEntry
from aiperf.credit.structs import Credit
from tests.unit.timing.conftest import make_credit

SendFn = Callable[..., Awaitable[str]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_state", ["active", "unknown", "returned", "no_callback"]
)
async def test_transport_dispatch_only_observes_active_credit(
    benchmark_run, worker_state: str
) -> None:
    router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
    callback = AsyncMock()
    router.set_transport_dispatched_callback(callback)
    credit = make_credit(id=1, num_turns=1)
    if worker_state != "unknown":
        router._register_worker("worker-1")
        router._track_credit_sent("worker-1", credit)
    if worker_state == "returned":
        router._track_credit_returned("worker-1", credit, False, False)
    if worker_state == "no_callback":
        router._on_transport_dispatched_callback = None
    event = TransportDispatched(
        credit_id=credit.id,
        phase=credit.phase,
        phase_index=credit.phase_index,
        worker_id="worker-1",
        transport_start_wall_ns=1_000,
        clock_offset_ns=0,
        clock_offset_spread_ns=0,
    )

    await router._handle_router_message("worker-1", event)

    if worker_state == "active":
        callback.assert_awaited_once_with(event)
        assert router._workers["worker-1"].in_flight_credits == 1
    else:
        callback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("has_fatal_callback", [True, False])
async def test_transport_dispatch_observer_failure_is_fatal(
    benchmark_run, has_fatal_callback: bool
) -> None:
    router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
    error = RuntimeError("dispatch timestamp invalid")
    router.set_transport_dispatched_callback(AsyncMock(side_effect=error))
    fatal = Mock()
    router._on_fatal_error = fatal if has_fatal_callback else None
    credit = make_credit(id=1, num_turns=1)
    router._register_worker("worker-1")
    router._track_credit_sent("worker-1", credit)
    event = TransportDispatched(
        credit_id=credit.id,
        phase=credit.phase,
        phase_index=credit.phase_index,
        worker_id="worker-1",
        transport_start_wall_ns=1_000,
        clock_offset_ns=0,
        clock_offset_spread_ns=0,
    )

    if has_fatal_callback:
        await router._handle_router_message("worker-1", event)
        fatal.assert_called_once_with(error)
    else:
        with pytest.raises(RuntimeError, match="dispatch timestamp invalid"):
            await router._handle_router_message("worker-1", event)


class TestStickyCreditRouterFairLoadBalancing:
    """Test fair load balancing for first turns."""

    async def test_routes_to_least_loaded_worker(self, benchmark_run) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-1")
        router._register_worker("worker-2")
        router._register_worker("worker-3")

        router._workers["worker-1"].in_flight_credits = 5
        router._workers["worker-2"].in_flight_credits = 2
        router._workers["worker-3"].in_flight_credits = 8

        router._workers_by_load.clear()
        router._workers_by_load[5].add("worker-1")
        router._workers_by_load[2].add("worker-2")
        router._workers_by_load[8].add("worker-3")
        router._min_load = 2

        credit = make_credit(
            id=1,
            conv_id="session-1",
            turn=0,
            corr_id="test-corr-id-1",
            num_turns=3,
        )

        await router.send_credit(credit)

        router._router_client.send_to.assert_called_once()
        worker_id = router._router_client.send_to.call_args[0][0]
        assert worker_id == "worker-2"
        assert len(router._sticky_sessions) == 1
        assert list(router._sticky_sessions.values())[0].worker_id == "worker-2"

    async def test_creates_conversation_assignment(self, benchmark_run) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")

        credit = make_credit(id=1, corr_id="test-corr-id", turn=0, num_turns=3)

        await router.send_credit(credit)

        assert len(router._sticky_sessions) == 1
        assert router._sticky_sessions["test-corr-id"].worker_id == "worker-A"

    async def test_error_if_no_workers_available(self, benchmark_run) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        credit = make_credit()

        with pytest.raises(RuntimeError, match="No workers available"):
            await router.send_credit(credit)


class TestStickyCreditRouterStickyRouting:
    """Test sticky routing for subsequent turns."""

    async def test_routes_to_assigned_worker(self, benchmark_run) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")
        router._register_worker("worker-B")

        instance_id = "test-instance-123"
        router._sticky_sessions[instance_id] = _StickyEntry(worker_id="worker-A")

        credit = make_credit(
            id=2,
            conv_id="session-123",
            turn=1,
            corr_id=instance_id,
            num_turns=5,
        )

        await router.send_credit(credit)

        worker_id = router._router_client.send_to.call_args[0][0]
        assert worker_id == "worker-A"
        assert router._sticky_sessions[instance_id].worker_id == "worker-A"

    async def test_cleans_up_assignment_on_final_turn(self, benchmark_run) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")

        instance_id = "test-instance-456"
        router._sticky_sessions[instance_id] = _StickyEntry(worker_id="worker-A")

        credit = make_credit(
            id=5,
            conv_id="session-456",
            turn=4,
            corr_id=instance_id,
            num_turns=5,
        )

        await router.send_credit(credit)

        worker_id = router._router_client.send_to.call_args[0][0]
        assert worker_id == "worker-A"
        assert instance_id not in router._sticky_sessions

    async def test_fallback_to_fair_load_if_assignment_missing(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")
        router._register_worker("worker-B")

        router._workers["worker-A"].in_flight_credits = 5
        router._workers["worker-B"].in_flight_credits = 2
        router._workers_by_load.clear()
        router._workers_by_load[5].add("worker-A")
        router._workers_by_load[2].add("worker-B")
        router._min_load = 2

        credit = make_credit(
            id=10,
            conv_id="session-999",
            turn=1,
            corr_id="test-corr-id",
            num_turns=3,
        )

        await router.send_credit(credit)

        worker_id = router._router_client.send_to.call_args[0][0]
        assert worker_id == "worker-B"


class TestStickyCreditRouterLoadTracking:
    """Test worker load tracking."""

    async def test_track_credit_sent(self, benchmark_run) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-1")

        assert router._workers["worker-1"].in_flight_credits == 0

        credit = make_credit(id=1, corr_id="s1", num_turns=1)
        router._track_credit_sent("worker-1", credit)
        assert router._workers["worker-1"].in_flight_credits == 1
        assert router._workers["worker-1"].total_sent_credits == 1
        assert ("profiling", None, 1) in router._workers["worker-1"].active_credit_ids

        credit2 = make_credit(id=2, corr_id="s2", num_turns=1)
        router._track_credit_sent("worker-1", credit2)
        assert router._workers["worker-1"].in_flight_credits == 2
        assert router._workers["worker-1"].total_sent_credits == 2
        assert ("profiling", None, 2) in router._workers["worker-1"].active_credit_ids

    async def test_track_credit_returned(self, benchmark_run) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-1")

        router._workers["worker-1"].in_flight_credits = 5
        router._workers["worker-1"].active_credit_ids.add(("profiling", None, 1))
        router._workers["worker-1"].active_credit_ids.add(("profiling", None, 2))
        router._workers_by_load[0].discard("worker-1")
        router._workers_by_load[5].add("worker-1")
        router._min_load = 5

        credit = make_credit(id=1, corr_id="s1", num_turns=1)
        router._track_credit_returned(
            "worker-1", credit, cancelled=False, error_reported=False
        )
        assert router._workers["worker-1"].in_flight_credits == 4
        assert router._workers["worker-1"].total_completed_credits == 1
        assert ("profiling", None, 1) not in router._workers[
            "worker-1"
        ].active_credit_ids

        credit2 = make_credit(id=2, corr_id="s2", num_turns=1)
        router._track_credit_returned(
            "worker-1", credit2, cancelled=False, error_reported=False
        )
        assert router._workers["worker-1"].in_flight_credits == 3
        assert router._workers["worker-1"].total_completed_credits == 2
        assert ("profiling", None, 2) not in router._workers[
            "worker-1"
        ].active_credit_ids

    async def test_register_worker(self, benchmark_run) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-A")

        assert "worker-A" in router._workers
        assert router._workers["worker-A"].in_flight_credits == 0
        assert router._workers["worker-A"].total_completed_credits == 0

    async def test_unregister_worker(self, benchmark_run) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-A")
        router._unregister_worker("worker-A")

        assert "worker-A" not in router._workers


class TestStickyCreditRouterCompleteScenario:
    """Test complete routing scenario with multiple conversations."""

    async def test_five_turn_conversation(self, benchmark_run) -> None:
        """Test routing a complete 5-turn conversation."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        router._register_worker("worker-A")
        router._register_worker("worker-B")
        router._register_worker("worker-C")

        instance_id = "test-corr-id"
        num_turns = 5

        # Turn 1 (first turn, fair load)
        credit1 = make_credit(
            id=1,
            conv_id="session-test",
            turn=0,
            corr_id=instance_id,
            num_turns=num_turns,
        )

        await router.send_credit(credit1)
        worker1 = router._router_client.send_to.call_args[0][0]
        assert worker1 in ["worker-A", "worker-B", "worker-C"]

        # Turns 2-5 (sticky)
        for turn_idx in range(1, 5):
            credit = make_credit(
                id=turn_idx + 1,
                conv_id="session-test",
                turn=turn_idx,
                corr_id=instance_id,
                num_turns=num_turns,
            )
            await router.send_credit(credit)
            worker = router._router_client.send_to.call_args[0][0]
            assert worker == worker1

        # Assignment should be cleaned up after final turn
        assert instance_id not in router._sticky_sessions

    async def test_multiple_conversations_balanced(self, benchmark_run) -> None:
        """Test that multiple conversations are balanced across workers."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        for i in range(3):
            router._register_worker(f"worker-{i}")

        # Route first turns of 9 conversations (multi-turn to create sticky sessions)
        instance_ids = []
        for i in range(9):
            instance_id = f"instance-{i}"
            credit = make_credit(
                id=i,
                conv_id=f"session-{i}",
                turn=0,
                corr_id=instance_id,
                num_turns=3,  # Multi-turn so it creates sticky sessions
            )

            await router.send_credit(credit)
            instance_ids.append(instance_id)

        # Each worker should get 3 conversations (balanced)
        assert all(w.in_flight_credits == 3 for w in router._workers.values())

        # Route second turns (should be sticky)
        for i, instance_id in enumerate(instance_ids):
            expected_worker = router._sticky_sessions[instance_id].worker_id
            credit = make_credit(
                id=100 + i,
                conv_id="session-test",
                turn=1,
                corr_id=instance_id,
                num_turns=3,
            )

            await router.send_credit(credit)
            worker_id = router._router_client.send_to.call_args[0][0]
            assert worker_id == expected_worker


class TestStickyCreditRouterEdgeCases:
    """Test edge cases and error handling."""

    async def test_single_worker(self, benchmark_run) -> None:
        """Test with only one worker."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("only-worker")

        for i in range(10):
            credit = make_credit(
                id=i,
                conv_id=f"session-{i}",
                turn=0,
                corr_id=f"test-corr-id-{i}",
                num_turns=1,  # Single-turn (final) conversations
            )

            await router.send_credit(credit)
            worker_id = router._router_client.send_to.call_args[0][0]
            assert worker_id == "only-worker"

    async def test_unequal_worker_loads(self, benchmark_run) -> None:
        """Test fair load balancing with significantly unequal loads."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        router._register_worker("worker-overloaded")
        router._register_worker("worker-idle")

        router._workers["worker-overloaded"].in_flight_credits = 100
        router._workers["worker-idle"].in_flight_credits = 0

        router._workers_by_load.clear()
        router._workers_by_load[100].add("worker-overloaded")
        router._workers_by_load[0].add("worker-idle")
        router._min_load = 0

        credit = make_credit()

        await router.send_credit(credit)
        worker_id = router._router_client.send_to.call_args[0][0]
        assert worker_id == "worker-idle"

    async def test_worker_registration_idempotent(self, benchmark_run) -> None:
        """Test that re-registering worker is safe."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        router._register_worker("worker-1")
        router._workers["worker-1"].in_flight_credits = 5

        router._register_worker("worker-1")
        assert router._workers["worker-1"].in_flight_credits == 5


class TestStickyCreditRouterFirstToken:
    """Test FirstToken message handling."""

    async def test_first_token_callback_called(self, benchmark_run) -> None:
        """Test that first token callback is invoked."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        callback_received = []

        async def on_first_token(message: FirstToken) -> None:
            callback_received.append(message)

        router.set_first_token_callback(on_first_token)
        router._register_worker("worker-1")

        first_token = FirstToken(
            credit_id=42,
            phase=CreditPhase.PROFILING,
            ttft_ns=150_000_000,  # 150ms
        )

        await router._handle_router_message("worker-1", first_token)

        assert len(callback_received) == 1
        assert callback_received[0].credit_id == 42
        assert callback_received[0].phase == CreditPhase.PROFILING
        assert callback_received[0].ttft_ns == 150_000_000

    async def test_first_token_no_callback_does_not_error(self, benchmark_run) -> None:
        """Test that FirstToken without callback set doesn't cause error."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-1")

        first_token = FirstToken(
            credit_id=1,
            phase=CreditPhase.WARMUP,
            ttft_ns=100_000_000,
        )

        # Should not raise
        await router._handle_router_message("worker-1", first_token)

    async def test_first_token_warmup_phase(self, benchmark_run) -> None:
        """Test that FirstToken works for warmup phase."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        received_phases = []

        async def on_first_token(message: FirstToken) -> None:
            received_phases.append(message.phase)

        router.set_first_token_callback(on_first_token)
        router._register_worker("worker-1")

        first_token = FirstToken(
            credit_id=1,
            phase=CreditPhase.WARMUP,
            ttft_ns=50_000_000,
        )

        await router._handle_router_message("worker-1", first_token)

        assert received_phases == [CreditPhase.WARMUP]


class TestStickyCreditRouterLateJoiningWorker:
    """Test fair handling of late-joining workers (thundering herd prevention)."""

    async def test_late_joiner_gets_average_virtual_credits(
        self, benchmark_run
    ) -> None:
        """Late-joining worker should initialize with average virtual_sent_credits."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        router._register_worker("worker-1")
        router._register_worker("worker-2")

        router._workers["worker-1"].virtual_sent_credits = 50
        router._workers["worker-2"].virtual_sent_credits = 50
        router._workers["worker-1"].total_sent_credits = 50
        router._workers["worker-2"].total_sent_credits = 50

        router._workers_cache = list(router._workers.values())

        router._register_worker("worker-3")

        assert router._workers["worker-3"].virtual_sent_credits == 50
        assert router._workers["worker-3"].total_sent_credits == 0

    async def test_late_joiner_not_preferred_over_existing(self, benchmark_run) -> None:
        """Late-joining worker should not get all requests due to zero credits."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        router._register_worker("worker-1")
        router._register_worker("worker-2")

        for w in ["worker-1", "worker-2"]:
            router._workers[w].virtual_sent_credits = 100
            router._workers[w].total_sent_credits = 100
        router._workers_cache = list(router._workers.values())

        router._register_worker("worker-3")
        assert router._workers["worker-3"].virtual_sent_credits == 100

        credits_per_worker = {"worker-1": 0, "worker-2": 0, "worker-3": 0}

        for i in range(30):
            credit = make_credit(
                id=i,
                corr_id=f"session-{i}",
                num_turns=1,  # Single turn - no sticky session
            )
            await router.send_credit(credit)
            worker_id = router._router_client.send_to.call_args[0][0]
            credits_per_worker[worker_id] += 1

        assert credits_per_worker["worker-1"] == 10
        assert credits_per_worker["worker-2"] == 10
        assert credits_per_worker["worker-3"] == 10

    async def test_late_joiner_without_existing_workers(self, benchmark_run) -> None:
        """First worker to join should have virtual_sent_credits = 0."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        router._register_worker("worker-1")
        assert router._workers["worker-1"].virtual_sent_credits == 0

        router._register_worker("worker-2")
        assert router._workers["worker-2"].virtual_sent_credits == 0

    async def test_virtual_credits_vs_total_credits_semantics(
        self, benchmark_run
    ) -> None:
        """Verify virtual and total credits track independently."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        router._register_worker("worker-1")

        router._workers["worker-1"].virtual_sent_credits = 100
        router._workers["worker-1"].total_sent_credits = 100
        router._workers_cache = list(router._workers.values())

        router._register_worker("worker-2")

        assert router._workers["worker-2"].virtual_sent_credits == 100
        assert router._workers["worker-2"].total_sent_credits == 0

        credit = make_credit(id=1, corr_id="s1", num_turns=1)
        router._workers_by_load[0] = {"worker-2"}  # Force selection
        router._min_load = 0
        await router.send_credit(credit)

        assert router._workers["worker-2"].virtual_sent_credits == 101
        assert router._workers["worker-2"].total_sent_credits == 1


class TestStickyCreditRouterCancellation:
    """Test credit cancellation behavior."""

    async def test_cancel_all_credits_sends_to_workers_with_in_flight(
        self, benchmark_run
    ) -> None:
        """Test that cancel_all_credits sends to workers with in-flight credits."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        router._register_worker("worker-1")
        router._register_worker("worker-2")

        # worker-1 has 3 in-flight credits (composite keys: (phase, phase_index, credit_id))
        router._workers["worker-1"].in_flight_credits = 3
        router._workers["worker-1"].active_credit_ids = {
            ("warmup", None, 1),
            ("warmup", None, 2),
            ("warmup", None, 3),
        }
        # worker-2 has 0 in-flight credits
        router._workers["worker-2"].in_flight_credits = 0

        await router.cancel_all_credits()

        # Should only send to worker-1
        assert router._router_client.send_to.call_count == 1
        call_args = router._router_client.send_to.call_args[0]
        assert call_args[0] == "worker-1"
        assert call_args[1].credit_ids == {1, 2, 3}

    @pytest.mark.parametrize(
        "active_credit_ids, expected_wire_ids, expected_count",
        [
            param(
                {("warmup", None, 5), ("profiling", 0, 5)},
                {5},
                2,
                id="same_int_id_across_two_phases",
            ),
            param(
                {("profiling", 0, 7), ("profiling", 1, 7)},
                {7},
                2,
                id="same_int_id_across_two_phase_indexes",
            ),
            param(
                {("warmup", None, 1), ("warmup", None, 2)},
                {1, 2},
                2,
                id="distinct_ids_same_phase",
            ),
        ],
    )  # fmt: skip
    async def test_cancel_all_credits_same_id_across_phases_counts_both(
        self,
        benchmark_run,
        active_credit_ids: set[tuple[str, int | None, int]],
        expected_wire_ids: set[int],
        expected_count: int,
    ) -> None:
        """Composite keys must survive the cancel path so the count is not collapsed.

        Credit ids restart at 0 every phase, so under seamless overlap the same
        int is live in two phases at once. The wire message carries bare ids
        (``CancelCredits.credit_ids`` is ``set[int]``), so collapsing there is
        expected -- but the router's own set and reported count must stay
        composite, or cancellation silently under-reports.
        """
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-1")
        router._workers["worker-1"].in_flight_credits = len(active_credit_ids)
        router._workers["worker-1"].active_credit_ids = set(active_credit_ids)

        with patch.object(router, "info") as info:
            await router.cancel_all_credits()

        assert router._router_client.send_to.call_count == 1
        assert router._router_client.send_to.call_args[0][1].credit_ids == (
            expected_wire_ids
        )
        info.assert_called_once()
        assert f"{expected_count} in-flight credits" in info.call_args[0][0]

    async def test_cancel_all_credits_colliding_ids_across_workers_sum_correctly(
        self, benchmark_run
    ) -> None:
        """Per-worker composite sets must sum, not merge, across workers."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-1")
        router._register_worker("worker-2")

        router._workers["worker-1"].in_flight_credits = 2
        router._workers["worker-1"].active_credit_ids = {
            ("warmup", None, 3),
            ("profiling", 0, 3),
        }
        router._workers["worker-2"].in_flight_credits = 2
        router._workers["worker-2"].active_credit_ids = {
            ("warmup", None, 3),
            ("profiling", 0, 3),
        }

        with patch.object(router, "info") as info:
            await router.cancel_all_credits()

        assert router._router_client.send_to.call_count == 2
        info.assert_called_once()
        assert "4 in-flight credits across 2 workers" in info.call_args[0][0]

    async def test_cancel_all_credits_no_workers_with_in_flight(
        self, benchmark_run
    ) -> None:
        """Test cancel_all_credits when no workers have in-flight credits."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        router._register_worker("worker-1")
        router._workers["worker-1"].in_flight_credits = 0

        await router.cancel_all_credits()

        # Should not send any messages
        router._router_client.send_to.assert_not_called()

    async def test_cancel_sets_cancellation_pending_flag(self, benchmark_run) -> None:
        """Test that cancel_all_credits sets _cancellation_pending flag."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        assert router._cancellation_pending is False

        await router.cancel_all_credits()

        assert router._cancellation_pending is True

    async def test_cancellation_suppression_expires_and_is_not_latched(
        self, benchmark_run
    ) -> None:
        """Suppression is a drain window, not a permanent latch.

        Cancellation is global while begin_phase is per-phase, so under
        seamless overlap a warmup drain can cancel after profiling has already
        called begin_phase. A latched flag would then disable reconciliation,
        orphan detection and in-flight warnings for the whole remaining run.
        """
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        await router.cancel_all_credits()
        assert router._cancellation_pending is True

        # Nothing calls begin_phase again (profiling already started); the
        # window must still lapse on its own.
        router._cancellation_pending_until_ns -= int(1e12)
        assert router._cancellation_pending is False

    async def test_begin_phase_closes_cancellation_window(self, benchmark_run) -> None:
        """A new phase starting still clears suppression immediately."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        await router.cancel_all_credits()
        assert router._cancellation_pending is True

        router.begin_phase(CreditPhase.PROFILING, phase_index=None)

        assert router._cancellation_pending is False


class TestStickyCreditRouterWorkerUnregistration:
    """Test worker unregistration edge cases."""

    async def test_unregister_with_active_sessions_clears_sticky(
        self, benchmark_run
    ) -> None:
        """Test that unregistering worker clears sticky sessions."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        router._register_worker("worker-1")
        router._workers["worker-1"].active_sessions = 2
        router._workers["worker-1"].active_session_ids = {"session-1", "session-2"}
        router._sticky_sessions = {
            "session-1": _StickyEntry(worker_id="worker-1"),
            "session-2": _StickyEntry(worker_id="worker-1"),
        }

        router._unregister_worker("worker-1")

        # Sticky sessions should be cleared
        assert "session-1" not in router._sticky_sessions
        assert "session-2" not in router._sticky_sessions

    async def test_unregister_during_cancellation_suppresses_warning(
        self, benchmark_run
    ) -> None:
        """Test that unregistering with in-flight during cancellation doesn't warn."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._cancellation_pending = True

        router._register_worker("worker-1")
        router._workers["worker-1"].in_flight_credits = 5

        # Should not raise or warn excessively
        router._unregister_worker("worker-1")

        assert "worker-1" not in router._workers

    async def test_unregister_unknown_worker_is_safe(self, benchmark_run) -> None:
        """Test that unregistering unknown worker doesn't crash."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        # Should not raise
        router._unregister_worker("never-registered")


class TestStickyCreditRouterMinLoadTracking:
    """Test minimum load tracking for fair load balancing."""

    async def test_min_load_updates_after_credit_sent(self, benchmark_run) -> None:
        """Test that min_load updates correctly when credit sent."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        router._register_worker("worker-1")
        router._register_worker("worker-2")

        assert router._min_load == 0

        credit1 = make_credit(id=1, corr_id="s1", num_turns=1)
        router._track_credit_sent("worker-1", credit1)
        # worker-2 still at 0, so min_load stays 0
        assert router._min_load == 0

        credit2 = make_credit(id=2, corr_id="s2", num_turns=1)
        router._track_credit_sent("worker-2", credit2)
        # Both workers now at 1, min_load should be 1
        assert router._min_load == 1

    async def test_min_load_updates_after_credit_returned(self, benchmark_run) -> None:
        """Test that min_load updates correctly when credit returned."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        router._register_worker("worker-1")
        router._register_worker("worker-2")

        # Send credits to both workers
        credit1 = make_credit(id=1, corr_id="s1", num_turns=1)
        credit2 = make_credit(id=2, corr_id="s2", num_turns=1)
        credit3 = make_credit(id=3, corr_id="s3", num_turns=1)
        router._track_credit_sent("worker-1", credit1)
        router._track_credit_sent("worker-2", credit2)
        router._track_credit_sent("worker-1", credit3)

        # worker-1: 2 in-flight, worker-2: 1 in-flight
        assert router._min_load == 1

        # Return from worker-2, now at 0
        router._track_credit_returned(
            "worker-2", credit2, cancelled=False, error_reported=False
        )
        assert router._min_load == 0

    async def test_min_load_recalculates_after_unregister_last_at_min(
        self, benchmark_run
    ) -> None:
        """Test min_load recalculation when last worker at min is unregistered."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        router._register_worker("worker-1")
        router._register_worker("worker-2")

        router._workers["worker-1"].in_flight_credits = 5
        router._workers["worker-2"].in_flight_credits = 2

        router._workers_by_load.clear()
        router._workers_by_load[5].add("worker-1")
        router._workers_by_load[2].add("worker-2")
        router._min_load = 2

        # Unregister worker-2 (the only one at min_load)
        router._unregister_worker("worker-2")

        # min_load should be recalculated to 5
        assert router._min_load == 5


class TestStickyCreditRouterErrorTracking:
    """Test error tracking in credit returns."""

    async def test_track_credit_returned_with_error(self, benchmark_run) -> None:
        """Test that error_reported flag increments error counter."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        router._register_worker("worker-1")
        credit = make_credit(id=1, corr_id="test", num_turns=1)
        router._track_credit_sent("worker-1", credit)

        router._track_credit_returned(
            "worker-1", credit, cancelled=False, error_reported=True
        )

        assert router._workers["worker-1"].total_errors_reported == 1
        assert router._workers["worker-1"].total_completed_credits == 1

    async def test_track_credit_cancelled_with_error(self, benchmark_run) -> None:
        """Test that cancelled credit with error tracks both."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        router._register_worker("worker-1")
        credit = make_credit(id=1, corr_id="test", num_turns=1)
        router._track_credit_sent("worker-1", credit)

        router._track_credit_returned(
            "worker-1", credit, cancelled=True, error_reported=True
        )

        assert router._workers["worker-1"].total_cancelled_credits == 1
        assert router._workers["worker-1"].total_errors_reported == 1
        assert router._workers["worker-1"].total_completed_credits == 0


class TestStickyCreditRouterCreditValidation:
    """Test credit validation."""

    async def test_send_credit_with_empty_correlation_id_raises(
        self, benchmark_run
    ) -> None:
        """Test that send_credit raises if x_correlation_id is empty string."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-1")

        # Create credit with empty x_correlation_id (bypasses the "if not" check)
        # Note: Credit is a frozen msgspec Struct so we create directly
        credit = Credit(
            id=1,
            phase=CreditPhase.PROFILING,
            conversation_id="conv-1",
            x_correlation_id="",  # Empty string triggers validation
            turn_index=0,
            num_turns=1,
            issued_at_ns=0,
        )

        with pytest.raises(RuntimeError, match="x_correlation_id must be set"):
            await router.send_credit(credit)


class TestStickyCreditRouterTieBreaking:
    """Test tie-breaking behavior when multiple workers at min load."""

    async def test_prefers_worker_with_fewer_active_sessions(
        self, benchmark_run
    ) -> None:
        """Test tie-breaking prefers workers with fewer active sessions."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        router._register_worker("worker-1")
        router._register_worker("worker-2")

        # Both at same load and virtual credits, but worker-2 has more sessions
        router._workers["worker-1"].active_sessions = 1
        router._workers["worker-2"].active_sessions = 5
        router._workers["worker-1"].virtual_sent_credits = 100
        router._workers["worker-2"].virtual_sent_credits = 100
        # Make last_sent_at_ns equal to eliminate that as tie-breaker
        router._workers["worker-1"].last_sent_at_ns = 1000
        router._workers["worker-2"].last_sent_at_ns = 1000

        credit = make_credit(id=1, corr_id="test-session", num_turns=1)

        await router.send_credit(credit)

        worker_id = router._router_client.send_to.call_args[0][0]
        assert worker_id == "worker-1"

    async def test_prefers_worker_with_fewer_virtual_credits(
        self, benchmark_run
    ) -> None:
        """Test tie-breaking prefers workers with fewer virtual credits."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        router._register_worker("worker-1")
        router._register_worker("worker-2")

        # Same active sessions, but different virtual credits
        router._workers["worker-1"].active_sessions = 2
        router._workers["worker-2"].active_sessions = 2
        router._workers["worker-1"].virtual_sent_credits = 50
        router._workers["worker-2"].virtual_sent_credits = 100
        router._workers["worker-1"].last_sent_at_ns = 1000
        router._workers["worker-2"].last_sent_at_ns = 1000

        credit = make_credit(id=1, corr_id="test-session", num_turns=1)

        await router.send_credit(credit)

        worker_id = router._router_client.send_to.call_args[0][0]
        assert worker_id == "worker-1"

    async def test_prefers_worker_with_older_last_sent(self, benchmark_run) -> None:
        """Test tie-breaking prefers workers with older last_sent_at_ns."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        router._register_worker("worker-1")
        router._register_worker("worker-2")

        # Same sessions and virtual credits, but different last_sent times
        router._workers["worker-1"].active_sessions = 0
        router._workers["worker-2"].active_sessions = 0
        router._workers["worker-1"].virtual_sent_credits = 100
        router._workers["worker-2"].virtual_sent_credits = 100
        router._workers["worker-1"].last_sent_at_ns = 1000  # Earlier (preferred)
        router._workers["worker-2"].last_sent_at_ns = 2000

        credit = make_credit(id=1, corr_id="test-session", num_turns=1)

        await router.send_credit(credit)

        worker_id = router._router_client.send_to.call_args[0][0]
        assert worker_id == "worker-1"


class TestStickyCreditRouterMarkComplete:
    """Test mark_credits_complete behavior."""

    async def test_mark_complete_suppresses_orphan_warnings(
        self, benchmark_run
    ) -> None:
        """Test that mark_credits_complete suppresses orphan session warnings."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        router._register_worker("worker-1")
        router._workers["worker-1"].active_sessions = 2
        router._workers["worker-1"].active_session_ids = {"s1", "s2"}
        router._sticky_sessions = {
            "s1": _StickyEntry(worker_id="worker-1"),
            "s2": _StickyEntry(worker_id="worker-1"),
        }

        router.mark_credits_complete()

        # Should not warn when unregistering
        router._unregister_worker("worker-1")

        assert router._credits_complete is True


class TestStickyCreditRouterStickySessionReassignment:
    """Test sticky session reassignment when worker becomes unavailable."""

    async def test_reassigns_to_new_worker_if_sticky_worker_gone(
        self, benchmark_run
    ) -> None:
        """Test that sticky session is reassigned if assigned worker is gone."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        router._register_worker("worker-1")
        router._register_worker("worker-2")

        # Create sticky session to worker-1
        router._sticky_sessions["session-X"] = _StickyEntry(worker_id="worker-1")

        # Unregister worker-1
        router._unregister_worker("worker-1")

        # Now send a credit for this session - should fall back to fair load
        credit = make_credit(
            id=1,
            corr_id="session-X",
            turn=1,
            num_turns=3,
        )

        await router.send_credit(credit)

        # Should route to worker-2 (only remaining worker)
        worker_id = router._router_client.send_to.call_args[0][0]
        assert worker_id == "worker-2"

        # New sticky session should be created
        assert router._sticky_sessions["session-X"].worker_id == "worker-2"


def _make_no_request_credit(
    credit_id: int = 1, corr_id: str = "vc-corr", num_turns: int = 1
) -> Credit:
    return Credit(
        id=credit_id,
        phase=CreditPhase.PROFILING,
        conversation_id="conv-vc",
        x_correlation_id=corr_id,
        turn_index=0,
        num_turns=num_turns,
        issued_at_ns=0,
        no_request=True,
    )


class TestStickyCreditRouterNoRequestShortCircuit:
    """Virtual (no_request) orchestrator credits must never reach a worker; the
    router synthesizes the CreditReturn in-process and feeds it to the same
    return-consumer callback a real worker return would hit."""

    async def test_no_request_credit_does_not_select_worker_or_wire_send(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-1")

        captured: list[tuple[str, object]] = []

        async def on_return(worker_id: str, credit_return) -> None:
            captured.append((worker_id, credit_return))

        router.set_return_callback(on_return)

        before_in_flight = router._workers["worker-1"].in_flight_credits
        before_active = set(router._workers["worker-1"].active_credit_ids)

        credit = _make_no_request_credit(credit_id=7, corr_id="vc-1")
        await router.send_credit(credit)
        # Dispatch is decoupled via execute_async; let the scheduled task run.
        await asyncio.sleep(0)

        # (a) no worker selected, no wire send
        router._router_client.send_to.assert_not_called()
        # (b) per-worker load structures untouched
        assert router._workers["worker-1"].in_flight_credits == before_in_flight
        assert set(router._workers["worker-1"].active_credit_ids) == before_active
        assert credit.id not in router._workers["worker-1"].active_credit_ids
        # no sticky session created
        assert "vc-1" not in router._sticky_sessions

        # (c) return callback invoked with a synthesized CreditReturn
        assert len(captured) == 1
        worker_id, credit_return = captured[0]
        assert worker_id == ""
        assert credit_return.credit is credit
        assert credit_return.cancelled is False
        assert credit_return.error is None
        assert credit_return.first_token_sent is False

    async def test_no_request_credit_synthesized_with_zero_workers(
        self, benchmark_run
    ) -> None:
        """The short-circuit sits above the empty-workers check, so a no_request
        credit is synthesized even with no workers registered."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()

        captured: list[object] = []

        async def on_return(worker_id: str, credit_return) -> None:
            captured.append(credit_return)

        router.set_return_callback(on_return)

        credit = _make_no_request_credit(credit_id=9, corr_id="vc-2")
        # Must not raise "No workers available".
        await router.send_credit(credit)
        await asyncio.sleep(0)

        router._router_client.send_to.assert_not_called()
        assert len(captured) == 1
        assert captured[0].credit is credit

    async def test_normal_credit_still_goes_through_worker(self, benchmark_run) -> None:
        """Regression guard: a no_request=False credit still selects a worker,
        tracks the sent credit, and wire-sends."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-1")

        credit = make_credit(id=1, corr_id="normal-corr", num_turns=1)
        await router.send_credit(credit)

        router._router_client.send_to.assert_called_once()
        assert router._router_client.send_to.call_args[0][0] == "worker-1"
        assert router._workers["worker-1"].in_flight_credits == 1
        # Check composite key: (phase, phase_index, credit_id)
        assert ("profiling", None, 1) in router._workers["worker-1"].active_credit_ids


class TestStickyCreditRouterWorkerReadiness:
    """Tests for the worker-readiness barrier that prevents the startup race
    where the first credit is issued before any worker has registered."""

    async def test_wait_for_workers_returns_when_worker_already_present(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-1")

        # Worker already present -> the fast-path returns synchronously. timeout=0
        # also guards the fast-path itself: without it, asyncio.wait_for(..., 0)
        # would raise even though the event is set.
        await router.wait_for_workers(timeout=0)

    async def test_wait_for_workers_blocks_until_first_worker_registers(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        wait_task = asyncio.create_task(router.wait_for_workers(timeout=5.0))
        await asyncio.sleep(0)
        assert not wait_task.done(), "wait_for_workers must block when no workers"

        router._register_worker("worker-1")
        await wait_task

    async def test_wait_for_workers_raises_when_no_worker_before_timeout(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        with pytest.raises(RuntimeError, match="No workers registered"):
            await router.wait_for_workers(timeout=0)

    async def test_wait_for_workers_blocks_again_after_last_worker_leaves(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-1")
        await router.wait_for_workers(timeout=5.0)

        router._unregister_worker("worker-1")
        wait_task = asyncio.create_task(router.wait_for_workers(timeout=5.0))
        await asyncio.sleep(0)
        assert not wait_task.done(), "barrier must re-arm after last worker leaves"

        router._register_worker("worker-2")
        await wait_task


@pytest.fixture
def two_worker_router(benchmark_run) -> StickyCreditRouter:
    r = StickyCreditRouter(run=benchmark_run, service_id="test-router")
    r._router_client.send_to = AsyncMock()
    r._register_worker("worker-A")
    r._register_worker("worker-B")
    return r


@pytest.fixture
def send(two_worker_router: StickyCreditRouter) -> SendFn:
    ids = itertools.count()

    async def _send(
        x_corr: str,
        turn: int,
        num_turns: int,
        *,
        parent: str | None = None,
        mode: ConversationBranchMode | None = None,
        has_forks: bool = False,
    ) -> str:
        if mode is None:
            mode = (
                ConversationBranchMode.SPAWN if parent else ConversationBranchMode.FORK
            )
        credit = Credit(
            id=next(ids),
            phase=CreditPhase.PROFILING,
            conversation_id=f"conv-{x_corr}",
            x_correlation_id=x_corr,
            turn_index=turn,
            num_turns=num_turns,
            issued_at_ns=0,
            parent_correlation_id=parent,
            branch_mode=mode,
            has_forks=has_forks,
        )
        await two_worker_router.send_credit(credit)
        return two_worker_router._router_client.send_to.call_args.args[0]

    return _send


def _total_active(router: StickyCreditRouter) -> int:
    return sum(w.active_sessions for w in router._workers.values())


class TestStickyCreditRouterDAGChildren:
    """DAG child routing: FORK children share the parent's refcounted entry;
    SPAWN children start on the parent's worker when its entry is live and
    then pin under their own id."""

    def _child_credit(
        self, *, corr_id: str, parent_corr: str, turn: int = 0, num_turns: int = 1
    ) -> Credit:
        return Credit(
            id=999,
            phase=CreditPhase.PROFILING,
            conversation_id="child-conv",
            x_correlation_id=corr_id,
            turn_index=turn,
            num_turns=num_turns,
            issued_at_ns=0,
            parent_correlation_id=parent_corr,
        )

    async def test_child_routes_to_parent_worker(self, benchmark_run) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")
        router._register_worker("worker-B")

        # Pin root to worker-A via an initial multi-turn send.
        router._sticky_sessions["root"] = _StickyEntry(worker_id="worker-A")

        child_credit = self._child_credit(corr_id="child1", parent_corr="root")
        await router.send_credit(child_credit)

        worker_id = router._router_client.send_to.call_args[0][0]
        assert worker_id == "worker-A"

    async def test_register_child_routing_prevents_eviction_on_parent_final_turn(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")

        # Parent's first turn (non-final) creates the sticky entry.
        router._sticky_sessions["root"] = _StickyEntry(worker_id="worker-A")
        router._workers["worker-A"].active_sessions = 1
        router._workers["worker-A"].active_session_ids.add("root")

        # Orchestrator bumps refcount before dispatching a child.
        router.register_child_routing("root")
        assert router._sticky_sessions["root"].ref_count == 2

        # Parent's final turn arrives — entry must NOT be popped yet (child still outstanding).
        parent_final = make_credit(
            id=5,
            conv_id="parent-conv",
            turn=1,
            corr_id="root",
            num_turns=2,
        )
        await router.send_credit(parent_final)
        assert "root" in router._sticky_sessions
        assert router._sticky_sessions["root"].parent_final_seen is True
        assert router._sticky_sessions["root"].ref_count == 1

        # Child completes — release_child_routing drops refcount to 0, entry evicted.
        router.release_child_routing("root")
        assert "root" not in router._sticky_sessions

    async def test_child_final_turn_does_not_touch_parent_entry(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")

        router._sticky_sessions["root"] = _StickyEntry(
            worker_id="worker-A", ref_count=2
        )

        # Child's final turn arrives — must not decrement or pop parent's entry.
        child_final = self._child_credit(
            corr_id="child1", parent_corr="root", turn=0, num_turns=1
        )
        await router.send_credit(child_final)

        assert "root" in router._sticky_sessions
        assert router._sticky_sessions["root"].ref_count == 2
        assert router._sticky_sessions["root"].parent_final_seen is False

    async def test_release_without_parent_final_seen_waits_for_parent(
        self, benchmark_run
    ) -> None:
        """If children finish before the parent's final turn, the entry stays
        until the parent's final turn marks parent_final_seen."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-A")
        router._sticky_sessions["root"] = _StickyEntry(
            worker_id="worker-A", ref_count=2
        )

        router.release_child_routing("root")
        # Still alive because parent_final_seen is False.
        assert "root" in router._sticky_sessions
        assert router._sticky_sessions["root"].ref_count == 1

    async def test_send_credit_parent_final_turn_with_forks_defers_eviction(
        self, benchmark_run
    ) -> None:
        """Race fix: parent's final turn that forks must NOT evict the sticky
        entry — the orchestrator's register_child_routing
        calls fire after the credit return, so the entry must survive to be
        bumped back up. Eviction defers to release_child_routing."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")

        # Parent's one-and-only turn: turn 0, num_turns=1 (final), with forks.
        parent_credit = make_credit(
            id=1,
            conv_id="parent-conv",
            turn=0,
            corr_id="root",
            num_turns=1,
            has_forks=True,
        )
        await router.send_credit(parent_credit)

        # Entry must still exist so orchestrator.register_child_routing can find it.
        assert "root" in router._sticky_sessions
        entry = router._sticky_sessions["root"]
        assert entry.parent_final_seen is True
        assert entry.ref_count == 0
        assert entry.worker_id == "worker-A"

        # Orchestrator registers two children; refcount resurrects to 2.
        router.register_child_routing("root")
        router.register_child_routing("root")
        assert router._sticky_sessions["root"].ref_count == 2

        # First child terminates.
        router.release_child_routing("root")
        assert "root" in router._sticky_sessions
        assert router._sticky_sessions["root"].ref_count == 1

        # Last child terminates — now the entry can finally be evicted.
        router.release_child_routing("root")
        assert "root" not in router._sticky_sessions

    async def test_send_credit_parent_final_turn_without_forks_evicts_normally(
        self, benchmark_run
    ) -> None:
        """Regression guard: non-DAG parents (has_forks=False)
        still evict on their final turn as before."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")

        router._sticky_sessions["root"] = _StickyEntry(worker_id="worker-A")
        router._workers["worker-A"].active_sessions = 1
        router._workers["worker-A"].active_session_ids.add("root")

        final_turn = make_credit(
            id=2,
            conv_id="parent-conv",
            turn=1,
            corr_id="root",
            num_turns=2,
            has_forks=False,
        )
        await router.send_credit(final_turn)

        assert "root" not in router._sticky_sessions
        assert router._workers["worker-A"].active_sessions == 0

    async def test_parent_single_turn_with_forks_creates_entry(
        self, benchmark_run
    ) -> None:
        """When the parent's only turn is also its final turn and forks, the
        sticky entry must still be created — otherwise FORK children have no
        entry to find when orchestrator calls register_child_routing."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")

        parent_credit = make_credit(
            id=1,
            conv_id="parent-conv",
            turn=0,
            corr_id="root",
            num_turns=1,
            has_forks=True,
        )
        await router.send_credit(parent_credit)

        assert "root" in router._sticky_sessions
        assert router._sticky_sessions["root"].worker_id == "worker-A"

    async def test_send_credit_spawn_child_without_parent_entry_pins_own_id(
        self, two_worker_router, send
    ) -> None:
        """No parent-keyed entry is minted; the child's own entry ends with it.

        This is the rootless replay lane: ``parent_correlation_id`` names a
        root that never sends a request, so the parent entry never exists.
        """
        kid_worker = await send("kid", 0, 2, parent="root")
        assert "root" not in two_worker_router._sticky_sessions
        assert two_worker_router._sticky_sessions["kid"].worker_id == kid_worker
        assert await send("kid", 1, 2, parent="root") == kid_worker
        assert "kid" not in two_worker_router._sticky_sessions
        assert _total_active(two_worker_router) == 0

    async def test_fork_child_does_not_create_parent_entry_when_absent(
        self, benchmark_run
    ) -> None:
        """A FORK child whose parent sticky entry was already evicted must NOT
        auto-create a parent-keyed entry.

        Auto-create keyed by ``parent_correlation_id`` would mint a fresh
        ``_StickyEntry`` and bump ``active_sessions`` with no eviction path
        (final-turn eviction is keyed by the owner's own id).
        When the parent entry still exists, FORK children co-locate via the
        sticky hit path and never reach auto-create.
        """
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")
        assert router._workers["worker-A"].active_sessions == 0

        fork_child = Credit(
            id=999,
            phase=CreditPhase.PROFILING,
            conversation_id="child-conv",
            x_correlation_id="child1",
            turn_index=0,
            num_turns=2,
            issued_at_ns=0,
            parent_correlation_id="root",
            branch_mode=ConversationBranchMode.FORK,
        )
        await router.send_credit(fork_child)

        assert "root" not in router._sticky_sessions
        assert router._workers["worker-A"].active_sessions == 0
        assert router._router_client.send_to.call_args[0][0] == "worker-A"

    async def test_fork_child_colocates_when_parent_entry_exists(
        self, benchmark_run
    ) -> None:
        """Normal FORK sticky: parent entry present → child pins to parent worker."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")
        router._register_worker("worker-B")

        parent_credit = make_credit(
            id=1,
            conv_id="parent-conv",
            turn=0,
            corr_id="root",
            num_turns=2,
            has_forks=True,
        )
        await router.send_credit(parent_credit)
        assert router._sticky_sessions["root"].worker_id == "worker-A"
        parent_sessions = router._workers["worker-A"].active_sessions

        fork_child = Credit(
            id=2,
            phase=CreditPhase.PROFILING,
            conversation_id="child-conv",
            x_correlation_id="child1",
            turn_index=0,
            num_turns=2,
            issued_at_ns=0,
            parent_correlation_id="root",
            branch_mode=ConversationBranchMode.FORK,
        )
        await router.send_credit(fork_child)

        assert router._sticky_sessions["root"].worker_id == "worker-A"
        assert router._workers["worker-A"].active_sessions == parent_sessions
        assert router._router_client.send_to.call_args[0][0] == "worker-A"

    async def test_evict_unclaimed_sticky_after_parent_final_with_forks(
        self, benchmark_run
    ) -> None:
        """R3: parent final with has_forks retains sticky; when no child ever
        calls register_child_routing, evict_unclaimed_sticky must pop the
        entry and decrement active_sessions."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")

        parent_credit = make_credit(
            id=1,
            conv_id="parent-conv",
            turn=0,
            corr_id="root",
            num_turns=1,
            has_forks=True,
        )
        await router.send_credit(parent_credit)

        assert "root" in router._sticky_sessions
        entry = router._sticky_sessions["root"]
        assert entry.parent_final_seen is True
        assert entry.ref_count == 0
        assert router._workers["worker-A"].active_sessions == 1

        # Simulate all-children-failed finalize (no register_child_routing).
        router.evict_unclaimed_sticky("root")

        assert "root" not in router._sticky_sessions
        assert router._workers["worker-A"].active_sessions == 0

    async def test_evict_unclaimed_sticky_noop_when_children_hold_refs(
        self, benchmark_run
    ) -> None:
        """Must not pop while register_child_routing has outstanding refs."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-A")
        router._sticky_sessions["root"] = _StickyEntry(
            worker_id="worker-A", ref_count=1, parent_final_seen=True
        )
        router._workers["worker-A"].active_sessions = 1
        router._workers["worker-A"].active_session_ids.add("root")

        router.evict_unclaimed_sticky("root")

        assert "root" in router._sticky_sessions
        assert router._sticky_sessions["root"].ref_count == 1
        assert router._workers["worker-A"].active_sessions == 1

    async def test_evict_unclaimed_sticky_noop_before_parent_final(
        self, benchmark_run
    ) -> None:
        """Mid-session fork failure must leave sticky for remaining parent turns."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-A")
        router._sticky_sessions["root"] = _StickyEntry(
            worker_id="worker-A", ref_count=0, parent_final_seen=False
        )
        router._workers["worker-A"].active_sessions = 1
        router._workers["worker-A"].active_session_ids.add("root")

        router.evict_unclaimed_sticky("root")

        assert "root" in router._sticky_sessions
        assert router._workers["worker-A"].active_sessions == 1

    async def test_send_credit_spawn_child_parent_resumes_elsewhere_keeps_worker(
        self, two_worker_router, send
    ) -> None:
        """Join-gated root: the child's first turn dispatches before the root has
        an entry, so the child must pin under its own id and not follow the
        root once it starts on another worker. Every worker a child visits keeps
        a decoded UserSession copy until process exit."""
        kid_worker = await send("kid", 0, 4, parent="root")
        root_worker = await send("root", 5, 9)  # gated parent resumes mid-child
        assert root_worker != kid_worker
        for turn in range(1, 4):
            assert await send("kid", turn, 4, parent="root") == kid_worker
        assert "kid" not in two_worker_router._sticky_sessions

    async def test_send_credit_spawn_child_outlives_parent_keeps_parent_worker(
        self, two_worker_router, send
    ) -> None:
        """Finished root: ``has_forks`` counts FORK branches only, so the root's
        final turn pops its entry while SPAWN children are still running. The
        child must keep routing via its own entry instead of going least-loaded
        on every remaining turn."""
        parent_worker = await send("root", 0, 2)
        assert await send("kid", 0, 5, parent="root") == parent_worker
        await send("root", 1, 2)
        assert "root" not in two_worker_router._sticky_sessions
        for turn in range(1, 5):
            assert await send("kid", turn, 5, parent="root") == parent_worker
        assert _total_active(two_worker_router) == 0

    async def test_send_credit_spawn_child_worker_unregisters_repins_once(
        self, two_worker_router, send
    ) -> None:
        """Unregistering a worker drops the entries it owned. The child must take
        one least-loaded hop and mint a fresh entry there, not route
        least-loaded on every remaining turn. The final turn must then clear the
        session from the new worker's counters, or least-loaded selection keeps
        seeing a phantom session there."""
        router = two_worker_router
        router._register_worker("worker-C")
        kid_worker = await send("kid", 0, 4, parent="root")
        router._unregister_worker(kid_worker)
        assert "kid" not in router._sticky_sessions
        new_worker = await send("kid", 1, 4, parent="root")
        assert new_worker != kid_worker
        assert router._workers[new_worker].active_sessions == 1
        assert await send("kid", 2, 4, parent="root") == new_worker
        await send("kid", 3, 4, parent="root")
        assert all(w.active_sessions == 0 for w in router._workers.values())
        assert all(not w.active_session_ids for w in router._workers.values())

    async def test_send_credit_single_turn_spawn_child_with_forks_hosts_fork_children(
        self, two_worker_router, send
    ) -> None:
        """A one-turn SPAWN child that forks keeps its entry for FORK grandchildren.

        The orchestrator does not call register/release_child_routing in
        production yet, so there the entry is kept until run end.
        """
        kid_worker = await send("kid", 0, 1, parent="root", has_forks=True)
        two_worker_router.register_child_routing("kid", "gk")
        fork_worker = await send(
            "gk", 0, 2, parent="kid", mode=ConversationBranchMode.FORK
        )
        assert fork_worker == kid_worker
        two_worker_router.release_child_routing("kid")
        assert "kid" not in two_worker_router._sticky_sessions
        assert "gk" not in two_worker_router._sticky_sessions
        assert _total_active(two_worker_router) == 0

    async def test_send_credit_nested_spawn_child_colocates_with_spawn_parent(
        self, two_worker_router, send
    ) -> None:
        """A SPAWN child's own entry is what its SPAWN children follow on their
        first turn, so nested subagents co-locate like a root and its children,
        and the grandchild keeps that worker after the middle entry is popped."""
        kid_worker = await send("kid", 0, 2, parent="root")
        assert await send("gkid", 0, 2, parent="kid") == kid_worker
        await send("kid", 1, 2, parent="root")
        assert await send("gkid", 1, 2, parent="kid") == kid_worker
        assert _total_active(two_worker_router) == 0

    async def test_send_credit_single_turn_spawn_child_with_live_parent_leaves_parent_entry(
        self, two_worker_router, send
    ) -> None:
        """Final-turn release now also runs for SPAWN children, but a one-turn
        child routes via the parent's key and owns no entry. Releasing the
        routed entry instead of the child's own would unpin a still-running
        root and drop its active_sessions slot."""
        await send("root", 0, 3)
        await send("kid", 0, 1, parent="root")
        entry = two_worker_router._sticky_sessions["root"]
        assert entry.ref_count == 1
        assert entry.parent_final_seen is False
        assert _total_active(two_worker_router) == 1

    async def test_send_credit_pre_session_spawn_child_counts_one_session(
        self, two_worker_router, send
    ) -> None:
        """Pre-session SPAWN children carry no parent id, so they take the root
        path. Guards against the SPAWN-child branch also minting an entry and
        counting the session twice in active_sessions."""
        spawn = ConversationBranchMode.SPAWN
        await send("pre", 0, 3, mode=spawn)
        assert list(two_worker_router._sticky_sessions) == ["pre"]
        assert _total_active(two_worker_router) == 1
        await send("pre", 1, 3, mode=spawn)
        await send("pre", 2, 3, mode=spawn)
        assert _total_active(two_worker_router) == 0


class TestVirtualReturnFatalError:
    """A failing request-free virtual-return callback must be forwarded to the
    fatal-error sink (so the phase surfaces it) instead of being swallowed."""

    async def test_virtual_return_failure_forwarded_to_fatal_sink(
        self, benchmark_run
    ) -> None:
        from aiperf.credit.messages import CreditReturn

        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")

        async def failing_return(worker_id, credit_return):
            raise RuntimeError("intercept blew up")

        router.set_return_callback(failing_return)
        captured: list[BaseException] = []
        router.set_fatal_error_callback(captured.append)

        credit = make_credit(id=1, corr_id="c", turn=0, num_turns=1)
        await router._fire_virtual_return(
            CreditReturn(
                credit=credit, cancelled=False, error=None, first_token_sent=False
            )
        )

        assert len(captured) == 1
        assert isinstance(captured[0], RuntimeError)
        assert "intercept blew up" in str(captured[0])


class TestStickyCreditRouterFinalTurnAccounting:
    """Final-turn eviction must credit the worker that held the session."""

    async def test_final_turn_decrements_the_pinned_worker_not_the_new_one(
        self, benchmark_run
    ) -> None:
        """A re-routed final turn drove the *new* worker's counter negative.

        The eviction block decremented ``self._workers[worker_id]`` -- the
        freshly-selected worker -- rather than the worker the sticky entry was
        actually counted against. active_sessions is the first element of the
        tie-break key, so a worker pushed to -1 wins every subsequent tie for
        the rest of the run.
        """
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-1")
        router._register_worker("worker-2")

        # The session is pinned to worker-1 and counted there. Routing keys are
        # correlation ids, not conversation ids.
        entry = _StickyEntry(worker_id="worker-1")
        router._sticky_sessions["corr-9"] = entry
        router._workers["worker-1"].active_sessions = 1
        router._workers["worker-1"].active_session_ids.add("corr-9")

        # worker-1 dies, so the final turn re-routes to worker-2.
        router._unregister_worker("worker-1")
        router._sticky_sessions["corr-9"] = entry

        credit = make_credit(
            id=9,
            conv_id="session-1",
            turn=2,
            corr_id="corr-9",
            num_turns=3,
        )
        await router.send_credit(credit)

        assert router._router_client.send_to.call_args[0][0] == "worker-2"
        assert router._workers["worker-2"].active_sessions == 0
        assert "corr-9" not in router._sticky_sessions


class TestStickyRoutingAtDagDepth:
    """DAG grandchildren must co-locate with the session's worker.

    A credit looks its entry up by parent_correlation_id, but only the
    session root ever owns an entry -- a depth-1 child shares the root's. So a
    depth-2 grandchild, whose parent id is that depth-1 child, found nothing,
    logged a warning, and fell through to least-loaded routing, losing exactly
    the prefix-cache locality the refcount machinery exists to preserve.
    """

    async def test_grandchild_routes_to_the_session_worker(self, benchmark_run) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-1")
        router._register_worker("worker-2")

        # Root session pinned to worker-2 (the least loaded at the time).
        router._sticky_sessions["root"] = _StickyEntry(worker_id="worker-2")
        router._workers["worker-2"].active_sessions = 1
        router._workers["worker-2"].active_session_ids.add("root")

        # Depth-1 child registers against the root and aliases its own id.
        router.register_child_routing("root", "child-1")

        # Depth-2 grandchild's parent is child-1, not root.
        credit = make_credit(
            id=5,
            conv_id="session-1",
            turn=0,
            corr_id="grandchild-1",
            num_turns=1,
            parent_correlation_id="child-1",
        )
        await router.send_credit(credit)

        assert router._router_client.send_to.call_args[0][0] == "worker-2"

    async def test_aliases_are_dropped_with_the_entry(self, benchmark_run) -> None:
        """Leaving aliases behind would route to a worker that no longer owns
        the session and grow the dict for the life of the run."""
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-1")

        entry = _StickyEntry(worker_id="worker-1")
        router._sticky_sessions["root"] = entry
        router._workers["worker-1"].active_sessions = 1
        router._workers["worker-1"].active_session_ids.add("root")

        router.register_child_routing("root", "child-1")
        assert router._sticky_sessions["child-1"] is entry

        entry.parent_final_seen = True
        entry.ref_count = 1
        router.release_child_routing("root")

        assert "root" not in router._sticky_sessions
        assert "child-1" not in router._sticky_sessions

    async def test_eviction_through_an_alias_still_frees_the_root(
        self, benchmark_run
    ) -> None:
        """Eviction is driven by whichever key the caller holds.

        For a DAG descendant that key is an alias, not the key the entry is
        filed under. Popping the alias alone left the root name pointing at a
        dead entry and left the root id in the worker's active_session_ids
        while active_sessions was decremented -- a permanent desync biasing the
        active_sessions-first tie-break for the rest of the run.
        """
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-1")

        entry = _StickyEntry(worker_id="worker-1", root_key="root")
        router._sticky_sessions["root"] = entry
        router._workers["worker-1"].active_sessions = 1
        router._workers["worker-1"].active_session_ids.add("root")

        router.register_child_routing("root", "child-1")
        entry.parent_final_seen = True
        entry.ref_count = 1

        # The caller holds the child's id, not the root's.
        router.release_child_routing("child-1")

        assert "root" not in router._sticky_sessions
        assert "child-1" not in router._sticky_sessions
        assert router._workers["worker-1"].active_sessions == 0
        assert router._workers["worker-1"].active_session_ids == set()


class TestStickyCreditRouterEndedOnTruncation:
    """A conversation ended early on truncation never sends its final turn, so
    the return itself must release the sticky entry."""

    async def _send_first_turn(self, router: StickyCreditRouter) -> Credit:
        credit = make_credit(id=1, conv_id="s", turn=0, corr_id="corr-t", num_turns=3)
        await router.send_credit(credit)
        return credit

    async def test_handle_router_message_ended_on_truncation_releases_sticky(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")
        credit = await self._send_first_turn(router)
        assert router._workers["worker-A"].active_sessions == 1

        await router._handle_router_message(
            "worker-A", CreditReturn(credit=credit, ended_on_truncation=True)
        )

        assert "corr-t" not in router._sticky_sessions
        assert router._workers["worker-A"].active_sessions == 0
        assert "corr-t" not in router._workers["worker-A"].active_session_ids

    async def test_handle_router_message_context_overflow_releases_sticky(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")
        credit = await self._send_first_turn(router)

        await router._handle_router_message(
            "worker-A",
            CreditReturn(
                credit=credit,
                error="This model's maximum context length is 160 tokens.",
            ),
        )

        assert "corr-t" not in router._sticky_sessions
        assert router._workers["worker-A"].active_sessions == 0

    async def test_handle_router_message_other_error_keeps_sticky(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")
        credit = await self._send_first_turn(router)

        await router._handle_router_message(
            "worker-A", CreditReturn(credit=credit, error="Internal Server Error")
        )

        assert router._sticky_sessions["corr-t"].worker_id == "worker-A"

    async def test_handle_router_message_plain_return_keeps_sticky(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")
        credit = await self._send_first_turn(router)

        await router._handle_router_message("worker-A", CreditReturn(credit=credit))

        assert router._sticky_sessions["corr-t"].worker_id == "worker-A"
        assert router._workers["worker-A"].active_sessions == 1

    async def test_handle_router_message_cancelled_return_keeps_sticky(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._router_client.send_to = AsyncMock()
        router._register_worker("worker-A")
        credit = await self._send_first_turn(router)

        await router._handle_router_message(
            "worker-A",
            CreditReturn(credit=credit, cancelled=True, ended_on_truncation=True),
        )

        assert "corr-t" in router._sticky_sessions

    async def test_handle_router_message_ended_without_sticky_entry_is_noop(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._register_worker("worker-A")
        credit = make_credit(id=1, conv_id="s", turn=0, corr_id="corr-t", num_turns=3)

        await router._handle_router_message(
            "worker-A", CreditReturn(credit=credit, ended_on_truncation=True)
        )

        assert router._sticky_sessions == {}
        assert router._workers["worker-A"].active_sessions == 0

    async def test_release_sticky_for_early_end_owner_worker_gone_pops_entry(
        self, benchmark_run
    ) -> None:
        router = StickyCreditRouter(run=benchmark_run, service_id="test-router")
        router._sticky_sessions["corr-t"] = _StickyEntry(
            worker_id="worker-gone", root_key="corr-t"
        )
        credit = make_credit(id=1, conv_id="s", turn=0, corr_id="corr-t", num_turns=3)

        router._release_sticky_for_early_end(credit)

        assert "corr-t" not in router._sticky_sessions


_OVERFLOW_ERROR = "This model's maximum context length is 160 tokens."


def _child_credit(
    x_corr: str, *, credit_id: int, mode: ConversationBranchMode
) -> Credit:
    return Credit(
        id=credit_id,
        phase=CreditPhase.PROFILING,
        conversation_id=f"conv-{x_corr}",
        x_correlation_id=x_corr,
        turn_index=0,
        num_turns=4,
        issued_at_ns=0,
        agent_depth=1,
        parent_correlation_id="root",
        root_correlation_id="root",
        branch_mode=mode,
    )


class TestStickyCreditRouterChildContextOverflow:
    """A DAG child stopped by a context overflow never sends its final turn."""

    async def test_handle_router_message_spawn_child_overflow_releases_own_entry(
        self, two_worker_router: StickyCreditRouter, send: SendFn
    ) -> None:
        router = two_worker_router
        await send("root", 0, 3)
        kid = _child_credit("kid", credit_id=100, mode=ConversationBranchMode.SPAWN)
        await router.send_credit(kid)
        kid_worker = router._router_client.send_to.call_args.args[0]
        assert "kid" in router._sticky_sessions

        await router._handle_router_message(
            kid_worker, CreditReturn(credit=kid, error=_OVERFLOW_ERROR)
        )

        assert "kid" not in router._sticky_sessions
        assert "root" in router._sticky_sessions
        assert _total_active(router) == 1

    async def test_handle_router_message_fork_child_overflow_keeps_parent_entry(
        self, two_worker_router: StickyCreditRouter, send: SendFn
    ) -> None:
        router = two_worker_router
        await send("root", 0, 3)
        entry = router._sticky_sessions["root"]
        router.register_child_routing("root", "fk")
        fk = _child_credit("fk", credit_id=100, mode=ConversationBranchMode.FORK)
        await router.send_credit(fk)
        fk_worker = router._router_client.send_to.call_args.args[0]

        await router._handle_router_message(
            fk_worker, CreditReturn(credit=fk, error=_OVERFLOW_ERROR)
        )

        assert router._sticky_sessions["root"] is entry
        assert entry.ref_count == 2
        assert not entry.parent_final_seen
