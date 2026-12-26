# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for CreditIssuer.

Tests credit issuance with concurrency control and stop condition checking.
"""

import asyncio
import time
from collections.abc import Callable
from unittest.mock import AsyncMock, MagicMock

import pytest
from msgspec.structs import replace as struct_replace
from pytest import param

from aiperf.common.enums import CreditPhase
from aiperf.common.monotonic_clock import MonotonicClock
from aiperf.credit.dispatch import ChildDispatchResult, TurnAdmission
from aiperf.credit.issuer import CreditIssuer
from aiperf.credit.structs import TurnToSend
from aiperf.timing.branch_orchestrator import PendingBranchJoin
from aiperf.timing.concurrency import ConcurrencyManager
from aiperf.timing.phase.lifecycle import PhaseLifecycle
from aiperf.timing.session_tree import SessionTreeRegistry

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def mock_stop_checker():
    """Mock stop condition checker that allows all by default."""
    mock = MagicMock()
    mock.can_send_any_turn = MagicMock(return_value=True)
    mock.can_start_new_session = MagicMock(return_value=True)
    return mock


@pytest.fixture
def mock_progress():
    """Mock progress tracker."""
    mock = MagicMock()
    mock.increment_sent = MagicMock(return_value=(1, False))  # (credit_index, is_final)
    mock.freeze_sent_counts = MagicMock()
    mock.all_credits_sent_event = asyncio.Event()
    return mock


@pytest.fixture
def mock_concurrency():
    """Mock concurrency manager."""
    mock = MagicMock()
    mock.acquire_session_slot = AsyncMock(return_value=True)
    mock.acquire_prefill_slot = AsyncMock(return_value=True)
    mock.acquire_request_slot = AsyncMock(return_value=True)
    mock.try_acquire_session_slot = MagicMock(return_value=True)
    mock.try_acquire_prefill_slot = MagicMock(return_value=True)
    mock.try_acquire_request_slot = MagicMock(return_value=True)
    mock.release_session_slot = MagicMock()
    return mock


@pytest.fixture
def mock_router():
    """Mock credit router."""
    mock = MagicMock()
    mock.send_credit = AsyncMock()
    return mock


@pytest.fixture
def mock_cancellation():
    """Mock cancellation policy."""
    mock = MagicMock()
    mock.next_cancellation_delay_ns = MagicMock(return_value=None)
    return mock


@pytest.fixture
def mock_lifecycle():
    """Mock phase lifecycle."""
    mock = MagicMock()
    mock.time_left_in_seconds = MagicMock(return_value=None)
    mock.was_cancelled = False
    mock.phase_start_ns = 0
    # CreditIssuer uses these to calculate issued_at_ns timestamps
    mock._clock = MonotonicClock()
    mock.started_at_ns = mock._clock.wall_anchor_ns
    mock.started_at_perf_ns = mock._clock.perf_anchor_ns
    # Real clock-frame math, so issued_at_ns stays a comparable int.
    mock.now_ns = MagicMock(side_effect=lambda: PhaseLifecycle.now_ns(mock))
    return mock


@pytest.fixture
def credit_issuer(
    mock_stop_checker,
    mock_progress,
    mock_concurrency,
    mock_router,
    mock_cancellation,
    mock_lifecycle,
):
    """Create CreditIssuer with all mocked dependencies."""
    return CreditIssuer(
        phase=CreditPhase.PROFILING,
        stop_checker=mock_stop_checker,
        progress=mock_progress,
        concurrency_manager=mock_concurrency,
        credit_router=mock_router,
        cancellation_policy=mock_cancellation,
        lifecycle=mock_lifecycle,
    )


def make_turn(
    conversation_id: str = "conv1",
    turn_index: int = 0,
    num_turns: int = 1,
    cache_bust_marker: str | None = None,
    cache_bust_target=None,
) -> TurnToSend:
    """Create a TurnToSend for testing."""

    kwargs: dict = dict(
        conversation_id=conversation_id,
        x_correlation_id=f"corr-{conversation_id}",
        turn_index=turn_index,
        num_turns=num_turns,
    )
    if cache_bust_marker is not None:
        kwargs["cache_bust_marker"] = cache_bust_marker
    if cache_bust_target is not None:
        kwargs["cache_bust_target"] = cache_bust_target
    return TurnToSend(**kwargs)


# =============================================================================
# Test: Basic Credit Issuance
# =============================================================================


class TestBasicCreditIssuance:
    """Tests for basic credit issuance flow."""

    @pytest.mark.parametrize(
        "error",
        [
            param(RuntimeError("send failed"), id="send_error"),
            param(asyncio.CancelledError(), id="cancelled"),
        ],
    )  # fmt: skip
    async def test_issue_credit_send_failure_unregisters_credit(
        self, credit_issuer, mock_router, error: BaseException
    ) -> None:
        gate = credit_issuer.replay_gate
        gate.register_credit = MagicMock()
        gate.unregister_credit = MagicMock()
        gate.observe_issued = AsyncMock()
        mock_router.send_credit.side_effect = error

        with pytest.raises(type(error)):
            await credit_issuer.issue_credit(make_turn())

        credit = mock_router.send_credit.call_args.kwargs["credit"]
        gate.register_credit.assert_called_once_with(credit)
        gate.unregister_credit.assert_called_once_with(credit)
        gate.observe_issued.assert_not_awaited()

    async def test_issue_credit_ordinary_send_error_releases_request_and_prefill(
        self, credit_issuer, mock_concurrency, mock_router
    ) -> None:
        mock_router.send_credit.side_effect = RuntimeError("send failed")

        with pytest.raises(RuntimeError, match="send failed"):
            await credit_issuer.issue_credit(make_turn(turn_index=0, num_turns=2))

        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_session_slot.assert_not_called()

    async def test_issue_credit_ordinary_send_error_skips_request_slot_for_no_request(
        self, credit_issuer, mock_concurrency, mock_router
    ) -> None:
        mock_router.send_credit.side_effect = RuntimeError("send failed")
        turn = struct_replace(make_turn(turn_index=1, num_turns=2), no_request=True)

        with pytest.raises(RuntimeError, match="send failed"):
            await credit_issuer.issue_credit(turn)

        mock_concurrency.release_request_slot.assert_not_called()
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )

    async def test_issue_credit_cancelled_send_releases_request_and_prefill_once(
        self, credit_issuer, mock_concurrency, mock_router
    ) -> None:
        mock_router.send_credit.side_effect = asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await credit_issuer.issue_credit(make_turn(turn_index=1, num_turns=2))

        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_session_slot.assert_not_called()

    async def test_finite_issue_rejects_capped_final_credit(
        self, credit_issuer, mock_progress
    ) -> None:
        credit_issuer._finite_replay = True
        mock_progress.increment_sent.return_value = (1, True)

        with pytest.raises(RuntimeError, match="cannot issue a capped final credit"):
            await credit_issuer.issue_credit(make_turn())

        mock_progress.freeze_sent_counts.assert_not_called()
        assert not mock_progress.all_credits_sent_event.is_set()

    async def test_issue_credit_first_turn_acquires_both_slots(
        self, credit_issuer, mock_concurrency, mock_router
    ):
        """First turn should acquire session slot AND prefill slot."""
        turn = make_turn(turn_index=0, num_turns=3)

        result = await credit_issuer.issue_credit(turn)

        assert result is True
        mock_concurrency.acquire_session_slot.assert_called_once()
        mock_concurrency.acquire_prefill_slot.assert_called_once()
        mock_router.send_credit.assert_called_once()

    async def test_issue_credit_subsequent_turn_acquires_only_prefill(
        self, credit_issuer, mock_concurrency, mock_router
    ):
        """Subsequent turns should only acquire prefill slot, not session slot."""
        turn = make_turn(turn_index=1, num_turns=3)  # Not first turn

        result = await credit_issuer.issue_credit(turn)

        assert result is True
        mock_concurrency.acquire_session_slot.assert_not_called()
        mock_concurrency.acquire_prefill_slot.assert_called_once()
        mock_router.send_credit.assert_called_once()

    async def test_issue_credit_creates_correct_credit_struct(
        self, credit_issuer, mock_router, mock_progress
    ):
        """Credit struct should have correct fields from turn."""
        mock_progress.increment_sent.return_value = (42, False)  # credit_index=42
        turn = make_turn(conversation_id="test-conv", turn_index=1, num_turns=5)

        await credit_issuer.issue_credit(turn)

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.id == 42
        assert sent_credit.phase == CreditPhase.PROFILING
        assert sent_credit.conversation_id == "test-conv"
        assert sent_credit.x_correlation_id == "corr-test-conv"
        assert sent_credit.turn_index == 1
        assert sent_credit.num_turns == 5
        assert sent_credit.issued_at_ns > 0

    async def test_issue_credit_propagates_max_tokens_override(
        self, credit_issuer, mock_router
    ):
        turn = make_turn()
        turn = TurnToSend(
            conversation_id=turn.conversation_id,
            x_correlation_id=turn.x_correlation_id,
            turn_index=turn.turn_index,
            num_turns=turn.num_turns,
            max_tokens_override=1,
        )

        await credit_issuer.issue_credit(turn)

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.max_tokens_override == 1

    async def test_runtime_max_tokens_override_covers_undecorated_turns(
        self, credit_issuer, mock_router
    ):
        credit_issuer.set_max_tokens_override(1)

        await credit_issuer.issue_credit(make_turn())

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.max_tokens_override == 1

    async def test_issue_credit_propagates_no_request_true(
        self, credit_issuer, mock_router
    ):
        """no_request on the turn should flow into the issued Credit."""
        turn = TurnToSend(
            conversation_id="conv1",
            x_correlation_id="corr-conv1",
            turn_index=0,
            num_turns=1,
            no_request=True,
        )

        await credit_issuer.issue_credit(turn)

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.no_request is True

    async def test_issue_credit_no_request_defaults_false(
        self, credit_issuer, mock_router
    ):
        """A normal turn yields a Credit with no_request False."""
        await credit_issuer.issue_credit(make_turn())

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.no_request is False

    async def test_issue_credit_returns_true_when_more_credits_can_be_sent(
        self, credit_issuer, mock_progress
    ):
        """Should return True when not the final credit."""
        mock_progress.increment_sent.return_value = (1, False)  # Not final
        turn = make_turn()

        result = await credit_issuer.issue_credit(turn)

        assert result is True

    async def test_issue_credit_returns_false_when_final_credit(
        self, credit_issuer, mock_progress
    ):
        """Should return False when this is the final credit."""
        mock_progress.increment_sent.return_value = (10, True)  # Final credit
        turn = make_turn()

        result = await credit_issuer.issue_credit(turn)

        assert result is False

    async def test_turn_admission_refusal_releases_acquired_slots(
        self, credit_issuer, mock_concurrency, mock_progress, mock_router
    ):
        """A quota refusal happens after acquisition and must release both slots."""
        credit_issuer.set_turn_admission(lambda _turn: False)

        result = await credit_issuer.issue_credit(make_turn())

        assert result is False
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_session_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_progress.increment_sent.assert_not_called()
        mock_router.send_credit.assert_not_called()

    async def test_turn_admission_defer_degrades_to_false_on_blocking_path(
        self, credit_issuer, mock_concurrency, mock_progress, mock_router
    ):
        """DEFER on the blocking issue_credit() path must degrade to False,
        not raise or hang - the caller (e.g. AgenticReplayStrategy) is
        responsible for tracking its own retry state before returning DEFER."""
        credit_issuer.set_turn_admission(lambda _turn: TurnAdmission.DEFER)

        result = await credit_issuer.issue_credit(make_turn())

        assert result is False
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_session_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_progress.increment_sent.assert_not_called()
        mock_router.send_credit.assert_not_called()

    async def test_child_turn_admission_refusal_releases_prefill_slot(
        self, credit_issuer, mock_concurrency, mock_progress, mock_router
    ):
        """DAG children share the same quota gate without owning a session slot."""
        credit_issuer.set_turn_admission(lambda _turn: False)
        child = TurnToSend(
            conversation_id="child",
            x_correlation_id="child-corr",
            turn_index=0,
            num_turns=1,
            agent_depth=1,
            parent_correlation_id="parent-corr",
            root_correlation_id="root-corr",
        )

        result = await credit_issuer.dispatch_child_turn(child)

        assert result is ChildDispatchResult.REJECTED
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_session_slot.assert_not_called()
        mock_progress.increment_sent.assert_not_called()
        mock_router.send_credit.assert_not_called()

    async def test_child_turn_phase_deferral_preserves_distinct_result(
        self, credit_issuer, mock_concurrency, mock_progress, mock_router
    ):
        """A handoff deferral is not collapsed into a terminal child rejection."""
        credit_issuer.set_turn_admission(lambda _turn: TurnAdmission.DEFER)
        child = TurnToSend(
            conversation_id="child",
            x_correlation_id="child-corr",
            turn_index=0,
            num_turns=1,
            agent_depth=1,
            parent_correlation_id="parent-corr",
            root_correlation_id="root-corr",
        )

        result = await credit_issuer.dispatch_child_turn(child)

        assert result is ChildDispatchResult.DEFERRED
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_session_slot.assert_not_called()
        mock_progress.increment_sent.assert_not_called()
        mock_router.send_credit.assert_not_called()


# =============================================================================
# Test: Slot Acquisition Failures
# =============================================================================


class TestSlotAcquisitionFailures:
    """Tests for when slot acquisition fails."""

    async def test_first_turn_returns_false_when_session_slot_fails(
        self, credit_issuer, mock_concurrency, mock_router
    ):
        """First turn should return False if session slot acquisition fails."""
        mock_concurrency.acquire_session_slot.return_value = False
        turn = make_turn(turn_index=0)

        result = await credit_issuer.issue_credit(turn)

        assert result is False
        mock_concurrency.acquire_prefill_slot.assert_not_called()
        mock_router.send_credit.assert_not_called()

    async def test_first_turn_releases_session_slot_when_prefill_fails(
        self, credit_issuer, mock_concurrency, mock_router, monkeypatch
    ):
        """First turn should release session slot if prefill acquisition fails."""
        mock_concurrency.acquire_session_slot.return_value = True
        mock_concurrency.acquire_prefill_slot.return_value = False
        open_tree = MagicMock()
        monkeypatch.setattr(credit_issuer, "_open_session_tree", open_tree)
        turn = make_turn(turn_index=0)

        result = await credit_issuer.issue_credit(turn)

        assert result is False
        open_tree.assert_not_called()
        mock_concurrency.release_session_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_router.send_credit.assert_not_called()

    async def test_subsequent_turn_returns_false_when_prefill_fails(
        self, credit_issuer, mock_concurrency, mock_router
    ):
        """Subsequent turn should return False if prefill acquisition fails."""
        mock_concurrency.acquire_prefill_slot.return_value = False
        turn = make_turn(turn_index=1)  # Not first turn

        result = await credit_issuer.issue_credit(turn)

        assert result is False
        mock_concurrency.acquire_session_slot.assert_not_called()
        mock_concurrency.release_session_slot.assert_not_called()
        mock_router.send_credit.assert_not_called()

    async def test_issue_credit_prefill_fail_does_not_open_tree_or_double_release(
        self,
        mock_stop_checker,
        mock_progress,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ):
        """R2: session acquired + prefill fails must not register a tree.

        Before the fix, open_tree ran before prefill; failure released the
        session slot while leaving the tree registered, so phase teardown
        release_all released again (concurrency overshoot).
        """
        concurrency = _PrefillFailConcurrency()
        registry = SessionTreeRegistry(concurrency)
        issuer = CreditIssuer(
            phase=CreditPhase.PROFILING,
            stop_checker=mock_stop_checker,
            progress=mock_progress,
            concurrency_manager=concurrency,
            credit_router=mock_router,
            cancellation_policy=mock_cancellation,
            lifecycle=mock_lifecycle,
            session_tree_registry=registry,
            session_tree_registry_enabled=True,
        )
        turn = make_turn(conversation_id="conv1", turn_index=0)

        result = await issuer.issue_credit(turn)

        assert result is False
        assert registry.open_count(CreditPhase.PROFILING) == 0
        assert not registry.has_tree(turn.effective_root_correlation_id)
        assert concurrency.session_releases == 1
        assert concurrency.request_releases == 1
        assert registry.release_all(CreditPhase.PROFILING) == 0
        assert concurrency.session_releases == 1
        mock_router.send_credit.assert_not_called()

    async def test_try_issue_credit_prefill_fail_does_not_open_tree_or_double_release(
        self,
        mock_stop_checker,
        mock_progress,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ):
        """R2: try_issue_credit same contract — no open_tree on prefill fail."""
        concurrency = _PrefillFailConcurrency()
        registry = SessionTreeRegistry(concurrency)
        issuer = CreditIssuer(
            phase=CreditPhase.PROFILING,
            stop_checker=mock_stop_checker,
            progress=mock_progress,
            concurrency_manager=concurrency,
            credit_router=mock_router,
            cancellation_policy=mock_cancellation,
            lifecycle=mock_lifecycle,
            session_tree_registry=registry,
            session_tree_registry_enabled=True,
        )
        turn = make_turn(conversation_id="conv1", turn_index=0)

        result = await issuer.try_issue_credit(turn)

        assert result is None
        assert registry.open_count(CreditPhase.PROFILING) == 0
        assert not registry.has_tree(turn.effective_root_correlation_id)
        assert concurrency.session_releases == 1
        assert concurrency.request_releases == 1
        assert registry.release_all(CreditPhase.PROFILING) == 0
        assert concurrency.session_releases == 1
        mock_router.send_credit.assert_not_called()


def _join_pending(*, no_request: bool) -> PendingBranchJoin:
    return PendingBranchJoin(
        parent_x_correlation_id="corr-spine",
        parent_conversation_id="spine",
        parent_num_turns=3,
        gated_turn_index=1,
        parent_no_request_on_gated_turn=no_request,
    )


class TestRequestSlotRollback:
    """The request slot is taken per wire request and rolled back with the other
    slots when a later gate refuses or cancels the turn."""

    async def test_issue_credit_prefill_failure_releases_request_slot(
        self, credit_issuer, mock_concurrency, mock_router
    ):
        mock_concurrency.acquire_prefill_slot.return_value = False

        result = await credit_issuer.issue_credit(make_turn(turn_index=1))

        assert result is False
        mock_concurrency.acquire_request_slot.assert_awaited_once()
        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_router.send_credit.assert_not_called()

    async def test_try_issue_credit_prefill_failure_releases_request_slot(
        self, credit_issuer, mock_concurrency, mock_router
    ):
        mock_concurrency.try_acquire_prefill_slot.return_value = False

        result = await credit_issuer.try_issue_credit(make_turn(turn_index=1))

        assert result is None
        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_router.send_credit.assert_not_called()

    async def test_issue_credit_request_refusal_rolls_back_session_slot(
        self, credit_issuer, mock_concurrency, mock_router
    ):
        mock_concurrency.acquire_request_slot.return_value = False

        result = await credit_issuer.issue_credit(make_turn(turn_index=0))

        assert result is False
        mock_concurrency.release_session_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.acquire_prefill_slot.assert_not_called()
        mock_concurrency.release_request_slot.assert_not_called()
        mock_router.send_credit.assert_not_called()

    async def test_issue_credit_no_request_turn_takes_no_request_slot(
        self, credit_issuer, mock_concurrency
    ):
        await credit_issuer.issue_credit(
            struct_replace(make_turn(turn_index=1), no_request=True)
        )

        mock_concurrency.acquire_request_slot.assert_not_called()
        mock_concurrency.acquire_prefill_slot.assert_awaited_once()

    async def test_issue_credit_cancelled_during_prefill_wait_releases_held_slots(
        self, credit_issuer, mock_concurrency
    ):
        mock_concurrency.acquire_prefill_slot.side_effect = asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await credit_issuer.issue_credit(make_turn(turn_index=0))

        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_session_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )

    async def test_dispatch_child_turn_prefill_failure_releases_request_slot(
        self, credit_issuer, mock_concurrency, mock_router
    ):
        mock_concurrency.acquire_prefill_slot.return_value = False
        child = struct_replace(make_turn(turn_index=1), agent_depth=1)

        result = await credit_issuer.dispatch_child_turn(child)

        assert result is ChildDispatchResult.REJECTED
        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_session_slot.assert_not_called()
        mock_router.send_credit.assert_not_called()

    async def test_dispatch_child_turn_request_refusal_skips_prefill(
        self, credit_issuer, mock_concurrency
    ):
        mock_concurrency.acquire_request_slot.return_value = False
        child = struct_replace(make_turn(turn_index=1), agent_depth=1)

        result = await credit_issuer.dispatch_child_turn(child)

        assert result is ChildDispatchResult.REJECTED
        mock_concurrency.acquire_prefill_slot.assert_not_called()
        mock_concurrency.release_request_slot.assert_not_called()

    async def test_dispatch_join_turn_prefill_failure_releases_request_slot(
        self, credit_issuer, mock_concurrency
    ):
        mock_concurrency.acquire_prefill_slot.return_value = False

        result = await credit_issuer.dispatch_join_turn(_join_pending(no_request=False))

        assert result is ChildDispatchResult.REJECTED
        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )

    async def test_dispatch_join_turn_no_request_takes_no_request_slot(
        self, credit_issuer, mock_concurrency
    ):
        await credit_issuer.dispatch_join_turn(_join_pending(no_request=True))

        mock_concurrency.acquire_request_slot.assert_not_called()


class _PrefillFailConcurrency:
    """Session + request slots succeed; prefill always fails. Counts releases."""

    def __init__(self) -> None:
        self.session_releases = 0
        self.request_releases = 0
        self.prefill_releases = 0

    async def acquire_session_slot(
        self, phase: CreditPhase, can_proceed: Callable[[], bool]
    ) -> bool:
        return True

    async def acquire_request_slot(
        self, phase: CreditPhase, can_proceed: Callable[[], bool]
    ) -> bool:
        return True

    async def acquire_prefill_slot(
        self, phase: CreditPhase, can_proceed: Callable[[], bool]
    ) -> bool:
        return False

    def try_acquire_session_slot(
        self, phase: CreditPhase, can_proceed: Callable[[], bool]
    ) -> bool:
        return True

    def try_acquire_request_slot(
        self, phase: CreditPhase, can_proceed: Callable[[], bool]
    ) -> bool:
        return True

    def try_acquire_prefill_slot(
        self, phase: CreditPhase, can_proceed: Callable[[], bool]
    ) -> bool:
        return False

    def release_session_slot(self, phase: CreditPhase) -> None:
        self.session_releases += 1

    def release_request_slot(self, phase: CreditPhase) -> None:
        self.request_releases += 1

    def release_prefill_slot(self, phase: CreditPhase) -> None:
        self.prefill_releases += 1


# =============================================================================
# Test: Stop Condition Checking
# =============================================================================


class TestStopConditionChecking:
    """Tests for stop condition integration."""

    async def test_first_turn_uses_can_start_new_session_check(
        self, credit_issuer, mock_concurrency, mock_stop_checker
    ):
        """First turn should use can_start_new_session for stop check."""
        turn = make_turn(turn_index=0)

        await credit_issuer.issue_credit(turn)

        # Verify the correct check function was passed to acquire_session_slot
        call_args = mock_concurrency.acquire_session_slot.call_args
        check_fn = call_args[0][1]  # Second positional arg is the check function
        assert check_fn == mock_stop_checker.can_start_new_session

    async def test_subsequent_turn_uses_can_send_any_turn_check(
        self, credit_issuer, mock_concurrency, mock_stop_checker
    ):
        """Subsequent turn should use can_send_any_turn for stop check."""
        turn = make_turn(turn_index=1)

        await credit_issuer.issue_credit(turn)

        # Verify the correct check function was passed to acquire_prefill_slot
        call_args = mock_concurrency.acquire_prefill_slot.call_args
        check_fn = call_args[0][1]  # Second positional arg is the check function
        assert check_fn == mock_stop_checker.can_send_any_turn

    @pytest.mark.parametrize(
        "depth,any_turn,child_turn,expected",
        [
            param(0, True, False, True, id="top_level_open"),
            param(0, False, True, False, id="top_level_sending_complete"),
            param(1, False, True, True, id="nested_after_conversation_cap"),
            param(1, True, False, False, id="nested_duration_or_request_cap"),
        ],
    )  # fmt: skip
    def test_can_dispatch_join_uses_depth_appropriate_check(
        self, credit_issuer, mock_stop_checker, depth, any_turn, child_turn, expected
    ):
        mock_stop_checker.can_send_any_turn.return_value = any_turn
        mock_stop_checker.can_send_child_turn.return_value = child_turn

        assert credit_issuer.can_dispatch_join(depth) is expected

    def test_can_dispatch_join_and_child_turn_false_after_stop_issuing(
        self, credit_issuer, mock_stop_checker
    ):
        mock_stop_checker.can_send_any_turn.return_value = True
        mock_stop_checker.can_send_child_turn.return_value = True

        credit_issuer.stop_issuing()

        assert credit_issuer.can_dispatch_join(0) is False
        assert credit_issuer.can_dispatch_join(1) is False
        assert credit_issuer.can_dispatch_child_turn() is False


# =============================================================================
# Test: Final Credit Handling
# =============================================================================


class TestFinalCreditHandling:
    """Tests for handling of final credits."""

    async def test_final_credit_freezes_sent_counts(self, credit_issuer, mock_progress):
        """Final credit should freeze sent counts."""
        mock_progress.increment_sent.return_value = (10, True)  # Final credit
        turn = make_turn()

        await credit_issuer.issue_credit(turn)

        mock_progress.freeze_sent_counts.assert_called_once()

    async def test_final_credit_sets_event(self, credit_issuer, mock_progress):
        """Final credit should set the all_credits_sent_event."""
        mock_progress.increment_sent.return_value = (10, True)  # Final credit
        turn = make_turn()

        await credit_issuer.issue_credit(turn)

        assert mock_progress.all_credits_sent_event.is_set()

    async def test_non_final_credit_does_not_freeze_or_set_event(
        self, credit_issuer, mock_progress
    ):
        """Non-final credit should not freeze counts or set event."""
        mock_progress.increment_sent.return_value = (5, False)  # Not final
        turn = make_turn()

        await credit_issuer.issue_credit(turn)

        mock_progress.freeze_sent_counts.assert_not_called()
        assert not mock_progress.all_credits_sent_event.is_set()


# Test: Sending-Complete Signals


class TestSendingCompleteSignals:
    """Tests for ``mark_sending_complete`` vs ``signal_sending_complete``.

    The accelerated cache-pressure warmup drain (``_finish_accelerated_warmup``)
    must wake the phase runner WITHOUT freezing the phase's sent counts: its
    paused DAG branches are handed off to profiling, so completion flows through
    the in-flight==0 handoff path, not the frozen-count
    ``check_all_returned_or_cancelled`` path. Freezing would snapshot
    ``_final_requests_sent`` and let the count-based completion fire prematurely
    on a phase that still has work to hand off.
    """

    def test_mark_sending_complete_sets_event_without_freezing(
        self, credit_issuer, mock_progress
    ):
        """mark_sending_complete sets the event but does NOT freeze counts."""
        credit_issuer.mark_sending_complete()

        assert mock_progress.all_credits_sent_event.is_set()
        mock_progress.freeze_sent_counts.assert_not_called()

    def test_mark_sending_complete_stops_issuing(self, credit_issuer):
        """mark_sending_complete refuses every subsequent credit."""
        credit_issuer.mark_sending_complete()

        assert credit_issuer._issuing_stopped is True

    @pytest.mark.asyncio
    async def test_dispatch_child_turn_defers_after_mark_sending_complete(
        self,
        credit_issuer: CreditIssuer,
        mock_stop_checker: MagicMock,
        mock_concurrency: MagicMock,
        mock_router: MagicMock,
    ) -> None:
        """Graceful handoff cutoff defers ready children instead of dropping them."""
        mock_stop_checker.can_send_child_turn.return_value = True
        deferred: list[TurnToSend] = []
        credit_issuer.set_handoff_deferred_callback(deferred.append)
        credit_issuer.mark_sending_complete()
        child = struct_replace(make_turn(turn_index=0), agent_depth=1)

        result = await credit_issuer.dispatch_child_turn(child)

        assert result is ChildDispatchResult.DEFERRED
        assert deferred == [child]
        mock_concurrency.acquire_request_slot.assert_not_called()
        mock_concurrency.acquire_prefill_slot.assert_not_called()
        mock_router.send_credit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dispatch_child_turn_defers_when_mark_sending_complete_during_slot_wait(
        self,
        credit_issuer: CreditIssuer,
        mock_stop_checker: MagicMock,
        mock_concurrency: MagicMock,
        mock_router: MagicMock,
    ) -> None:
        """If handoff cutoff fires while waiting for slots, release slots and defer."""
        mock_stop_checker.can_send_child_turn.return_value = True
        waiting = asyncio.Event()
        release = asyncio.Event()
        deferred: list[TurnToSend] = []
        credit_issuer.set_handoff_deferred_callback(deferred.append)

        async def wait_for_prefill(
            _phase: CreditPhase, _can_proceed: Callable[[], bool]
        ) -> bool:
            waiting.set()
            await release.wait()
            return True

        mock_concurrency.acquire_prefill_slot.side_effect = wait_for_prefill
        child = struct_replace(make_turn(turn_index=0), agent_depth=1)

        task = asyncio.create_task(credit_issuer.dispatch_child_turn(child))
        await waiting.wait()
        credit_issuer.mark_sending_complete()
        release.set()
        result = await task

        assert result is ChildDispatchResult.DEFERRED
        assert deferred == [child]
        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_router.send_credit.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cancel_after_mark",
        [
            param(True, id="cancelled_after_mark_sending_complete"),
            param(False, id="hard_stop_issuing_overrides_handoff"),
        ],
    )  # fmt: skip
    async def test_dispatch_child_turn_rejects_on_cancel_or_hard_stop(
        self,
        credit_issuer: CreditIssuer,
        mock_stop_checker: MagicMock,
        mock_lifecycle: MagicMock,
        mock_router: MagicMock,
        cancel_after_mark: bool,
    ) -> None:
        """Cancellation or hard stop_issuing still terminates child dispatch."""
        mock_stop_checker.can_send_child_turn.return_value = True
        deferred: list[TurnToSend] = []
        credit_issuer.set_handoff_deferred_callback(deferred.append)
        credit_issuer.mark_sending_complete()
        if cancel_after_mark:
            mock_lifecycle.was_cancelled = True
            mock_stop_checker.can_send_child_turn.return_value = False
        else:
            credit_issuer.stop_issuing()
        child = struct_replace(make_turn(turn_index=0), agent_depth=1)

        result = await credit_issuer.dispatch_child_turn(child)

        assert result is ChildDispatchResult.REJECTED
        assert deferred == []
        mock_router.send_credit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dispatch_child_turn_rejects_after_mark_without_callback(
        self,
        credit_issuer: CreditIssuer,
        mock_stop_checker: MagicMock,
        mock_concurrency: MagicMock,
        mock_router: MagicMock,
    ) -> None:
        """Without a handoff callback, mark_sending_complete rejects so callers roll back."""
        mock_stop_checker.can_send_child_turn.return_value = True
        credit_issuer.mark_sending_complete()
        child = struct_replace(make_turn(turn_index=0), agent_depth=1)

        result = await credit_issuer.dispatch_child_turn(child)

        assert result is ChildDispatchResult.REJECTED
        mock_concurrency.acquire_request_slot.assert_not_called()
        mock_concurrency.acquire_prefill_slot.assert_not_called()
        mock_router.send_credit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dispatch_child_turn_defers_on_request_count_cap_without_mark(
        self,
        credit_issuer: CreditIssuer,
        mock_stop_checker: MagicMock,
        mock_concurrency: MagicMock,
        mock_router: MagicMock,
    ) -> None:
        """Under warmup_requests_per_lane, hitting the request cap without cancel defers."""
        mock_stop_checker.can_send_child_turn.return_value = False
        deferred: list[TurnToSend] = []
        credit_issuer.set_handoff_deferred_callback(deferred.append)
        child = struct_replace(make_turn(turn_index=0), agent_depth=1)

        result = await credit_issuer.dispatch_child_turn(child)

        assert result is ChildDispatchResult.DEFERRED
        assert deferred == [child]
        mock_concurrency.acquire_request_slot.assert_not_called()
        mock_concurrency.acquire_prefill_slot.assert_not_called()
        mock_router.send_credit.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "slot_wait_returns",
        [
            param(False, id="held_is_none"),
            param(True, id="held_acquired_then_released"),
        ],
    )  # fmt: skip
    async def test_dispatch_child_turn_defers_on_request_count_cap_during_slot_wait(
        self,
        credit_issuer: CreditIssuer,
        mock_stop_checker: MagicMock,
        mock_concurrency: MagicMock,
        mock_router: MagicMock,
        slot_wait_returns: bool,
    ) -> None:
        """Request-count cap hitting during slot wait defers whether acquire returns True or False."""
        mock_stop_checker.can_send_child_turn.return_value = True
        waiting = asyncio.Event()
        release = asyncio.Event()
        deferred: list[TurnToSend] = []
        credit_issuer.set_handoff_deferred_callback(deferred.append)

        async def wait_for_prefill(
            _phase: CreditPhase, _can_proceed: Callable[[], bool]
        ) -> bool:
            waiting.set()
            await release.wait()
            return slot_wait_returns

        mock_concurrency.acquire_prefill_slot.side_effect = wait_for_prefill
        child = struct_replace(make_turn(turn_index=0), agent_depth=1)

        task = asyncio.create_task(credit_issuer.dispatch_child_turn(child))
        await waiting.wait()
        # Simulate RequestCountStopCondition flipping False (not cancelled).
        mock_stop_checker.can_send_child_turn.return_value = False
        release.set()
        result = await task

        assert result is ChildDispatchResult.DEFERRED
        assert deferred == [child]
        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        if slot_wait_returns:
            mock_concurrency.release_prefill_slot.assert_called_once_with(
                CreditPhase.PROFILING
            )
        else:
            mock_concurrency.release_prefill_slot.assert_not_called()
        mock_router.send_credit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dispatch_child_turn_rejects_on_cancel_without_mark(
        self,
        credit_issuer: CreditIssuer,
        mock_stop_checker: MagicMock,
        mock_lifecycle: MagicMock,
        mock_router: MagicMock,
    ) -> None:
        """Cancellation during warmup_requests_per_lane rejects instead of deferring."""
        mock_lifecycle.was_cancelled = True
        mock_stop_checker.can_send_child_turn.return_value = False
        deferred: list[TurnToSend] = []
        credit_issuer.set_handoff_deferred_callback(deferred.append)
        child = struct_replace(make_turn(turn_index=0), agent_depth=1)

        result = await credit_issuer.dispatch_child_turn(child)

        assert result is ChildDispatchResult.REJECTED
        assert deferred == []
        mock_router.send_credit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dispatch_join_turn_defers_after_mark_sending_complete(
        self,
        credit_issuer: CreditIssuer,
        mock_stop_checker: MagicMock,
        mock_concurrency: MagicMock,
        mock_router: MagicMock,
    ) -> None:
        """Graceful handoff cutoff defers ready join turns instead of rejecting."""
        mock_stop_checker.can_send_any_turn.return_value = True
        deferred: list[TurnToSend] = []
        credit_issuer.set_handoff_deferred_callback(deferred.append)
        credit_issuer.mark_sending_complete()
        pending = _join_pending(no_request=False)

        result = await credit_issuer.dispatch_join_turn(pending)

        assert result is ChildDispatchResult.DEFERRED
        assert len(deferred) == 1
        assert deferred[0].conversation_id == pending.parent_conversation_id
        assert deferred[0].x_correlation_id == pending.parent_x_correlation_id
        assert deferred[0].turn_index == pending.gated_turn_index
        mock_concurrency.acquire_request_slot.assert_not_called()
        mock_concurrency.acquire_prefill_slot.assert_not_called()
        mock_router.send_credit.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cutoff_kind,slot_wait_returns",
        [
            param("mark", True, id="mark_sending_complete_acquired"),
            param("mark", False, id="mark_sending_complete_held_none"),
            param("request_cap", True, id="request_cap_acquired"),
            param("request_cap", False, id="request_cap_held_none"),
        ],
    )  # fmt: skip
    async def test_dispatch_join_turn_defers_on_cutoff_during_slot_wait(
        self,
        credit_issuer: CreditIssuer,
        mock_stop_checker: MagicMock,
        mock_concurrency: MagicMock,
        mock_router: MagicMock,
        cutoff_kind: str,
        slot_wait_returns: bool,
    ) -> None:
        """Join turn waiting for slots defers and releases held slots on handoff cutoff."""
        mock_stop_checker.can_send_any_turn.return_value = True
        waiting = asyncio.Event()
        release = asyncio.Event()
        deferred: list[TurnToSend] = []
        credit_issuer.set_handoff_deferred_callback(deferred.append)

        async def wait_for_prefill(
            _phase: CreditPhase, _can_proceed: Callable[[], bool]
        ) -> bool:
            waiting.set()
            await release.wait()
            return slot_wait_returns

        mock_concurrency.acquire_prefill_slot.side_effect = wait_for_prefill
        pending = _join_pending(no_request=False)

        task = asyncio.create_task(credit_issuer.dispatch_join_turn(pending))
        await waiting.wait()
        if cutoff_kind == "mark":
            credit_issuer.mark_sending_complete()
        else:
            mock_stop_checker.can_send_any_turn.return_value = False
        release.set()
        result = await task

        assert result is ChildDispatchResult.DEFERRED
        assert len(deferred) == 1
        assert deferred[0].turn_index == pending.gated_turn_index
        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        if slot_wait_returns:
            mock_concurrency.release_prefill_slot.assert_called_once_with(
                CreditPhase.PROFILING
            )
        else:
            mock_concurrency.release_prefill_slot.assert_not_called()
        mock_router.send_credit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dispatch_join_turn_rejects_and_releases_slots_on_cancel_during_wait(
        self,
        credit_issuer: CreditIssuer,
        mock_stop_checker: MagicMock,
        mock_concurrency: MagicMock,
        mock_lifecycle: MagicMock,
        mock_router: MagicMock,
    ) -> None:
        """If cancelled while waiting for join slots, release held slots and reject."""
        mock_stop_checker.can_send_any_turn.return_value = True
        waiting = asyncio.Event()
        release = asyncio.Event()
        deferred: list[TurnToSend] = []
        credit_issuer.set_handoff_deferred_callback(deferred.append)

        async def wait_for_prefill(
            _phase: CreditPhase, _can_proceed: Callable[[], bool]
        ) -> bool:
            waiting.set()
            await release.wait()
            return True

        mock_concurrency.acquire_prefill_slot.side_effect = wait_for_prefill
        pending = _join_pending(no_request=False)

        task = asyncio.create_task(credit_issuer.dispatch_join_turn(pending))
        await waiting.wait()
        mock_lifecycle.was_cancelled = True
        mock_stop_checker.can_send_any_turn.return_value = False
        release.set()
        result = await task

        assert result is ChildDispatchResult.REJECTED
        assert deferred == []
        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_router.send_credit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dispatch_join_turn_rejects_without_callback_after_mark(
        self,
        credit_issuer: CreditIssuer,
        mock_stop_checker: MagicMock,
        mock_router: MagicMock,
    ) -> None:
        """Without a handoff callback, a join turn after mark_sending_complete rejects."""
        mock_stop_checker.can_send_any_turn.return_value = True
        credit_issuer.mark_sending_complete()

        result = await credit_issuer.dispatch_join_turn(_join_pending(no_request=False))

        assert result is ChildDispatchResult.REJECTED
        mock_router.send_credit.assert_not_awaited()

    def test_signal_sending_complete_freezes_and_sets_event(
        self, credit_issuer, mock_progress
    ):
        """signal_sending_complete DOES freeze counts (zero-credit hang path)."""
        credit_issuer.signal_sending_complete()

        mock_progress.freeze_sent_counts.assert_called_once()
        assert mock_progress.all_credits_sent_event.is_set()


# =============================================================================
# Test: Paced Sends
# =============================================================================


async def _settle() -> None:
    """Let a paced send task and its done callback run."""
    for _ in range(4):
        await asyncio.sleep(0)


class TestPacedSends:
    """With a send pacer the send runs in a task that waits for the pacer.

    A turn that never reaches the router must give back its prefill slot and
    tell the pacer; a credit that was handed off leaves both to its return.
    """

    @pytest.fixture
    def pace(self, credit_issuer):
        """Install a pacer that blocks until ``pace.gate`` is set."""
        gate = asyncio.Event()

        async def pacer(turn: TurnToSend) -> None:
            await gate.wait()

        on_unsent = MagicMock()
        credit_issuer.set_send_pacer(pacer, on_unsent=on_unsent)
        return MagicMock(gate=gate, on_unsent=on_unsent)

    async def test_send_waits_for_the_pacer(
        self, credit_issuer, mock_router, mock_concurrency, pace
    ) -> None:
        assert await credit_issuer.issue_credit(make_turn(turn_index=1)) is True
        await _settle()
        mock_router.send_credit.assert_not_awaited()

        pace.gate.set()
        await _settle()

        mock_router.send_credit.assert_awaited_once()
        # The credit was handed off: its return releases the slots.
        mock_concurrency.release_prefill_slot.assert_not_called()
        pace.on_unsent.assert_not_called()
        assert credit_issuer._paced_sends == {}

    @pytest.mark.parametrize("started", [False, True])
    async def test_cancelled_send_gives_its_slots_back(
        self, credit_issuer, mock_router, mock_concurrency, pace, started: bool
    ) -> None:
        turn = make_turn(turn_index=1)
        await credit_issuer.issue_credit(turn)
        if started:
            await _settle()

        assert credit_issuer.cancel_paced_sends() == 1
        # The slots are back before the cancelled task has run.
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        pace.on_unsent.assert_called_once_with(turn)
        assert credit_issuer.cancel_paced_sends() == 0

        pace.gate.set()
        await _settle()

        mock_router.send_credit.assert_not_awaited()
        mock_concurrency.release_prefill_slot.assert_called_once()
        pace.on_unsent.assert_called_once()
        assert credit_issuer._paced_sends == {}

    @pytest.mark.parametrize("failing", ["pacer", "send"])
    async def test_failed_send_fails_the_phase_and_gives_its_slots_back(
        self,
        credit_issuer,
        mock_router,
        mock_concurrency,
        mock_progress,
        monkeypatch: pytest.MonkeyPatch,
        failing: str,
    ) -> None:
        logger = MagicMock()
        monkeypatch.setattr("aiperf.credit.issuer._logger", logger)
        on_unsent = MagicMock()
        error = RuntimeError("No workers available for routing")
        if failing == "pacer":
            credit_issuer.set_send_pacer(
                AsyncMock(side_effect=error), on_unsent=on_unsent
            )
        else:
            credit_issuer.set_send_pacer(AsyncMock(), on_unsent=on_unsent)
            mock_router.send_credit.side_effect = error
        turn = make_turn(turn_index=1)

        # The failure is in the task, so the caller still sees True.
        assert await credit_issuer.issue_credit(turn) is True
        await _settle()

        logger.error.assert_called_once()
        assert "No workers available" in logger.error.call_args.args[0]
        # As with an inline send, the failure reaches the phase runner.
        mock_progress.record_fatal_error.assert_called_once_with(error)
        assert mock_progress.all_credits_sent_event.is_set()
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        on_unsent.assert_called_once_with(turn)

    async def test_send_queued_when_issuing_stops_is_dropped(
        self, credit_issuer, mock_router, mock_concurrency, pace
    ) -> None:
        turn = make_turn(turn_index=1)
        await credit_issuer.issue_credit(turn)
        await _settle()

        credit_issuer.mark_sending_complete()
        pace.gate.set()
        await _settle()

        mock_router.send_credit.assert_not_awaited()
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        pace.on_unsent.assert_called_once_with(turn)

    async def test_failure_after_handoff_does_not_release_twice(
        self,
        credit_issuer,
        mock_router,
        mock_concurrency,
        monkeypatch: pytest.MonkeyPatch,
        pace,
    ) -> None:
        logger = MagicMock()
        monkeypatch.setattr("aiperf.credit.issuer._logger", logger)
        credit_issuer.replay_gate.observe_issued = AsyncMock(
            side_effect=RuntimeError("after handoff")
        )
        pace.gate.set()

        await credit_issuer.issue_credit(make_turn(turn_index=1))
        await _settle()

        mock_router.send_credit.assert_awaited_once()
        logger.error.assert_called_once()
        mock_concurrency.release_prefill_slot.assert_not_called()
        pace.on_unsent.assert_not_called()

    async def test_handed_off_send_is_not_cancelled(
        self, credit_issuer, mock_router, mock_concurrency, pace
    ) -> None:
        handed_off = asyncio.Event()
        finish = asyncio.Event()

        async def observe_issued(credit) -> None:
            handed_off.set()
            await finish.wait()

        credit_issuer.replay_gate.observe_issued = observe_issued
        pace.gate.set()
        await credit_issuer.issue_credit(make_turn(turn_index=1))
        await asyncio.wait_for(handed_off.wait(), timeout=1.0)

        assert credit_issuer.cancel_paced_sends() == 0
        finish.set()
        await _settle()

        mock_concurrency.release_prefill_slot.assert_not_called()
        pace.on_unsent.assert_not_called()
        assert credit_issuer._paced_sends == {}

    async def test_cancelled_paced_send_releases_request_and_prefill_once(
        self, credit_issuer, mock_concurrency, pace
    ) -> None:
        await credit_issuer.issue_credit(make_turn(turn_index=1))
        await _settle()

        assert credit_issuer.cancel_paced_sends() == 1
        pace.gate.set()
        await _settle()

        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )

    async def test_cancelled_no_request_paced_send_releases_no_request_slot(
        self, credit_issuer, mock_concurrency, pace
    ) -> None:
        await credit_issuer.issue_credit(
            struct_replace(make_turn(turn_index=1), no_request=True)
        )
        await _settle()

        assert credit_issuer.cancel_paced_sends() == 1
        pace.gate.set()
        await _settle()

        mock_concurrency.release_request_slot.assert_not_called()
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )

    async def test_paced_send_stopped_by_pacer_return_releases_request_slot_once(
        self, credit_issuer, mock_router, mock_concurrency, pace
    ) -> None:
        await credit_issuer.issue_credit(make_turn(turn_index=1))
        await _settle()

        credit_issuer.mark_sending_complete()
        pace.gate.set()
        await _settle()

        mock_router.send_credit.assert_not_awaited()
        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )

    async def test_paced_send_error_releases_request_and_prefill_once(
        self, credit_issuer, mock_router, mock_concurrency, pace
    ) -> None:
        mock_router.send_credit.side_effect = RuntimeError("No workers available")
        await credit_issuer.issue_credit(make_turn(turn_index=1))
        pace.gate.set()
        await _settle()

        mock_concurrency.release_request_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )


# =============================================================================
# Test: Cancellation Policy Integration
# =============================================================================


class TestCancellationPolicy:
    """Tests for cancellation policy integration."""

    async def test_credit_includes_cancellation_delay_when_set(
        self, credit_issuer, mock_router, mock_cancellation
    ):
        """Credit should include cancel_after_ns when cancellation is enabled."""
        mock_cancellation.next_cancellation_delay_ns.return_value = 5_000_000_000  # 5s
        turn = make_turn()

        await credit_issuer.issue_credit(turn)

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.cancel_after_ns == 5_000_000_000

    async def test_credit_has_no_cancellation_when_disabled(
        self, credit_issuer, mock_router, mock_cancellation
    ):
        """Credit should have None cancel_after_ns when cancellation disabled."""
        mock_cancellation.next_cancellation_delay_ns.return_value = None
        turn = make_turn()

        await credit_issuer.issue_credit(turn)

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.cancel_after_ns is None

    async def test_cancellation_policy_receives_turn_and_phase(
        self, credit_issuer, mock_cancellation
    ):
        """Cancellation policy should receive turn and phase."""
        turn = make_turn(conversation_id="test-conv")

        await credit_issuer.issue_credit(turn)

        mock_cancellation.next_cancellation_delay_ns.assert_called_once_with(
            turn, CreditPhase.PROFILING
        )


# =============================================================================
# Test: Atomic Credit Numbering
# =============================================================================


class TestAtomicCreditNumbering:
    """Tests for credit numbering via progress tracker."""

    async def test_credits_receive_sequential_ids(
        self,
        mock_stop_checker,
        mock_concurrency,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ):
        """Each credit should receive a unique sequential ID."""
        progress = MagicMock()
        progress.all_credits_sent_event = asyncio.Event()
        call_count = [0]

        def increment_sent(turn):
            call_count[0] += 1
            return (call_count[0], call_count[0] >= 3)  # Final at 3rd call

        progress.increment_sent = increment_sent
        progress.freeze_sent_counts = MagicMock()

        issuer = CreditIssuer(
            phase=CreditPhase.PROFILING,
            stop_checker=mock_stop_checker,
            progress=progress,
            concurrency_manager=mock_concurrency,
            credit_router=mock_router,
            cancellation_policy=mock_cancellation,
            lifecycle=mock_lifecycle,
        )

        turns = [make_turn(f"conv{i}") for i in range(3)]
        for turn in turns:
            await issuer.issue_credit(turn)

        # Verify sequential IDs
        sent_credits = [
            call.kwargs["credit"] for call in mock_router.send_credit.call_args_list
        ]
        assert [c.id for c in sent_credits] == [1, 2, 3]


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    async def test_single_turn_conversation(self, credit_issuer, mock_router):
        """Single-turn conversation should work correctly."""
        turn = make_turn(turn_index=0, num_turns=1)

        result = await credit_issuer.issue_credit(turn)

        assert result is True
        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.turn_index == 0
        assert sent_credit.num_turns == 1

    async def test_warmup_phase(
        self,
        mock_stop_checker,
        mock_progress,
        mock_concurrency,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ):
        """CreditIssuer should work with WARMUP phase."""
        issuer = CreditIssuer(
            phase=CreditPhase.WARMUP,
            stop_checker=mock_stop_checker,
            progress=mock_progress,
            concurrency_manager=mock_concurrency,
            credit_router=mock_router,
            cancellation_policy=mock_cancellation,
            lifecycle=mock_lifecycle,
        )
        turn = make_turn()

        await issuer.issue_credit(turn)

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.phase == CreditPhase.WARMUP

    async def test_large_conversation_with_many_turns(self, credit_issuer, mock_router):
        """Should handle conversations with many turns."""
        turn = make_turn(turn_index=99, num_turns=100)  # Last turn of 100-turn conv

        await credit_issuer.issue_credit(turn)

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.turn_index == 99
        assert sent_credit.num_turns == 100


# =============================================================================
# Test: Concurrency Slot Contract
# =============================================================================


class TestConcurrencySlotContract:
    """Tests verifying the concurrency slot acquisition contract."""

    @pytest.mark.parametrize(
        "turn_index,expects_session_acquire",
        [
            (0, True),   # First turn acquires session
            (1, False),  # Second turn doesn't
            (2, False),  # Third turn doesn't
            (9, False),  # 10th turn doesn't
        ],
    )  # fmt: skip
    async def test_session_slot_only_acquired_on_first_turn(
        self,
        credit_issuer,
        mock_concurrency,
        turn_index: int,
        expects_session_acquire: bool,
    ):
        """Session slot should only be acquired on first turn (turn_index=0)."""
        turn = make_turn(turn_index=turn_index, num_turns=10)

        await credit_issuer.issue_credit(turn)

        if expects_session_acquire:
            mock_concurrency.acquire_session_slot.assert_called_once()
        else:
            mock_concurrency.acquire_session_slot.assert_not_called()

    async def test_prefill_slot_acquired_on_every_turn(
        self, credit_issuer, mock_concurrency
    ):
        """Prefill slot should be acquired on every turn."""
        for turn_index in range(5):
            mock_concurrency.reset_mock()
            turn = make_turn(turn_index=turn_index, num_turns=5)

            await credit_issuer.issue_credit(turn)

            mock_concurrency.acquire_prefill_slot.assert_called_once()


# =============================================================================
# Test: Issued At Timestamp
# =============================================================================


class TestIssuedAtTimestamp:
    """Tests for credit timestamp accuracy."""

    async def test_issued_at_ns_is_recent(
        self, credit_issuer, mock_router, mock_lifecycle
    ):
        """Issued timestamp must be taken from the current clock at issue time.

        Production code derives ``issued_at_ns`` from the router's wall-clock
        anchor plus a monotonic delta. On Windows the two clocks can drift by a few
        microseconds, so allow a small slack window on either side instead
        of strict ``before <= ts <= after``.

        The invariant asserted here is that the timestamp lands inside the
        wall-clock bracket of the call that produced it: fresh within the
        platform slack and not from the future. There is deliberately no
        fixed bound on ``after - issued_at_ns``: that would assert the
        test's own execution speed, which says nothing about freshness.

        This real-clock smoke cannot fully reject a cached timestamp: on
        Windows the 50 ms slack can still contain the previous call's
        reading. The deterministic cached-timestamp guard is
        ``test_issued_at_ns_uses_the_clock_at_each_issue`` below.
        """
        import sys

        slack_ns = 50_000_000 if sys.platform == "win32" else 0  # 50ms on Windows
        # Anchor the clock now: a wall-clock step after fixture setup would put
        # issued_at_ns and the time.time_ns() bracket in different frames. A
        # pause between the anchor's two reads moves every derived timestamp
        # forward by up to anchor_error_ns, so the upper bound allows for it.
        perf_anchor_ns = time.perf_counter_ns()
        wall_anchor_ns = time.time_ns()
        anchor_error_ns = time.perf_counter_ns() - perf_anchor_ns
        mock_lifecycle._clock = MonotonicClock(perf_anchor_ns, wall_anchor_ns)
        issued: list[int] = []
        for _ in range(2):
            before = time.time_ns()
            await credit_issuer.issue_credit(make_turn())
            after = time.time_ns()
            sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
            assert (before - slack_ns) <= sent_credit.issued_at_ns
            assert sent_credit.issued_at_ns <= after + slack_ns + anchor_error_ns
            issued.append(sent_credit.issued_at_ns)

        assert issued[1] >= issued[0]

    async def test_issued_at_ns_uses_the_clock_at_each_issue(
        self, credit_issuer, mock_router, mock_lifecycle
    ):
        """Each credit carries the clock value read during its own issue.

        Deterministic cached-timestamp regression guard: stub the lifecycle
        clock with distinct per-call readings and require each issued credit
        to carry exactly its own call's reading. Reusing an earlier reading
        (cached across calls) fails here regardless of platform clock slack,
        which the real-clock bracket test above cannot guarantee: with the
        Windows slack window, a value cached from the immediately preceding
        call could still land inside the next call's bracket.
        """
        readings = [1_700_000_000_000_000_000, 1_700_000_123_456_789_000]
        mock_lifecycle.now_ns = MagicMock(side_effect=iter(readings))

        for expected in readings:
            await credit_issuer.issue_credit(make_turn())
            sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
            assert sent_credit.issued_at_ns == expected

        assert mock_lifecycle.now_ns.call_count == len(readings)


# =============================================================================
# Test: URL Selection Strategy Integration
# =============================================================================


class TestURLSelectionStrategy:
    """Tests for URL selection in multi-URL mode.

    When multiple --url endpoints are configured, the URL selection strategy
    (round-robin) should only be invoked on the first turn of a conversation.
    Subsequent turns get url_index=None and rely on the worker's session cache.
    """

    async def test_first_turn_gets_url_index_from_strategy(
        self,
        mock_stop_checker,
        mock_progress,
        mock_concurrency,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ):
        """First turn should get url_index from URL selection strategy."""
        mock_url_strategy = MagicMock()
        mock_url_strategy.next_url_index.return_value = 2

        issuer = CreditIssuer(
            phase=CreditPhase.PROFILING,
            stop_checker=mock_stop_checker,
            progress=mock_progress,
            concurrency_manager=mock_concurrency,
            credit_router=mock_router,
            cancellation_policy=mock_cancellation,
            lifecycle=mock_lifecycle,
            url_selection_strategy=mock_url_strategy,
        )

        turn = make_turn(turn_index=0, num_turns=3)  # First turn
        await issuer.issue_credit(turn)

        # Strategy should be called for first turn
        mock_url_strategy.next_url_index.assert_called_once()
        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.url_index == 2

    async def test_subsequent_turns_get_none_url_index(
        self,
        mock_stop_checker,
        mock_progress,
        mock_concurrency,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ):
        """Subsequent turns should get url_index=None (worker uses session cache)."""
        mock_url_strategy = MagicMock()
        mock_url_strategy.next_url_index.return_value = 5  # Should NOT be used

        issuer = CreditIssuer(
            phase=CreditPhase.PROFILING,
            stop_checker=mock_stop_checker,
            progress=mock_progress,
            concurrency_manager=mock_concurrency,
            credit_router=mock_router,
            cancellation_policy=mock_cancellation,
            lifecycle=mock_lifecycle,
            url_selection_strategy=mock_url_strategy,
        )

        turn = make_turn(turn_index=1, num_turns=3)  # NOT first turn
        await issuer.issue_credit(turn)

        # Strategy should NOT be called for subsequent turns
        mock_url_strategy.next_url_index.assert_not_called()
        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.url_index is None

    async def test_multi_turn_conversation_only_first_turn_advances_round_robin(
        self,
        mock_stop_checker,
        mock_progress,
        mock_concurrency,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ):
        """Multi-turn conversation: only first turn should advance round-robin.

        This ensures all turns in a conversation hit the same backend server.
        The worker stores url_index from first turn in UserSession and uses
        that for all subsequent turns.
        """
        mock_url_strategy = MagicMock()
        call_count = [0]

        def next_url():
            idx = call_count[0]
            call_count[0] += 1
            return idx

        mock_url_strategy.next_url_index.side_effect = next_url

        issuer = CreditIssuer(
            phase=CreditPhase.PROFILING,
            stop_checker=mock_stop_checker,
            progress=mock_progress,
            concurrency_manager=mock_concurrency,
            credit_router=mock_router,
            cancellation_policy=mock_cancellation,
            lifecycle=mock_lifecycle,
            url_selection_strategy=mock_url_strategy,
        )

        # Simulate 3-turn conversation
        for turn_index in range(3):
            turn = make_turn(
                conversation_id="multi-turn-conv",
                turn_index=turn_index,
                num_turns=3,
            )
            await issuer.issue_credit(turn)

        # Round-robin should only advance once (for first turn)
        assert mock_url_strategy.next_url_index.call_count == 1

        # Check credits: first turn has url_index=0, others have None
        sent_credits = [
            call.kwargs["credit"] for call in mock_router.send_credit.call_args_list
        ]
        assert sent_credits[0].url_index == 0  # First turn gets index
        assert sent_credits[1].url_index is None  # Subsequent turns: None
        assert sent_credits[2].url_index is None

    async def test_no_url_strategy_means_none_url_index(
        self, credit_issuer, mock_router
    ):
        """Without URL strategy, all credits should have url_index=None."""
        turn = make_turn(turn_index=0, num_turns=1)

        await credit_issuer.issue_credit(turn)

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.url_index is None


class TestDispatchJoinTurnNoRequest:
    """The gated (join) turn must inherit ``no_request`` from the join state so a
    request-free orchestrator spine's join turns issue no HTTP request."""

    def _pending(self, *, no_request: bool):
        return _join_pending(no_request=no_request)

    async def test_dispatch_join_turn_propagates_no_request_true(
        self, credit_issuer, mock_router
    ):
        await credit_issuer.dispatch_join_turn(self._pending(no_request=True))

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.no_request is True

    async def test_dispatch_join_turn_no_request_defaults_false(
        self, credit_issuer, mock_router
    ):
        await credit_issuer.dispatch_join_turn(self._pending(no_request=False))

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.no_request is False

    async def test_dispatch_join_turn_admission_defer_preserves_distinct_result(
        self, credit_issuer, mock_concurrency, mock_progress, mock_router
    ):
        """A warmup handoff deferral must not become an issued join."""
        credit_issuer.set_turn_admission(lambda _turn: TurnAdmission.DEFER)

        result = await credit_issuer.dispatch_join_turn(self._pending(no_request=False))

        assert result is ChildDispatchResult.DEFERRED
        mock_concurrency.release_prefill_slot.assert_called_once_with(
            CreditPhase.PROFILING
        )
        mock_progress.increment_sent.assert_not_called()
        mock_router.send_credit.assert_not_called()


# =============================================================================
# Test: WARMUP_ISOLATION_* cache-bust target phase-aware marker emission
# =============================================================================


def _make_warmup_isolation_issuer(
    phase,
    cache_bust_target,
    mock_stop_checker,
    mock_progress,
    mock_concurrency,
    mock_router,
    mock_cancellation,
    mock_lifecycle,
) -> CreditIssuer:
    """Build a CreditIssuer with explicit phase and cache_bust_target."""
    return CreditIssuer(
        phase=phase,
        cache_bust_target=cache_bust_target,
        stop_checker=mock_stop_checker,
        progress=mock_progress,
        concurrency_manager=mock_concurrency,
        credit_router=mock_router,
        cancellation_policy=mock_cancellation,
        lifecycle=mock_lifecycle,
    )


class TestWarmupIsolationMarkerEmission:
    """CreditIssuer emits WARMUP_ISOLATION_MARKER during WARMUP and None during PROFILING."""

    @pytest.mark.asyncio
    async def test_credit_issuer_warmup_isolation_system_sets_marker_in_warmup(
        self,
        mock_stop_checker,
        mock_progress,
        mock_concurrency,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ):
        """WARMUP_ISOLATION_SYSTEM credits carry the marker during WARMUP phase."""
        from aiperf.common.enums import CacheBustTarget, CreditPhase
        from aiperf.timing.strategies.cache_bust import WARMUP_ISOLATION_MARKER

        issuer = _make_warmup_isolation_issuer(
            phase=CreditPhase.WARMUP,
            cache_bust_target=CacheBustTarget.WARMUP_ISOLATION_SYSTEM,
            mock_stop_checker=mock_stop_checker,
            mock_progress=mock_progress,
            mock_concurrency=mock_concurrency,
            mock_router=mock_router,
            mock_cancellation=mock_cancellation,
            mock_lifecycle=mock_lifecycle,
        )
        await issuer.issue_credit(make_turn())

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.cache_bust_marker == WARMUP_ISOLATION_MARKER
        assert sent_credit.cache_bust_target == CacheBustTarget.WARMUP_ISOLATION_SYSTEM

    @pytest.mark.asyncio
    async def test_credit_issuer_warmup_isolation_system_clears_marker_in_profiling(
        self,
        mock_stop_checker,
        mock_progress,
        mock_concurrency,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ):
        """WARMUP_ISOLATION_SYSTEM credits carry no marker during PROFILING phase."""
        from aiperf.common.enums import CacheBustTarget, CreditPhase

        issuer = _make_warmup_isolation_issuer(
            phase=CreditPhase.PROFILING,
            cache_bust_target=CacheBustTarget.WARMUP_ISOLATION_SYSTEM,
            mock_stop_checker=mock_stop_checker,
            mock_progress=mock_progress,
            mock_concurrency=mock_concurrency,
            mock_router=mock_router,
            mock_cancellation=mock_cancellation,
            mock_lifecycle=mock_lifecycle,
        )
        await issuer.issue_credit(make_turn())

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.cache_bust_marker is None

    @pytest.mark.asyncio
    async def test_credit_issuer_warmup_isolation_first_turn_sets_marker_in_warmup(
        self,
        mock_stop_checker,
        mock_progress,
        mock_concurrency,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ):
        """WARMUP_ISOLATION_FIRST_TURN credits carry the marker during WARMUP phase."""
        from aiperf.common.enums import CacheBustTarget, CreditPhase
        from aiperf.timing.strategies.cache_bust import WARMUP_ISOLATION_MARKER

        issuer = _make_warmup_isolation_issuer(
            phase=CreditPhase.WARMUP,
            cache_bust_target=CacheBustTarget.WARMUP_ISOLATION_FIRST_TURN,
            mock_stop_checker=mock_stop_checker,
            mock_progress=mock_progress,
            mock_concurrency=mock_concurrency,
            mock_router=mock_router,
            mock_cancellation=mock_cancellation,
            mock_lifecycle=mock_lifecycle,
        )
        await issuer.issue_credit(make_turn())

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.cache_bust_marker == WARMUP_ISOLATION_MARKER
        assert (
            sent_credit.cache_bust_target == CacheBustTarget.WARMUP_ISOLATION_FIRST_TURN
        )

    @pytest.mark.asyncio
    async def test_credit_issuer_non_warmup_isolation_target_unchanged(
        self,
        mock_stop_checker,
        mock_progress,
        mock_concurrency,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ):
        """Non-WARMUP_ISOLATION targets pass through the turn's marker unchanged.

        The issuer is configured with NONE (no WARMUP_ISOLATION override), so the
        marker already on the TurnToSend must survive into the Credit unmodified.
        Using a real non-None marker makes the assertion meaningful — if the issuer
        were to clobber it with None the test would catch the regression.
        """
        from aiperf.common.enums import CacheBustTarget, CreditPhase

        issuer = _make_warmup_isolation_issuer(
            phase=CreditPhase.WARMUP,
            cache_bust_target=CacheBustTarget.NONE,
            mock_stop_checker=mock_stop_checker,
            mock_progress=mock_progress,
            mock_concurrency=mock_concurrency,
            mock_router=mock_router,
            mock_cancellation=mock_cancellation,
            mock_lifecycle=mock_lifecycle,
        )
        turn = make_turn(
            cache_bust_marker="[rid:abc123def456]",
            cache_bust_target=CacheBustTarget.SYSTEM_PREFIX,
        )
        await issuer.issue_credit(turn)

        sent_credit = mock_router.send_credit.call_args.kwargs["credit"]
        assert sent_credit.cache_bust_marker == "[rid:abc123def456]"
        assert sent_credit.cache_bust_target == CacheBustTarget.SYSTEM_PREFIX


class TestCancelledSendPermitReclaim:
    async def test_cancelled_send_restores_request_capacity_immediately(
        self,
        mock_stop_checker,
        mock_progress,
        mock_router,
        mock_cancellation,
        mock_lifecycle,
    ) -> None:
        cm = ConcurrencyManager()
        cm.configure_for_phase(CreditPhase.PROFILING, None, None, 1)
        mock_router.send_credit = AsyncMock(
            side_effect=asyncio.CancelledError("Socket was stopped")
        )
        issuer = CreditIssuer(
            phase=CreditPhase.PROFILING,
            stop_checker=mock_stop_checker,
            progress=mock_progress,
            concurrency_manager=cm,
            credit_router=mock_router,
            cancellation_policy=mock_cancellation,
            lifecycle=mock_lifecycle,
        )

        with pytest.raises(asyncio.CancelledError, match="Socket was stopped"):
            await issuer.issue_credit(make_turn())

        mock_router.send_credit.side_effect = None
        assert await asyncio.wait_for(issuer.issue_credit(make_turn()), timeout=1.0)
        assert mock_router.send_credit.await_count == 2
