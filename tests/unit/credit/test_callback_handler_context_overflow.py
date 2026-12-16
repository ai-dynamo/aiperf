# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CreditCallbackHandler handling of a context-overflow error on a non-final turn.

The worker drops a conversation's history once the server rejects a turn for
exceeding the model's context length, so a root conversation must end on that
turn exactly like an authored final turn, and a DAG child branch must stop.
Agentic replay handles both itself and is left alone.
"""

import time
from unittest.mock import AsyncMock, MagicMock

import pytest
from pytest import param

from aiperf.common.enums import CreditPhase
from aiperf.credit.callback_handler import CreditCallbackHandler
from aiperf.credit.messages import CreditReturn, is_terminal_context_overflow
from aiperf.credit.structs import Credit, TurnToSend
from aiperf.plugin.enums import TimingMode
from aiperf.timing.config import CreditPhaseConfig
from aiperf.timing.phase.progress_tracker import PhaseProgressTracker

OVERFLOW_ERROR = (
    "This model's maximum context length is 160 tokens. However, you requested "
    "210 tokens (200 in the messages, 10 in the completion)."
)


def _credit(*, turn_index: int = 1, num_turns: int = 4) -> Credit:
    return Credit(
        id=turn_index,
        phase=CreditPhase.PROFILING,
        conversation_id="conv-a",
        x_correlation_id="a",
        turn_index=turn_index,
        num_turns=num_turns,
        issued_at_ns=time.time_ns(),
    )


def _send(progress: PhaseProgressTracker, credit: Credit) -> None:
    """Send every turn of the credit's conversation up to and including it."""
    for turn_index in range(credit.turn_index + 1):
        progress.increment_sent(
            TurnToSend(
                conversation_id=credit.conversation_id,
                x_correlation_id=credit.x_correlation_id,
                turn_index=turn_index,
                num_turns=credit.num_turns,
            )
        )


@pytest.fixture
def concurrency() -> MagicMock:
    return MagicMock()


@pytest.fixture
def strategy() -> MagicMock:
    return MagicMock(
        handle_credit_return=AsyncMock(), ends_conversations_on_context_overflow=False
    )


@pytest.fixture
def progress() -> PhaseProgressTracker:
    return PhaseProgressTracker(
        CreditPhaseConfig(
            phase=CreditPhase.PROFILING,
            timing_mode=TimingMode.REQUEST_RATE,
            expected_num_sessions=2,
        )
    )


@pytest.fixture
def handler(
    concurrency: MagicMock, strategy: MagicMock, progress: PhaseProgressTracker
) -> CreditCallbackHandler:
    handler = CreditCallbackHandler(concurrency)
    handler.register_phase(
        phase=CreditPhase.PROFILING,
        progress=progress,
        lifecycle=MagicMock(is_complete=False),
        stop_checker=MagicMock(can_send_any_turn=MagicMock(return_value=True)),
        strategy=strategy,
    )
    return handler


@pytest.mark.asyncio
class TestContextOverflowEndsConversation:
    async def test_on_credit_return_overflow_nonfinal_root_ends_session(
        self,
        handler: CreditCallbackHandler,
        progress: PhaseProgressTracker,
        concurrency: MagicMock,
        strategy: MagicMock,
    ) -> None:
        credit = _credit(turn_index=1, num_turns=4)
        _send(progress, credit)

        await handler.on_credit_return(
            "w1", CreditReturn(credit=credit, error=OVERFLOW_ERROR)
        )

        assert progress.counter.completed_sessions == 1
        assert progress.counter.total_session_turns == 2
        concurrency.release_session_slot.assert_called_once()
        dispatched = strategy.handle_credit_return.await_args.args[0]
        assert dispatched.is_final_turn
        assert dispatched.turn_index == 1

    async def test_on_credit_return_overflow_not_counted_as_truncation(
        self, handler: CreditCallbackHandler, progress: PhaseProgressTracker
    ) -> None:
        credit = _credit(turn_index=1, num_turns=4)
        _send(progress, credit)

        await handler.on_credit_return(
            "w1", CreditReturn(credit=credit, error=OVERFLOW_ERROR)
        )

        assert progress.counter.sessions_ended_on_truncation == 0
        assert progress.counter.turns_skipped_on_truncation == 0

    @pytest.mark.parametrize(
        "error,cancelled",
        [
            param("Internal Server Error", False, id="other_error"),
            param(OVERFLOW_ERROR, True, id="cancelled"),
        ],
    )  # fmt: skip
    async def test_on_credit_return_not_applicable_continues_conversation(
        self,
        handler: CreditCallbackHandler,
        progress: PhaseProgressTracker,
        concurrency: MagicMock,
        error: str,
        cancelled: bool,
    ) -> None:
        credit = _credit(turn_index=1, num_turns=4)
        _send(progress, credit)

        await handler.on_credit_return(
            "w1", CreditReturn(credit=credit, error=error, cancelled=cancelled)
        )

        assert progress.counter.completed_sessions == 0
        concurrency.release_session_slot.assert_not_called()

    async def test_on_credit_return_strategy_owning_overflow_gets_original_credit(
        self,
        handler: CreditCallbackHandler,
        progress: PhaseProgressTracker,
        strategy: MagicMock,
    ) -> None:
        strategy.ends_conversations_on_context_overflow = True
        credit = _credit(turn_index=1, num_turns=4)
        _send(progress, credit)

        await handler.on_credit_return(
            "w1", CreditReturn(credit=credit, error=OVERFLOW_ERROR)
        )

        assert progress.counter.completed_sessions == 0
        strategy.handle_credit_return.assert_awaited_once_with(
            credit, error=OVERFLOW_ERROR
        )


def _child_credit(*, turn_index: int = 1, num_turns: int = 4) -> Credit:
    return Credit(
        id=100 + turn_index,
        phase=CreditPhase.PROFILING,
        conversation_id="conv-child",
        x_correlation_id="child",
        turn_index=turn_index,
        num_turns=num_turns,
        issued_at_ns=time.time_ns(),
        agent_depth=1,
        parent_correlation_id="a",
        root_correlation_id="a",
    )


@pytest.fixture
def orchestrator() -> MagicMock:
    return MagicMock(
        intercept=AsyncMock(return_value=False),
        on_child_stopped=AsyncMock(),
        on_child_errored=AsyncMock(),
        on_child_leaf_reached=AsyncMock(),
        on_conversation_ended_early=MagicMock(),
        has_pending_branch_work=MagicMock(return_value=False),
        get_branch_ids=MagicMock(return_value=[]),
    )


@pytest.mark.asyncio
class TestContextOverflowStopsDagChild:
    async def test_on_credit_return_overflow_nonfinal_child_stops_branch(
        self,
        handler: CreditCallbackHandler,
        orchestrator: MagicMock,
        strategy: MagicMock,
    ) -> None:
        handler.set_branch_orchestrator(orchestrator)

        await handler.on_credit_return(
            "w1", CreditReturn(credit=_child_credit(), error=OVERFLOW_ERROR)
        )

        orchestrator.on_conversation_ended_early.assert_called_once_with("child")
        orchestrator.on_child_stopped.assert_awaited_once_with("child")
        orchestrator.on_child_errored.assert_not_awaited()
        orchestrator.intercept.assert_not_awaited()
        strategy.handle_credit_return.assert_not_awaited()

    async def test_on_credit_return_overflow_nonfinal_root_drops_its_gated_turns(
        self,
        handler: CreditCallbackHandler,
        progress: PhaseProgressTracker,
        orchestrator: MagicMock,
    ) -> None:
        handler.set_branch_orchestrator(orchestrator)
        credit = _credit(turn_index=1, num_turns=4)
        _send(progress, credit)

        await handler.on_credit_return(
            "w1", CreditReturn(credit=credit, error=OVERFLOW_ERROR)
        )

        orchestrator.on_conversation_ended_early.assert_called_once_with("a")
        orchestrator.intercept.assert_not_awaited()

    async def test_on_credit_return_other_error_child_continues(
        self,
        handler: CreditCallbackHandler,
        orchestrator: MagicMock,
        strategy: MagicMock,
    ) -> None:
        handler.set_branch_orchestrator(orchestrator)
        credit = _child_credit()

        await handler.on_credit_return(
            "w1", CreditReturn(credit=credit, error="Internal Server Error")
        )

        orchestrator.on_child_stopped.assert_not_awaited()
        orchestrator.on_conversation_ended_early.assert_not_called()
        strategy.handle_credit_return.assert_awaited_once_with(
            credit, error="Internal Server Error"
        )

    async def test_on_credit_return_strategy_owning_overflow_handles_child(
        self,
        handler: CreditCallbackHandler,
        orchestrator: MagicMock,
        strategy: MagicMock,
    ) -> None:
        strategy.ends_conversations_on_context_overflow = True
        handler.set_branch_orchestrator(orchestrator)
        credit = _child_credit()

        await handler.on_credit_return(
            "w1", CreditReturn(credit=credit, error=OVERFLOW_ERROR)
        )

        orchestrator.on_child_stopped.assert_not_awaited()
        strategy.handle_credit_return.assert_awaited_once_with(
            credit, error=OVERFLOW_ERROR
        )


class TestIsTerminalContextOverflow:
    @pytest.mark.parametrize(
        "num_turns,cancelled,error,expected",
        [
            param(4, False, OVERFLOW_ERROR, True, id="nonfinal_overflow"),
            param(4, False, "connection reset by peer", False, id="nonfinal_other_error"),
            param(4, False, None, False, id="nonfinal_no_error"),
            param(2, False, OVERFLOW_ERROR, False, id="final_turn"),
            param(4, True, OVERFLOW_ERROR, False, id="cancelled"),
        ],
    )  # fmt: skip
    def test_is_terminal_context_overflow_classifies_nonfinal_rejection(
        self, num_turns: int, cancelled: bool, error: str | None, expected: bool
    ) -> None:
        credit = _credit(turn_index=1, num_turns=num_turns)

        assert (
            is_terminal_context_overflow(credit, cancelled=cancelled, error=error)
            is expected
        )
