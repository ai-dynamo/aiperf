# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed schedule timing strategy for trace replay.

Replays conversation traces at precise timestamps from dataset metadata.
First turns sent by main loop at absolute timestamps, subsequent turns
dispatched using delay_ms or timestamp_ms from metadata.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from aiperf.common.constants import MILLIS_PER_SECOND
from aiperf.common.mixins import AIPerfLoggerMixin
from aiperf.credit.dispatch import ChildDispatchResult
from aiperf.credit.structs import Credit, TurnToSend

if TYPE_CHECKING:
    from aiperf.common.loop_scheduler import LoopScheduler
    from aiperf.credit.issuer import CreditIssuer
    from aiperf.timing.branch_orchestrator import BranchOrchestrator
    from aiperf.timing.config import CreditPhaseConfig
    from aiperf.timing.conversation_source import ConversationSource
    from aiperf.timing.phase.lifecycle import PhaseLifecycle
    from aiperf.timing.phase.stop_conditions import StopConditionChecker


class ScheduleEntry(NamedTuple):
    """A single entry in the fixed schedule."""

    timestamp_ms: int | float
    turn: TurnToSend


class FixedScheduleStrategy(AIPerfLoggerMixin):
    """Timing strategy for replaying conversation traces with absolute timestamps.

    Sends first turns at precise timestamps from conversation metadata.
    Subsequent turns dispatched immediately or after calculated delay.

    This is a pure timing strategy - no lifecycle or orchestration concerns.
    The PhaseRunner handles all orchestration.
    """

    def __init__(
        self,
        *,
        config: CreditPhaseConfig,
        conversation_source: ConversationSource,
        scheduler: LoopScheduler,
        credit_issuer: CreditIssuer,
        lifecycle: PhaseLifecycle,
        stop_checker: StopConditionChecker,
        branch_orchestrator: BranchOrchestrator | None = None,
        **kwargs,
    ) -> None:
        """Initialize fixed schedule timing strategy with all dependencies."""
        super().__init__(logger_name="FixedScheduleTiming")
        self._config = config
        self._conversation_source = conversation_source
        self._scheduler = scheduler
        self._credit_issuer = credit_issuer
        self._lifecycle = lifecycle
        self._branch_orchestrator = branch_orchestrator

        # Computed in setup_phase
        self._absolute_schedule: list[ScheduleEntry] = []
        self._schedule_zero_ms: float = 0.0

    def schedule_target_perf_sec(self, timestamp_ms: int | float) -> float:
        """Convert trace timestamp in milliseconds to perf counter seconds.

        Uses the offset from the schedule zero to calculate the target
        performance seconds.

        Public because ``PhaseRunner`` hands this to the ``BranchOrchestrator``
        so SPAWN_JOIN-gated turns fire at their recorded time rather than as
        soon as their children finish.
        """
        target_offset_sec = (timestamp_ms - self._schedule_zero_ms) / MILLIS_PER_SECOND
        return self._lifecycle.started_at_perf_sec + target_offset_sec

    async def setup_phase(self) -> None:
        """Build absolute schedule from dataset metadata.

        Dataset is already filtered by loader (e.g., mooncake_trace._timestamp_within_offsets),
        so we just validate and build the schedule.
        """
        self._absolute_schedule = []  # Fresh schedule for each phase

        # Validate and build schedule
        for conv in self._conversation_source.dataset_metadata.conversations:
            if not conv.turns:
                continue

            # DAG children belong to their root's session and are dispatched by
            # the BranchOrchestrator when the parent's SPAWN branch fires.
            # Scheduling them here too dispatches every child request twice,
            # and the duplicates consume the phase's credit budget, so the
            # parent's join turn is later refused by the stop check and every
            # parent turn after the spawn is silently dropped. Mirrors the same
            # filter in ``PhaseOrchestrator`` -- on ``is_root`` rather than
            # ``agent_depth``, since SPAWN children keep ``agent_depth == 0``.
            if not getattr(conv, "is_root", True):
                continue

            # Validate first turn has timestamp (required for fixed schedule mode)
            if conv.turns[0].timestamp_ms is None:
                raise ValueError(
                    f"First turn of {conv.conversation_id} missing timestamp_ms"
                )

            # Route through the source rather than building TurnToSend inline so
            # the session carries the cache-bust marker minted for it.
            sampled = self._conversation_source.session_for_conversation(
                conv.conversation_id,
                x_correlation_id=f"fixed-schedule-{conv.conversation_id}",
            )
            self._absolute_schedule.append(
                ScheduleEntry(
                    timestamp_ms=conv.turns[0].timestamp_ms,
                    turn=sampled.build_first_turn(),
                )
            )

        if not self._absolute_schedule:
            # Distinguish the two causes: a dataset of only DAG children would
            # otherwise be reported as a timestamp problem, sending whoever
            # hits it looking in the wrong place entirely.
            if any(
                not getattr(conv, "is_root", True)
                for conv in self._conversation_source.dataset_metadata.conversations
            ):
                raise ValueError(
                    "No root conversations to schedule: every conversation in "
                    "this dataset is a DAG child, which the BranchOrchestrator "
                    "dispatches from its parent's SPAWN branch rather than the "
                    "schedule"
                )
            raise ValueError("No conversations with valid first-turn timestamps found")

        self._absolute_schedule.sort(key=lambda x: x.timestamp_ms)
        # Calculate schedule zero (dataset already filtered by loader)
        if self._config.auto_offset_timestamps:
            self._schedule_zero_ms = self._absolute_schedule[0].timestamp_ms
        elif self._config.fixed_schedule_start_offset is not None:
            self._schedule_zero_ms = float(self._config.fixed_schedule_start_offset)
        else:
            self._schedule_zero_ms = 0.0

        self.info(
            f"Built schedule with {len(self._absolute_schedule)} timestamps, "
            f"zero_ms={self._schedule_zero_ms:.0f}, "
            f"auto_offset={self._config.auto_offset_timestamps}"
        )

    async def execute_phase(self) -> None:
        """Execute absolute schedule: send first turns at precise timestamps.

        Note: Subsequent turns are handled by handle_credit_return.

        Raises:
            RuntimeError: If started_at_perf_ns is not set in the lifecycle
        """
        if self._lifecycle.started_at_perf_ns is None:
            raise RuntimeError("started_at_perf_ns is not set in the lifecycle")

        for entry in self._absolute_schedule:
            self._scheduler.schedule_at_perf_sec(
                self.schedule_target_perf_sec(entry.timestamp_ms),
                self._credit_issuer.issue_credit(entry.turn),
            )

    async def handle_credit_return(
        self,
        credit: Credit,
        *,
        error: str | None = None,
    ) -> None:
        """Handle credit return: dispatch next turn based on trace timing.

        ``error`` is accepted for protocol parity and ignored here.

        Calculates delay from timestamp_ms or delay_ms metadata, then issues
        credit immediately (delay=0) or schedules for later (delay>0).
        """
        if credit.is_final_turn:
            return

        # This contains the delay_ms or timestamp_ms for the next turn
        next_meta = self._conversation_source.get_next_turn_metadata(credit)
        # Pass next_meta so has_forks rides onto the continuation turn: the
        # sticky router defers parent-entry eviction until DAG children drain
        # (dropping it premature-evicts a fork-bearing parent's later turns).
        turn = TurnToSend.from_previous_credit(credit, next_meta)

        if credit.agent_depth > 0:
            if next_meta.timestamp_ms is not None:
                timer = self._issue_parked_child_continuation(turn, credit)
                if self._branch_orchestrator is not None:
                    self._branch_orchestrator.park_child_turn(
                        credit.x_correlation_id, timer
                    )
                self._scheduler.schedule_at_perf_sec(
                    self.schedule_target_perf_sec(next_meta.timestamp_ms),
                    timer,
                )
            elif next_meta.delay_ms is not None:
                timer = self._issue_parked_child_continuation(turn, credit)
                if self._branch_orchestrator is not None:
                    self._branch_orchestrator.park_child_turn(
                        credit.x_correlation_id, timer
                    )
                self._scheduler.schedule_later(
                    next_meta.delay_ms / MILLIS_PER_SECOND,
                    timer,
                )
            else:
                self._scheduler.execute_async(
                    self._issue_child_continuation_or_release(turn, credit)
                )
            return

        if next_meta.timestamp_ms is not None:
            self._scheduler.schedule_at_perf_sec(
                self.schedule_target_perf_sec(next_meta.timestamp_ms),
                self._credit_issuer.issue_credit(turn),
            )
        elif next_meta.delay_ms is not None:
            self._scheduler.schedule_later(
                next_meta.delay_ms / MILLIS_PER_SECOND,
                self._credit_issuer.issue_credit(turn),
            )
        else:
            self._scheduler.execute_async(
                self._credit_issuer.issue_credit(turn),
            )

    async def _issue_parked_child_continuation(
        self, turn: TurnToSend, child_returning_credit: Credit
    ) -> None:
        """Timer body for a delayed child continuation parked with the orchestrator.

        If ``PhaseRunner`` cancelled this timer at the sending cutoff, the
        orchestrator has already stopped the child, so nothing is dispatched.
        """
        if (
            self._branch_orchestrator is None
            or self._branch_orchestrator.try_claim_parked_child_turn(
                child_returning_credit.x_correlation_id
            )
        ):
            await self._issue_child_continuation_or_release(
                turn, child_returning_credit
            )

    async def _issue_child_continuation_or_release(
        self, turn: TurnToSend, child_returning_credit: Credit
    ) -> None:
        """Issue a child continuation turn, releasing it from join tracking on refusal."""
        result = ChildDispatchResult.normalize(
            await self._credit_issuer.dispatch_child_turn(turn)
        )
        if (
            result is ChildDispatchResult.REJECTED
            and self._branch_orchestrator is not None
        ):
            try:
                await self._branch_orchestrator.on_child_stopped(
                    child_returning_credit.x_correlation_id
                )
            except Exception as exc:
                self.warning(
                    f"on_child_stopped failed for x_correlation_id="
                    f"{child_returning_credit.x_correlation_id}: {exc!r}"
                )
