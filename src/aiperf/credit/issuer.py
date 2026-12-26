# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Credit issuer for credit lifecycle management.

Handles credit issuance with concurrency control and stop condition checking.

Key responsibilities:
- Acquire concurrency slots (session + prefill)
- Check stop conditions after slot acquisition
- Atomic credit numbering via progress tracker
- Create and send Credit to router
- Signal completion when final credit is issued
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from msgspec.structs import replace as _struct_replace

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.enums import CacheBustTarget, CreditPhase
from aiperf.common.phase import phase_runtime_key
from aiperf.credit.dispatch import ChildDispatchResult, TurnAdmission
from aiperf.credit.structs import Credit, TurnToSend
from aiperf.timing.replay_dependencies import ReplayIssueGate
from aiperf.timing.strategies.cache_bust import (
    WARMUP_ISOLATION_MARKER,
    WARMUP_ISOLATION_TARGETS,
)
from aiperf.timing.url_samplers import URLSelectionStrategyProtocol

if TYPE_CHECKING:
    from aiperf.credit.sticky_router import CreditRouterProtocol
    from aiperf.timing.branch_orchestrator import PendingBranchJoin
    from aiperf.timing.concurrency import ConcurrencyManager, PhaseRuntimeKey
    from aiperf.timing.conversation_source import SampledSession
    from aiperf.timing.phase.lifecycle import PhaseLifecycle
    from aiperf.timing.phase.progress_tracker import PhaseProgressTracker
    from aiperf.timing.phase.stop_conditions import StopConditionChecker
    from aiperf.timing.replay_dependencies import ReplayBarrierCoordinator
    from aiperf.timing.request_cancellation import RequestCancellationSimulator
    from aiperf.timing.session_tree import SessionTreeRegistry

    _SlotRelease = Callable[[PhaseRuntimeKey], None]
    _AsyncSlotSpec = tuple[bool, Callable[[], Awaitable[bool]], _SlotRelease]
    _SyncSlotSpec = tuple[bool, Callable[[], bool], _SlotRelease]


_logger = AIPerfLogger(__name__)


class CreditIssuer:
    """Issues credits with concurrency control and stop condition checking.

    Single point of contact for credit issuance operations:
    - Acquire concurrency slots (session on first turn, prefill on every turn)
    - Check stop conditions AFTER slot acquisition (prevents races)
    - Atomic credit numbering via progress tracker
    - Create and send Credit to router
    - Signal all_credits_sent_event when final credit is issued

    Concurrency contract:
    - Session slot: Acquired on first turn only
    - Prefill slot: Acquired on every turn
    - Slots are released on failure to maintain symmetry

    Used by timing strategies to issue credits without knowing about
    concurrency or routing internals.
    """

    def __init__(
        self,
        *,
        phase: CreditPhase,
        phase_index: int | None = None,
        profiling_index: int | None = None,
        phase_name: str | None = None,
        phase_kind: str | None = None,
        stop_checker: StopConditionChecker,
        progress: PhaseProgressTracker,
        concurrency_manager: ConcurrencyManager,
        credit_router: CreditRouterProtocol,
        cancellation_policy: RequestCancellationSimulator,
        lifecycle: PhaseLifecycle,
        url_selection_strategy: URLSelectionStrategyProtocol | None = None,
        session_tree_registry: SessionTreeRegistry | None = None,
        session_tree_registry_enabled: bool | None = None,
        replay_barrier: ReplayBarrierCoordinator | None = None,
        cache_bust_target: CacheBustTarget = CacheBustTarget.NONE,
        finite_replay: bool = False,
    ) -> None:
        """Initialize credit issuer.

        Args:
            phase: Phase enum (WARMUP or PROFILING).
            stop_checker: Evaluates stop conditions (can_send_any_turn, can_start_new_session).
            progress: Tracks credit progress (increment_sent, freeze_sent_counts).
            concurrency_manager: Manages concurrency slots (session + prefill).
            credit_router: Routes credits to workers.
            cancellation_policy: Determines cancellation delays.
            lifecycle: Phase lifecycle for timestamp data.
            url_selection_strategy: Optional URL selection strategy for multi-URL load
                balancing. If None, url_index will be None in credits.
            session_tree_registry: Optional per-tree session-slot ledger (agentic
                replay only). When set and this is the PROFILING phase, a session
                slot acquired for a root (or a lane credit) opens a tree so the
                slot is held until the whole tree drains. None elsewhere (legacy
                per-root-credit release).
        """
        self._phase = phase
        self._phase_index = phase_index
        self._profiling_index = profiling_index
        self._phase_name = phase_name
        self._phase_kind = phase_kind
        self._stop_checker = stop_checker
        self._progress = progress
        self._concurrency_manager = concurrency_manager
        self._credit_router = credit_router
        self._cancellation_policy = cancellation_policy
        self._lifecycle = lifecycle
        self._url_selection_strategy = url_selection_strategy
        # Tree accounting defaults to PROFILING-only (WARMUP keeps the legacy
        # in-flight teardown release), but ``session_tree_registry_enabled``
        # overrides that gate so accelerated agentic warmup -- which DOES open
        # trees and spawn descendants during WARMUP -- can engage it.
        self._session_tree_registry = (
            session_tree_registry
            if (
                session_tree_registry_enabled
                if session_tree_registry_enabled is not None
                else phase == CreditPhase.PROFILING
            )
            else None
        )
        self._cache_bust_target = cache_bust_target
        self._finite_replay = finite_replay
        self._issuing_stopped = False
        self._issuing_stopped_for_handoff = False
        self._on_handoff_deferred: Callable[[TurnToSend], None] | None = None
        self._max_tokens_override: int | None = None
        self._turn_admission: Callable[[TurnToSend], TurnAdmission | bool] | None = None
        self._send_pacer: Callable[[TurnToSend], Awaitable[None]] | None = None
        self._on_paced_turn_unsent: Callable[[TurnToSend], None] | None = None
        # Paced send task -> its turn, or None once the credit was handed to
        # the router (from then on the return path owns the turn's slots).
        self._paced_sends: dict[asyncio.Task[None], TurnToSend | None] = {}
        self.replay_gate = ReplayIssueGate(replay_barrier)

    def set_turn_admission(
        self, callback: Callable[[TurnToSend], TurnAdmission | bool]
    ) -> None:
        """Install a synchronous final admission check for every turn."""
        self._turn_admission = callback

    def set_send_pacer(
        self,
        callback: Callable[[TurnToSend], Awaitable[None]] | None,
        *,
        on_unsent: Callable[[TurnToSend], None] | None = None,
    ) -> None:
        """Install a hook awaited after admission and before a credit is
        numbered and sent (the agentic cache-pressure stage paces sends per
        lane with it). None removes the hook.

        ``on_unsent`` is called for a paced turn that never reaches the router
        (cancelled, failed, or issuance stopped while it waited), so the pacer
        can take back what it reserved for the turn and keep the turn.

        A waiting turn keeps the request and prefill slots it acquired at
        admission, so both limits count turns waiting on the pacer.
        """
        self._send_pacer = callback
        self._on_paced_turn_unsent = on_unsent

    def _turn_admission_result(self, turn: TurnToSend) -> TurnAdmission:
        """Run the optional final admission check."""
        callback = self._turn_admission
        if callback is None:
            return TurnAdmission.ADMIT
        return TurnAdmission.normalize(callback(turn))

    def set_max_tokens_override(self, max_tokens: int | None) -> None:
        """Override generation length for every subsequently issued credit."""
        self._max_tokens_override = max_tokens

    def set_handoff_deferred_callback(
        self, callback: Callable[[TurnToSend], None] | None
    ) -> None:
        """Install a callback that retains child or join turns deferred at a handoff cutoff.

        Called when a graceful phase handoff halts issuance (duration warmup via
        ``mark_sending_complete`` or request-count warmup reaching its cap
        without cancellation) and a ready child or join turn is deferred outside
        the replay barrier so the next phase still dispatches it. ``None``
        removes the hook.
        """
        self._on_handoff_deferred = callback

    def stop_issuing(self) -> None:
        """Refuse every subsequent root and child credit."""
        self._issuing_stopped = True
        self._issuing_stopped_for_handoff = False

    def mark_sending_complete(self) -> None:
        """Wake the phase runner after strategy-controlled issuance ends.

        Stops further issuance and sets ``all_credits_sent_event`` WITHOUT
        freezing the phase's sent counts. The sole caller is the accelerated
        cache-pressure warmup drain (``AgenticReplayStrategy._finish_accelerated_warmup``),
        whose paused DAG branches are handed off to profiling. Completion for
        that phase must flow through the in-flight==0 handoff path
        (``allows_pending_branch_handoff_after_sending_complete``), never the
        frozen-count ``check_all_returned_or_cancelled`` path: with the count
        left unfrozen, ``_final_requests_sent`` stays None so the count-based
        completion check stays inert on a phase that still has work to hand off.
        Use :meth:`signal_sending_complete` instead when the count path MUST
        finalize the phase (e.g. a zero-warmup-credit lane that dispatches
        nothing and would otherwise block forever on the event).
        """
        self.stop_issuing()
        self._issuing_stopped_for_handoff = True
        self._progress.all_credits_sent_event.set()

    @property
    def _phase_key(self) -> int | CreditPhase:
        return phase_runtime_key(self._phase, self._phase_index)

    def can_acquire_and_start_new_session(self) -> bool:
        """Check if a session slot can be acquired and a new session can be started."""
        return (
            self._concurrency_manager.session_slot_available(self._phase_key)
            and self._stop_checker.can_start_new_session()
        )

    def can_dispatch_child_turn(self) -> bool:
        """True if a DAG child turn would pass the stop checks right now.

        Side-effect free; ``--num-conversations`` and root sending-complete do
        not apply to children (see ``StopConditionChecker.can_send_dag_child_turn``).
        """
        return not self._issuing_stopped and self._stop_checker.can_send_child_turn()

    def can_dispatch_join(self, parent_agent_depth: int) -> bool:
        """True if a parent's gated (join) turn would pass the stop checks right now.

        Side-effect free mirror of ``_dispatch_join_turn_ready``'s gate, so the
        branch orchestrator can tell whether a think-time wait still precedes a
        turn that will be sent.
        """
        return not self._issuing_stopped and self._join_stop_check(parent_agent_depth)()

    def _join_stop_check(self, parent_agent_depth: int) -> Callable[[], bool]:
        # A nested (agent_depth > 0) join is reactive DAG work that must progress
        # past the root-sampler-done signal; a top-level join is a normal
        # continuation. Mirrors _issue_credit_ready's check selection.
        return (
            self._stop_checker.can_send_child_turn
            if parent_agent_depth > 0
            else self._stop_checker.can_send_any_turn
        )

    async def acquire_lane_credit(
        self,
        root_correlation_id: str | None,
        *,
        root_pending: bool,
        session_turns: int = 0,
    ) -> bool:
        """Acquire a session slot held by a trajectory LANE, not by a credit.

        Agentic replay dispatches one lane per ``--concurrency`` unit, but
        some lanes issue no slot-acquiring depth-0 root credit at PROFILING
        start: a rootless snapshot (the root's turns are all before t*, so
        only its background subagents remain) and a parent gated on a child
        join (deferred until its children complete). Such a lane holds one
        session slot directly so it still counts toward the configured
        concurrency, while its subagents/sidecars acquire none (``issue_credit``
        skips slot acquisition for ``agent_depth > 0``). No prefill slot is
        taken and nothing is sent on the wire.

        The acquired slot becomes the session TREE's slot: it opens a tree in
        the ``SessionTreeRegistry`` keyed by ``root_correlation_id`` and is
        released by the registry when the whole tree drains (not via a separate
        ``release_lane_credit`` call).

        Args:
            root_correlation_id: the lane's session-tree root id (the snapshot's
                shared parent_corr).
            root_pending: True for a gated parent (a root credit will still run
                its join turn and reach a terminal turn); False for a truly
                rootless lane (no root credit ever -- drains on its background
                subagents alone).
            session_turns: the gated parent's remaining turn count (num_turns -
                gated_turn_index). Only meaningful when ``root_pending`` is True:
                the gated parent's terminal turn WILL bump ``completed_sessions``,
                so the session is counted in ``sent_sessions`` here to keep the
                accounting symmetric (otherwise ``in_flight_sessions`` goes
                negative). A rootless lane (root_pending=False) bumps neither.

        Returns:
            True if the slot was acquired and ``can_start_new_session``
            allowed it, False otherwise.
        """
        acquired = await self._concurrency_manager.acquire_session_slot(
            self._phase_key, self._stop_checker.can_start_new_session
        )
        if not acquired:
            return False
        if self._session_tree_registry is not None and root_correlation_id is not None:
            self._session_tree_registry.open_tree(
                root_correlation_id, self._phase_key, root_pending=root_pending
            )
        # Count the gated parent's session AFTER acquiring its slot (so it does
        # not gate its own admission via can_start_new_session). A rootless lane
        # reaches no terminal root turn, so it must NOT be counted here.
        if root_pending and session_turns > 0:
            self._progress.account_lane_session(session_turns)
        return True

    def _open_session_tree(self, turn: TurnToSend) -> None:
        """Open a session tree for a root session-start credit just admitted.

        The slot is then held until the whole tree (root + every descendant)
        drains. No-op when tree accounting is not engaged (non-PROFILING /
        non-agentic). A root session start is always depth 0, so the tree root
        id is the root's own ``x_correlation_id``.
        """
        if self._session_tree_registry is not None:
            self._session_tree_registry.open_tree(
                turn.effective_root_correlation_id, self._phase_key, root_pending=True
            )

    def release_lane_credit(self) -> None:
        """Release a session slot directly (legacy / non-registry path).

        Retained for callers outside the ``SessionTreeRegistry`` flow; under the
        registry the lane credit's slot is released by the registry when the
        tree drains, so this is not called on that path.
        """
        self._concurrency_manager.release_session_slot(self._phase_key)

    def signal_sending_complete(self) -> None:
        """Mark the phase done sending and set the all-credits-sent event.

        Normally the progress tracker sets ``all_credits_sent_event`` when the
        sent count reaches ``total_expected_requests``. AGENTIC_REPLAY warmup
        sizes that cap to ``concurrency`` (an estimate) but may dispatch FEWER
        real warmup credits (e.g. a single-turn first trace whose t* precedes
        turn 0 yields zero warmup credits). Without an explicit signal the
        count path never reaches the cap and ``PhaseRunner._wait_for_sending_complete``
        blocks forever on the event. The strategy calls this once it has
        dispatched every warmup credit it will send (including none).
        """
        self._progress.freeze_sent_counts()
        self._progress.all_credits_sent_event.set()

    async def issue_credit(self, turn: TurnToSend) -> bool:
        """Issue credit with full precondition checking.

        Acquires necessary concurrency slots, increments counters,
        creates Credit struct, and sends to router.

        Returns:
            True if more credits can be sent.
            False if this was the final credit or couldn't acquire slots.

        Note:
            For root first turns (turn_index == 0, agent_depth == 0), acquires
            a session slot first. Root continuations and all DAG-child turns
            (``agent_depth > 0``) inherit the root's session slot and skip
            session-slot acquisition. Every non-``no_request`` turn acquires a
            request slot; all turns acquire a prefill slot. Slots are released
            automatically on failure.

        Flow:
            1. Acquire session slot (root first turn only)
            2. Acquire request slot (unless ``no_request``)
            3. Acquire prefill slot (all turns)
            4. Open session tree (root first turn only; after all slots succeed)
            5. Atomic numbering via increment_sent
            6. Calculate cancellation delay
            7. Create and send Credit
            8. If final credit: freeze counts + set event
        """
        gate = getattr(self, "replay_gate", ReplayIssueGate(None))
        return await gate.submit(turn, lambda: self._issue_credit_ready(turn))

    async def _acquire_slots(
        self, specs: list[_AsyncSlotSpec]
    ) -> list[_SlotRelease] | None:
        """Acquire an ordered slot chain (blocking), rolling back on failure.

        Each spec is ``(needs, acquire, release)``: ``needs`` gates whether the
        slot applies to this turn, ``await acquire()`` returns True on success,
        ``release(phase)`` frees it. On failure, or cancellation while waiting
        on a later slot, the slots already held are released in LIFO order
        before the failure propagates. Returns the held releases on success so
        the caller can roll them back if a later gate refuses the turn.
        """
        held: list[_SlotRelease] = []
        for needs, acquire, release in specs:
            if not needs:
                continue
            try:
                acquired = await acquire()
            except BaseException:
                self._release_held(held)
                raise
            if not acquired:
                self._release_held(held)
                return None
            held.append(release)
        return held

    def _try_acquire_slots(
        self, specs: list[_SyncSlotSpec]
    ) -> list[_SlotRelease] | None:
        """Non-blocking twin of :meth:`_acquire_slots` over the ``try_*`` acquires."""
        held: list[_SlotRelease] = []
        for needs, acquire, release in specs:
            if not needs:
                continue
            if not acquire():
                self._release_held(held)
                return None
            held.append(release)
        return held

    def _release_held(self, held: list[_SlotRelease]) -> None:
        for release in reversed(held):
            release(self._phase_key)

    async def _issue_credit_ready(self, turn: TurnToSend) -> bool:
        """Issue a turn whose recorded predecessor frontier is complete."""
        if self._issuing_stopped:
            return False

        # A session start is turn 0 OR an agentic mid-trace resume (flagged via
        # is_session_start, only emitted at a phase's initial dispatch).
        is_session_start = turn.turn_index == 0 or turn.is_session_start
        is_child = turn.agent_depth > 0

        # Select appropriate check function based on turn type.
        # - Root session starts need can_start_new_session (session-quota check).
        # - Root continuations use can_send_any_turn (finish existing sessions).
        # - DAG children use can_send_child_turn: bypasses only the
        #   ``is_sending_complete`` flag (root sampler done) while still
        #   honoring cancellation, duration timeout, and count limits.
        #   Children must progress past the root-sampler-done signal so
        #   the DAG can drain, but a user Ctrl-C or ``--benchmark-duration``
        #   elapse must still terminate children cleanly.
        if is_child:
            can_proceed_fn = self._stop_checker.can_send_child_turn
        else:
            can_proceed_fn = (
                self._stop_checker.can_start_new_session
                if is_session_start
                else self._stop_checker.can_send_any_turn
            )

        # Session: one slot per root conversation, acquired on its first credit in
        # the phase; DAG children inherit it. Request: one slot per wire request
        # (roots and children), released when the response returns; a no_request
        # virtual credit fires nothing on the wire and takes none. Prefill: one
        # slot per request, released at TTFT.
        cm = self._concurrency_manager
        needs_session_slot = is_session_start and not is_child
        held = await self._acquire_slots(
            [
                (
                    needs_session_slot,
                    lambda: cm.acquire_session_slot(
                        self._phase_key, self._stop_checker.can_start_new_session
                    ),
                    cm.release_session_slot,
                ),
                (
                    not turn.no_request,
                    lambda: cm.acquire_request_slot(self._phase_key, can_proceed_fn),
                    cm.release_request_slot,
                ),
                (
                    True,
                    lambda: cm.acquire_prefill_slot(self._phase_key, can_proceed_fn),
                    cm.release_prefill_slot,
                ),
            ]
        )
        if held is None:
            return False

        # DEFER and REJECT both release slots and return False here - this path
        # gives the caller no way to distinguish "retry me later" from
        # "terminal refusal". That's safe only because the sole deferring
        # callback wired today (AgenticReplayStrategy._admit_cache_warmup_turn)
        # records its own retry state (_quota_handoff_turns) before returning
        # DEFER, and replays it later via _pending_handoff_turns_by_root. A
        # future admission callback that relies on this method to signal
        # DEFER for it would have its deferred turns silently dropped with no
        # requeue and no cleanup - contrast with dispatch_child_turn(), which
        # does surface ChildDispatchResult.DEFERRED distinctly.
        if self._turn_admission_result(turn) is not TurnAdmission.ADMIT:
            self._release_held(held)
            return False

        # Register the tree before issuing so drain/teardown own the slot release.
        # Must not run before prefill succeeds.
        if needs_session_slot:
            self._open_session_tree(turn)

        return await self._issue_credit_internal(turn)

    async def try_issue_credit(self, turn: TurnToSend) -> bool | None:
        """Try to issue credit without blocking on concurrency slots.

        Non-blocking version of issue_credit for polling-based strategies.
        Returns immediately if slots aren't available.

        Args:
            turn: The turn to send.

        Returns:
            True: Credit issued, more credits can be sent.
            False: Credit issued but this was final, OR stop condition triggered.
            None: No slots available, credit NOT issued. Retry later.
        """
        is_session_start = turn.turn_index == 0 or turn.is_session_start
        is_child = turn.agent_depth > 0

        # See issue_credit for the rationale on these three cases.
        if is_child:
            can_proceed_fn = self._stop_checker.can_send_child_turn
        else:
            can_proceed_fn = (
                self._stop_checker.can_start_new_session
                if is_session_start
                else self._stop_checker.can_send_any_turn
            )

        # Check stop condition FIRST - distinguishes False from None
        if not can_proceed_fn():
            return False

        cm = self._concurrency_manager
        needs_session_slot = is_session_start and not is_child
        held = self._try_acquire_slots(
            [
                (
                    needs_session_slot,
                    lambda: cm.try_acquire_session_slot(
                        self._phase_key, can_proceed_fn
                    ),
                    cm.release_session_slot,
                ),
                (
                    not turn.no_request,
                    lambda: cm.try_acquire_request_slot(
                        self._phase_key, can_proceed_fn
                    ),
                    cm.release_request_slot,
                ),
                (
                    True,
                    lambda: cm.try_acquire_prefill_slot(
                        self._phase_key, can_proceed_fn
                    ),
                    cm.release_prefill_slot,
                ),
            ]
        )
        if held is None:
            return None  # No slot - credit not issued

        admission = self._turn_admission_result(turn)
        if admission is not TurnAdmission.ADMIT:
            self._release_held(held)
            # DEFER means not ready yet - retry later, not a stop condition.
            return None if admission is TurnAdmission.DEFER else False

        if needs_session_slot:
            self._open_session_tree(turn)

        return await self._issue_credit_internal(turn)

    async def _issue_credit_internal(self, turn: TurnToSend) -> bool:
        """Issue credit after slots are acquired. Mark as final if this was the final credit.

        With a send pacer installed the admitted turn is handed to a task that
        waits for the pacer and then sends; the caller (a credit-return
        handler or the branch orchestrator under its parent lock) never blocks
        on a lane slot. Without a pacer the send is inline as before.

        Returns:
            True if more credits can be sent, False if this was the final credit.
            With a pacer the result is always True: whether a credit is the
            final one is only known when its task sends it.
        """
        if self._send_pacer is None:
            return await self._send_admitted_turn(turn)
        task = asyncio.create_task(self._paced_send(turn))
        self._paced_sends[task] = turn
        task.add_done_callback(self._on_paced_send_done)
        return True

    async def _paced_send(self, turn: TurnToSend) -> None:
        assert self._send_pacer is not None
        await self._send_pacer(turn)
        # Issuance may have stopped while the turn waited for the pacer.
        if not self._issuing_stopped:
            await self._send_admitted_turn(turn)

    def _on_paced_send_done(self, task: asyncio.Task[None]) -> None:
        """Fail the phase on a failed paced send, as an inline send would, and
        give back the slots of a turn that never reached the router (a
        handed-off credit releases its slots on the return path)."""
        turn = self._paced_sends.pop(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            _logger.error(f"Paced credit send failed: {error!r}")
            self._progress.record_fatal_error(error)
            self._progress.all_credits_sent_event.set()
        if turn is not None:
            self._release_unsent_paced_turn(turn)

    def _release_admitted_turn_slots(self, turn: TurnToSend) -> None:
        if not turn.no_request:
            self._concurrency_manager.release_request_slot(self._phase_key)
        self._concurrency_manager.release_prefill_slot(self._phase_key)

    def _release_unsent_paced_turn(self, turn: TurnToSend) -> None:
        self._release_admitted_turn_slots(turn)
        if self._on_paced_turn_unsent is not None:
            self._on_paced_turn_unsent(turn)

    def cancel_paced_sends(self) -> int:
        """Cancel paced sends not yet handed to the router.

        Their slots are given back before this returns, so a caller can build
        on the result (the warmup handoff, a forced slot release) right away.
        """
        cancelled = 0
        for task, turn in self._paced_sends.items():
            if turn is None or task.done():
                continue
            self._paced_sends[task] = None
            task.cancel()
            self._release_unsent_paced_turn(turn)
            cancelled += 1
        return cancelled

    async def _send_admitted_turn(self, turn: TurnToSend) -> bool:
        if self._max_tokens_override is not None:
            turn = _struct_replace(turn, max_tokens_override=self._max_tokens_override)
        credit_index, is_final_credit = self._progress.increment_sent(turn)

        cancel_after_ns = self._cancellation_policy.next_cancellation_delay_ns(
            turn, self._phase
        )
        issued_at_ns = self._lifecycle.now_ns()

        # Get URL index from strategy (for multi-URL load balancing).
        # Only advance the round-robin when a session starts (turn 0 or a
        # mid-trace resume). Continuations reuse the url_index stored in the
        # worker's UserSession.
        is_session_start = turn.turn_index == 0 or turn.is_session_start
        url_index = (
            self._url_selection_strategy.next_url_index()
            if self._url_selection_strategy and is_session_start
            else None
        )

        cache_bust_marker = turn.cache_bust_marker
        cache_bust_target_for_credit = turn.cache_bust_target
        if self._cache_bust_target in WARMUP_ISOLATION_TARGETS:
            cache_bust_target_for_credit = self._cache_bust_target
            cache_bust_marker = (
                WARMUP_ISOLATION_MARKER if self._phase == CreditPhase.WARMUP else None
            )

        credit = Credit(
            id=credit_index,
            phase=self._phase,
            phase_index=self._phase_index,
            profiling_index=self._profiling_index,
            phase_name=self._phase_name,
            phase_kind=self._phase_kind,
            conversation_id=turn.conversation_id,
            x_correlation_id=turn.x_correlation_id,
            turn_index=turn.turn_index,
            num_turns=turn.num_turns,
            issued_at_ns=issued_at_ns,
            finite_replay=self._finite_replay,
            cancel_after_ns=cancel_after_ns,
            url_index=url_index,
            agent_depth=turn.agent_depth,
            parent_correlation_id=turn.parent_correlation_id,
            root_correlation_id=turn.root_correlation_id,
            counts_toward_phase_target=turn.counts_toward_phase_target,
            has_forks=turn.has_forks,
            no_request=turn.no_request,
            branch_mode=turn.branch_mode,
            cache_bust_marker=cache_bust_marker,
            cache_bust_target=cache_bust_target_for_credit,
            max_tokens_override=turn.max_tokens_override,
        )

        self.replay_gate.register_credit(credit)
        try:
            await self._credit_router.send_credit(credit=credit)
        except BaseException:
            self.replay_gate.unregister_credit(credit)
            # send_credit does not suspend, so an exception from it always means the
            # credit never reached a worker.
            # A paced send's slots are released by _on_paced_send_done instead.
            if asyncio.current_task() not in self._paced_sends:
                self._release_admitted_turn_slots(turn)
            raise
        if self._paced_sends and (task := asyncio.current_task()) in self._paced_sends:
            self._paced_sends[task] = None
        await self.replay_gate.observe_issued(credit)
        if is_final_credit:
            if self._finite_replay:
                raise RuntimeError("Finite replay cannot issue a capped final credit")
            self._progress.freeze_sent_counts()
            self._progress.all_credits_sent_event.set()

        return not is_final_credit

    async def dispatch_first_turn(
        self,
        sampled_session: SampledSession,
        on_refused: Callable[[], Awaitable[None]] | None = None,
    ) -> ChildDispatchResult:
        """Dispatch the first turn of a mid-run DAG child session.

        Thin wrapper around ``dispatch_child_turn`` that builds the
        first ``TurnToSend`` from the sampled session.
        """
        return await self.dispatch_child_turn(
            sampled_session.build_first_turn(), on_refused=on_refused
        )

    async def dispatch_child_turn(
        self,
        turn: TurnToSend,
        on_refused: Callable[[], Awaitable[None]] | None = None,
    ) -> ChildDispatchResult:
        """Dispatch a DAG child turn (first or continuation).

        ``DEFERRED`` means the turn is retained by a replay barrier or phase
        handoff, so callers must preserve its orchestrator bookkeeping.
        ``REJECTED`` is terminal and permits callers to drain that bookkeeping.

        We avoid the overloaded ``issue_credit`` / ``try_issue_credit``
        False (which conflates "gate refused, not issued" with "issued,
        was final credit") by inlining the child issuance path here:
        gate check, blocking request and prefill slot acquisition, then
        ``_issue_credit_internal``. Children skip session-slot
        acquisition because they inherit the parent's slot.

        Prefill saturation is backpressure, not a reason to discard a child.
        This matters for fan-out: with a prefill limit of one, a non-blocking
        attempt would send the first sibling and permanently truncate every
        other sibling spawned in the same gather.
        """
        gate = getattr(self, "replay_gate", ReplayIssueGate(None))
        return await gate.submit(
            turn,
            lambda: self._dispatch_child_turn_ready(turn),
            child_refusal_cleanup=True,
            on_refused=on_refused,
            retained_result=ChildDispatchResult.DEFERRED,
        )

    async def _acquire_request_and_prefill(
        self, turn: TurnToSend, can_proceed_fn: Callable[[], bool]
    ) -> list[_SlotRelease] | None:
        """Blocking request-then-prefill acquisition for inherited-session turns.

        Children and joins inherit the root's session slot, so only the request
        and prefill slots apply. Waiting is backpressure: temporary saturation
        must not delete sibling branches or a pending join.
        """
        cm = self._concurrency_manager
        return await self._acquire_slots(
            [
                (
                    not turn.no_request,
                    lambda: cm.acquire_request_slot(self._phase_key, can_proceed_fn),
                    cm.release_request_slot,
                ),
                (
                    True,
                    lambda: cm.acquire_prefill_slot(self._phase_key, can_proceed_fn),
                    cm.release_prefill_slot,
                ),
            ]
        )

    def _should_defer_for_handoff(
        self, stop_check: Callable[[], bool] | None = None
    ) -> bool:
        """True when issuance halted for a graceful handoff rather than cancel or hard stop."""
        if getattr(self, "_on_handoff_deferred", None) is None:
            return False
        if self._lifecycle.was_cancelled:
            return False
        if self._issuing_stopped:
            return self._issuing_stopped_for_handoff
        check = (
            stop_check
            if stop_check is not None
            else self._stop_checker.can_send_child_turn
        )
        return not check()

    def _defer_child_for_handoff(self, turn: TurnToSend) -> ChildDispatchResult:
        """Retain a child or join turn deferred at a graceful handoff cutoff."""
        if self._on_handoff_deferred is not None:
            self._on_handoff_deferred(turn)
        return ChildDispatchResult.DEFERRED

    async def _dispatch_child_turn_ready(self, turn: TurnToSend) -> ChildDispatchResult:
        """Dispatch a child after its recorded predecessor frontier completes."""
        if self._should_defer_for_handoff():
            return self._defer_child_for_handoff(turn)
        if not self.can_dispatch_child_turn():
            return ChildDispatchResult.REJECTED
        can_proceed_fn = self._stop_checker.can_send_child_turn
        held = await self._acquire_request_and_prefill(turn, can_proceed_fn)
        if held is None:
            if self._should_defer_for_handoff():
                return self._defer_child_for_handoff(turn)
            return ChildDispatchResult.REJECTED
        if self._should_defer_for_handoff():
            self._release_held(held)
            return self._defer_child_for_handoff(turn)
        if not self.can_dispatch_child_turn():
            self._release_held(held)
            return ChildDispatchResult.REJECTED
        admission = self._turn_admission_result(turn)
        if admission is not TurnAdmission.ADMIT:
            self._release_held(held)
            if admission is TurnAdmission.DEFER:
                return ChildDispatchResult.DEFERRED
            return ChildDispatchResult.REJECTED
        if turn.counts_toward_phase_target:
            turn = _struct_replace(turn, counts_toward_phase_target=False)
        await self._issue_credit_internal(turn)
        return ChildDispatchResult.ISSUED

    async def dispatch_join_turn(
        self, pending: PendingBranchJoin
    ) -> ChildDispatchResult:
        """Dispatch a parent's gated turn after all its children complete.

        The parent already holds a session slot (acquired at turn_index=0);
        the gated turn has turn_index > 0, so ``issue_credit``'s session-slot
        acquisition is naturally skipped. The join takes its own request slot
        (unless ``no_request``) and a prefill slot, both via the blocking
        acquire path, matching ``dispatch_child_turn``. Saturation is
        backpressure, not a reason to permanently drop the join.

        Cache-bust propagation:
            The TurnToSend constructed here re-applies the parent's
            ``cache_bust_marker`` / ``cache_bust_target`` captured on the
            ``PendingBranchJoin`` at suspend time. Without this, turn k+1
            (the join turn) would dispatch with no marker while turns 0..k
            carried one, breaking per-session cache-bust uniqueness for
            multi-turn parents under DAG joins.

        Stop-condition interaction: when the stop check refuses without a
        graceful handoff callback active, the credit is NOT issued and the
        orchestrator increments ``BranchStats.joins_suppressed``. Under a
        graceful handoff cutoff with ``set_handoff_deferred_callback`` set,
        the join turn is retained via the callback and returns ``DEFERRED``.

        Returns:
            The join's explicit dispatch disposition. Replay-barrier retention
            transfers ownership to the replay gate and normalizes to
            ``ISSUED``; admission deferral remains ``DEFERRED`` so the branch
            orchestrator can preserve the pending join for phase handoff.
        """
        assert pending.gated_turn_index is not None, (
            "dispatch_join_turn called without a gated_turn_index"
        )
        turn = TurnToSend(
            conversation_id=pending.parent_conversation_id,
            x_correlation_id=pending.parent_x_correlation_id,
            turn_index=pending.gated_turn_index,
            num_turns=pending.parent_num_turns,
            agent_depth=pending.parent_agent_depth,
            parent_correlation_id=pending.parent_parent_correlation_id,
            # A nested parent (itself a DAG child, agent_depth > 0) resuming its
            # gated turn is reactive DAG work spawned after root sampling, so it
            # must NOT count toward the phase target (mirrors dispatch_child_turn
            # stripping the flag). Only a top-level parent's join turn is part of
            # the sampled root plan and counts.
            counts_toward_phase_target=pending.parent_agent_depth == 0,
            has_forks=pending.parent_has_forks_on_gated_turn,
            no_request=pending.parent_no_request_on_gated_turn,
            branch_mode=pending.parent_branch_mode,
            cache_bust_marker=pending.parent_cache_bust_marker,
            cache_bust_target=pending.parent_cache_bust_target,
        )
        gate = getattr(self, "replay_gate", ReplayIssueGate(None))
        # Unlike children, a barrier-retained join must not report DEFERRED: the
        # orchestrator would re-store it in _active_joins, pinning the parent's
        # slot and handing it off as both blocked and barrier-pending.
        result = await gate.submit(turn, lambda: self._dispatch_join_turn_ready(turn))
        return ChildDispatchResult.normalize(result)

    async def _dispatch_join_turn_ready(self, turn: TurnToSend) -> ChildDispatchResult:
        """Issue a parent's gated (join) turn once its frontier is complete.

        A join turn is a parent continuation (``turn_index > 0``): it inherits
        the root's session slot (no session-slot acquisition) and takes its own
        request and prefill slots. The final-credit bookkeeping (freeze counts +
        done event) still runs inside ``_issue_credit_internal``.
        """
        can_proceed_fn = self._join_stop_check(turn.agent_depth)
        if self._should_defer_for_handoff(stop_check=can_proceed_fn):
            return self._defer_child_for_handoff(turn)
        if not self.can_dispatch_join(turn.agent_depth):
            return ChildDispatchResult.REJECTED
        held = await self._acquire_request_and_prefill(turn, can_proceed_fn)
        if held is None:
            if self._should_defer_for_handoff(stop_check=can_proceed_fn):
                return self._defer_child_for_handoff(turn)
            return ChildDispatchResult.REJECTED
        if self._should_defer_for_handoff(stop_check=can_proceed_fn):
            self._release_held(held)
            return self._defer_child_for_handoff(turn)
        if not self.can_dispatch_join(turn.agent_depth):
            self._release_held(held)
            return ChildDispatchResult.REJECTED
        admission = self._turn_admission_result(turn)
        if admission is not TurnAdmission.ADMIT:
            self._release_held(held)
            if admission is TurnAdmission.DEFER:
                return ChildDispatchResult.DEFERRED
            return ChildDispatchResult.REJECTED
        await self._issue_credit_internal(turn)
        return ChildDispatchResult.ISSUED

    async def abort_session(self, x_correlation_id: str) -> None:
        """Abort an in-flight session (FORK/SPAWN parent or orphan).

        Currently a no-op: the credit-return slot-release path covers every
        reachable case under the current orchestrator. This method exists so
        the orchestrator's ``hasattr(self._issuer, "abort_session")`` guard
        resolves; under ``AIPERF_DAG_FAIL_FAST=true`` the orchestrator calls
        this when a child errors and the parent / orphan siblings must be torn
        down.

        If implemented in the future, the contract is:

        - Cancel any in-flight credit for ``x_correlation_id`` (via the router).
        - Release the session slot (do NOT release sibling sessions' slots).
        - Be idempotent -- orchestrator calls it once per session, but errors
          mid-tear-down may re-enter.
        - Be exception-safe -- orchestrator does not retry.
        """
        return None
