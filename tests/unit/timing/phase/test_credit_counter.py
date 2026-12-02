# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from pytest import param

from aiperf.common.enums import CreditPhase
from aiperf.credit.structs import TurnToSend
from aiperf.plugin.enums import TimingMode
from aiperf.timing.config import CreditPhaseConfig
from aiperf.timing.phase.credit_counter import CreditCounter


def cfg(
    reqs: int | None = None, sessions: int | None = None, dur: float | None = None
) -> CreditPhaseConfig:
    return CreditPhaseConfig(
        phase=CreditPhase.PROFILING,
        timing_mode=TimingMode.REQUEST_RATE,
        total_expected_requests=reqs,
        expected_num_sessions=sessions,
        expected_duration_sec=dur,
    )


def turn(
    conv: str = "c1",
    idx: int = 0,
    num: int = 1,
    corr: str = "x1",
    no_request: bool = False,
) -> TurnToSend:
    return TurnToSend(
        conversation_id=conv,
        turn_index=idx,
        num_turns=num,
        x_correlation_id=corr,
        no_request=no_request,
    )


class TestCreditCounter:
    def test_initial_state(self) -> None:
        c = CreditCounter(cfg())
        # All progress counters start at zero
        assert c.requests_sent == 0
        assert c.requests_completed == 0
        assert c.requests_cancelled == 0
        assert c.request_errors == 0
        assert c.sent_sessions == 0
        assert c.completed_sessions == 0
        assert c.cancelled_sessions == 0
        assert c.total_session_turns == 0
        assert c.prefills_released == 0
        # Derived counters also zero
        assert c.in_flight == 0
        assert c.in_flight_sessions == 0
        assert c.in_flight_prefills == 0
        # Final counts are None until frozen
        assert c.final_requests_sent is None
        assert c.final_requests_completed is None
        assert c.final_requests_cancelled is None
        assert c.final_request_errors is None
        assert c.final_sent_sessions is None
        assert c.final_completed_sessions is None
        assert c.final_cancelled_sessions is None

    def test_increment_sent_returns_sequential_index(self) -> None:
        c = CreditCounter(cfg())
        for i in range(10):
            idx, _ = c.increment_sent(turn(idx=0))
            assert idx == i
        assert c.requests_sent == 10

    def test_first_turn_increments_session(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn(idx=0, num=3))
        assert c.sent_sessions == 1 and c.total_session_turns == 3
        c.increment_sent(turn(idx=1, num=3))
        c.increment_sent(turn(idx=2, num=3))
        assert c.sent_sessions == 1 and c.requests_sent == 3

    def test_total_session_turns_accumulates(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn(idx=0, num=3))
        c.increment_sent(turn(idx=1, num=3))
        c.increment_sent(turn(idx=2, num=3))
        c.increment_sent(turn(idx=0, num=5))
        assert c.total_session_turns == 8

    # fmt: off
    @pytest.mark.parametrize("reqs,expected_finals", [(3, [False, False, True]), (1, [True])])
    def test_final_when_request_count_reached(self, reqs: int, expected_finals: list[bool]) -> None:
        c = CreditCounter(cfg(reqs=reqs))
        for exp in expected_finals:
            _, is_final = c.increment_sent(turn())
            assert is_final == exp
    # fmt: on

    def test_not_final_without_request_limit(self) -> None:
        c = CreditCounter(cfg(reqs=None))
        for _ in range(100):
            _, is_final = c.increment_sent(turn())
            assert not is_final

    def test_final_when_sessions_complete(self) -> None:
        c = CreditCounter(cfg(sessions=2))
        finals = []
        for _ in range(2):
            for t in range(2):
                _, f = c.increment_sent(turn(idx=t, num=2))
                finals.append(f)
        assert finals == [False, False, False, True]

    def test_not_final_until_all_session_turns_sent(self) -> None:
        c = CreditCounter(cfg(sessions=2))
        c.increment_sent(turn(idx=0, num=3))
        c.increment_sent(turn(idx=0, num=2))
        c.increment_sent(turn(idx=1, num=3))
        c.increment_sent(turn(idx=1, num=2))
        _, is_final = c.increment_sent(turn(idx=2, num=3))
        assert is_final

    def test_increment_returned_completed(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn())
        c.increment_returned(is_final_turn=False, cancelled=False)
        assert c.requests_completed == 1 and c.requests_cancelled == 0

    def test_increment_returned_cancelled(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn())
        c.increment_returned(is_final_turn=False, cancelled=True)
        assert c.requests_cancelled == 1 and c.requests_completed == 0

    def test_increment_returned_final_turn_increments_session(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn(idx=0, num=2))
        c.increment_sent(turn(idx=1, num=2))
        c.increment_returned(is_final_turn=False, cancelled=False)
        assert c.completed_sessions == 0
        c.increment_returned(is_final_turn=True, cancelled=False)
        assert c.completed_sessions == 1

    def test_increment_returned_cancelled_session(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn(idx=0, num=1))
        c.increment_returned(is_final_turn=True, cancelled=True)
        assert c.cancelled_sessions == 1 and c.completed_sessions == 0

    def test_increment_returned_errored_bumps_request_errors(self) -> None:
        """A request that returns with an error (non-cancelled) increments
        ``_request_errors``. Without this, fault-injected runs logged
        ``errors=0`` at phase-complete while the aggregate JSON correctly
        recorded the failures — the log line was lying.
        """
        c = CreditCounter(cfg())
        c.increment_sent(turn())
        c.increment_returned(is_final_turn=False, cancelled=False, errored=True)
        # Errored requests still count as "returned" (not "cancelled") to
        # preserve the all-returned invariant, but ALSO bump the error counter.
        assert c.requests_completed == 1
        assert c.requests_cancelled == 0
        assert c.request_errors == 1

    def test_increment_returned_cancelled_with_error_flag_does_not_double_count(
        self,
    ) -> None:
        """A cancelled return that also carries an error message counts as
        cancelled (not completed) and does NOT bump request_errors —
        cancellation is the dominant signal for the cancelled path.
        """
        c = CreditCounter(cfg())
        c.increment_sent(turn())
        c.increment_returned(is_final_turn=False, cancelled=True, errored=True)
        assert c.requests_cancelled == 1
        assert c.requests_completed == 0
        assert c.request_errors == 0

    def test_increment_returned_errored_freezes_into_final_errors(self) -> None:
        """Final-error count is the frozen snapshot of request_errors at
        phase-complete time; the phase-complete log reads from this value.
        """
        c = CreditCounter(cfg())
        for _ in range(3):
            c.increment_sent(turn())
        c.increment_returned(is_final_turn=False, cancelled=False, errored=True)
        c.increment_returned(is_final_turn=False, cancelled=False, errored=True)
        c.increment_returned(is_final_turn=False, cancelled=False, errored=False)
        c.freeze_sent_counts()
        c.freeze_completed_counts()
        assert c.final_request_errors == 2

    def test_increment_returned_all_done(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn())
        c.increment_sent(turn())
        c.freeze_sent_counts()
        assert not c.increment_returned(is_final_turn=False, cancelled=False)
        assert c.increment_returned(is_final_turn=True, cancelled=False)

    def test_in_flight_tracking(self) -> None:
        c = CreditCounter(cfg())
        for _ in range(3):
            c.increment_sent(turn())
        assert c.in_flight == 3
        c.increment_returned(is_final_turn=False, cancelled=False)
        assert c.in_flight == 2
        c.increment_returned(is_final_turn=False, cancelled=True)
        assert c.in_flight == 1

    def test_in_flight_sessions(self) -> None:
        c = CreditCounter(cfg())
        for x in "abc":
            c.increment_sent(turn(conv=x, idx=0, num=2))
        assert c.in_flight_sessions == 3
        c.increment_sent(turn(conv="a", idx=1, num=2))
        c.increment_returned(is_final_turn=False, cancelled=False)
        c.increment_returned(is_final_turn=True, cancelled=False)
        assert c.in_flight_sessions == 2
        c.increment_returned(is_final_turn=True, cancelled=True)
        assert c.in_flight_sessions == 1

    def test_in_flight_prefills(self) -> None:
        c = CreditCounter(cfg())
        for _ in range(3):
            c.increment_sent(turn())
        assert c.in_flight_prefills == 3
        c.increment_prefill_released()
        c.increment_prefill_released()
        c.increment_prefill_released()
        assert c.in_flight_prefills == 0

    def test_freeze_sent_counts(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn(idx=0, num=3))
        c.increment_sent(turn(idx=1, num=3))
        c.freeze_sent_counts()
        assert c.final_requests_sent == 2 and c.final_sent_sessions == 1
        c.increment_sent(turn(idx=2, num=3))
        assert c.final_requests_sent == 2 and c.requests_sent == 3

    def test_freeze_sent_counts_tracks_post_freeze_dag_child_sends(self) -> None:
        c = CreditCounter(cfg(sessions=1))
        _, is_final = c.increment_sent(turn(conv="root", idx=0, num=1, corr="r1"))
        assert is_final
        c.freeze_sent_counts()
        assert c.final_requests_sent == 1

        # Preserved/reactive DAG child wire requests sent after root-quota freeze
        # must extend final_requests_sent so returned checks wait for them.
        c.increment_sent(
            TurnToSend(
                conversation_id="child-a",
                turn_index=0,
                num_turns=1,
                x_correlation_id="ca",
                agent_depth=1,
                counts_toward_phase_target=False,
            )
        )
        c.increment_sent(
            TurnToSend(
                conversation_id="child-b",
                turn_index=0,
                num_turns=1,
                x_correlation_id="cb",
                agent_depth=1,
                counts_toward_phase_target=False,
            )
        )
        # Request-free virtual child turns still do not bump either counter.
        c.increment_sent(
            TurnToSend(
                conversation_id="nested-orch",
                turn_index=0,
                num_turns=1,
                x_correlation_id="co",
                agent_depth=1,
                no_request=True,
                counts_toward_phase_target=False,
            )
        )
        assert c.requests_sent == 3
        assert c.final_requests_sent == 3

        assert not c.increment_returned(is_final_turn=True, cancelled=False)
        assert not c.increment_returned(
            is_final_turn=True, cancelled=False, is_child=True
        )
        assert c.increment_returned(is_final_turn=True, cancelled=True, is_child=True)

    def test_freeze_completed_counts(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn(idx=0, num=2))
        c.increment_sent(turn(idx=1, num=2))
        c.freeze_sent_counts()
        c.increment_returned(is_final_turn=False, cancelled=False)
        c.freeze_completed_counts()
        assert (
            c.final_requests_completed == 1
            and c.final_requests_cancelled == 0
            and c.final_completed_sessions == 0
        )

    def test_check_all_returned_requires_frozen(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn())
        c.increment_returned(is_final_turn=True, cancelled=False)
        assert not c.check_all_returned_or_cancelled()
        c.increment_sent(turn())
        c.freeze_sent_counts()
        assert not c.check_all_returned_or_cancelled()
        c.increment_returned(is_final_turn=True, cancelled=False)
        assert c.check_all_returned_or_cancelled()

    def test_single_session_single_turn_is_final(self) -> None:
        c = CreditCounter(cfg(sessions=1))
        _, is_final = c.increment_sent(turn(idx=0, num=1))
        assert is_final

    def test_mixed_completed_and_cancelled_with_all_done_check(self) -> None:
        c = CreditCounter(cfg())
        for _ in range(5):
            c.increment_sent(turn())
        c.freeze_sent_counts()
        c.increment_returned(is_final_turn=False, cancelled=False)
        c.increment_returned(is_final_turn=False, cancelled=False)
        c.increment_returned(is_final_turn=False, cancelled=True)
        c.increment_returned(is_final_turn=False, cancelled=True)
        assert c.requests_completed == 2
        assert c.requests_cancelled == 2
        assert not c.check_all_returned_or_cancelled()
        c.increment_returned(is_final_turn=True, cancelled=False)
        assert c.check_all_returned_or_cancelled()


class TestNoRequestAccounting:
    """A ``no_request`` orchestrator credit is a virtual root session: it
    counts toward ``--num-conversations`` but fires no HTTP request, so it
    must not advance ``requests_sent`` or the ``--request-count`` cap.
    """

    def test_no_request_root_bumps_session_not_request(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn(idx=0, num=1, no_request=True))
        assert c.sent_sessions == 1
        assert c.total_session_turns == 1
        assert c.requests_sent == 0

    def test_no_request_does_not_advance_request_cap(self) -> None:
        c = CreditCounter(cfg(reqs=1))
        _, is_final = c.increment_sent(turn(idx=0, num=1, no_request=True))
        assert not is_final
        assert c.requests_sent == 0

    def test_normal_credit_still_bumps_request(self) -> None:
        c = CreditCounter(cfg())
        c.increment_sent(turn(idx=0, num=1, no_request=False))
        assert c.requests_sent == 1
        assert c.sent_sessions == 1

    def test_mixed_orchestrator_and_normal_sequence(self) -> None:
        c = CreditCounter(cfg())
        # 1 orchestrator (no_request root) + 2 normal single-turn roots.
        c.increment_sent(turn(conv="orch", idx=0, num=1, no_request=True))
        c.increment_sent(turn(conv="a", idx=0, num=1))
        c.increment_sent(turn(conv="b", idx=0, num=1))
        assert c.sent_sessions == 3
        assert c.requests_sent == 2


class TestCreditIdUniqueness:
    """``credit_index`` (which becomes ``Credit.id``) must be unique per
    dispatched credit even though a ``no_request`` credit does not bump
    ``requests_sent``. It keys live in-flight tracking (worker
    ``credit_tasks``, sticky-router ``active_credit_ids``, adaptive-scale
    windows), so a collision would clobber a concurrently in-flight credit.
    """

    def test_no_request_then_real_credit_get_distinct_ids(self) -> None:
        c = CreditCounter(cfg())
        # A no_request orchestrator credit followed by a real credit: both
        # would collide on id if the index were sourced from requests_sent
        # (which the no_request credit does not advance).
        idx_no_req, _ = c.increment_sent(turn(conv="orch", idx=0, no_request=True))
        idx_real, _ = c.increment_sent(turn(conv="a", idx=0))
        assert idx_no_req != idx_real
        # Y8 rule preserved: only the real credit counts as a request.
        assert c.requests_sent == 1

    def test_all_dispatched_credits_get_distinct_ids(self) -> None:
        c = CreditCounter(cfg())
        turns = [
            turn(conv="orch", idx=0, no_request=True),
            turn(conv="a", idx=0),
            turn(conv="orch2", idx=0, no_request=True),
            turn(conv="b", idx=0),
        ]
        ids = [c.increment_sent(t)[0] for t in turns]
        assert ids == [0, 1, 2, 3]
        assert len(set(ids)) == len(ids)
        # Only the two real credits advanced the billable counter.
        assert c.requests_sent == 2


def test_progress_record_fatal_error_stores_and_unblocks():
    from aiperf.timing.phase.progress_tracker import PhaseProgressTracker

    progress = PhaseProgressTracker(cfg())
    assert progress.fatal_error is None
    assert not progress.all_credits_returned_event.is_set()
    err = RuntimeError("control node failed")
    progress.record_fatal_error(err)
    assert progress.fatal_error is err
    assert progress.all_credits_returned_event.is_set()
    # Only the first error is kept.
    progress.record_fatal_error(RuntimeError("second"))
    assert progress.fatal_error is err


def test_no_request_child_credit_does_not_bump_sent_counter():
    """Nested-orchestrator hang regression: an orchestrator spawning another
    orchestrator makes the inner spine's turns BOTH no_request AND agent_depth>0.
    Such a request-free child must NOT bump the wire-request counter -- its
    virtual return skips _requests_completed, so bumping sent would leave
    sent != completed forever and hang the phase with no error."""
    c = CreditCounter(cfg())
    child = TurnToSend(
        conversation_id="c",
        turn_index=0,
        num_turns=1,
        x_correlation_id="x",
        no_request=True,
        agent_depth=1,
    )
    c.increment_sent(child)
    assert c.requests_sent == 0  # request-free child: not counted as sent
    # Its virtual return likewise skips completed -> counters stay balanced.
    c.increment_returned(True, False, is_child=True, no_request=True)
    assert c.requests_completed == 0

    # A real child still bumps both sides.
    real = TurnToSend(
        conversation_id="c",
        turn_index=0,
        num_turns=1,
        x_correlation_id="y",
        no_request=False,
        agent_depth=1,
    )
    c.increment_sent(real)
    assert c.requests_sent == 1


class TestEndSessionEarly:
    def test_end_session_early_counts_and_removes_skipped_turns(self) -> None:
        c = CreditCounter(cfg(sessions=2))
        c.increment_sent(turn(idx=0, num=3, corr="a"))
        assert c.end_session_early(skipped_turns=2) is False
        assert c.sessions_ended_on_truncation == 1
        assert c.turns_skipped_on_truncation == 2
        assert c.total_session_turns == 1

    def test_end_session_early_last_pending_session_completes_sending(self) -> None:
        c = CreditCounter(cfg(sessions=2))
        c.increment_sent(turn(idx=0, num=2, corr="a"))
        c.increment_sent(turn(idx=1, num=2, corr="a"))
        _, is_final = c.increment_sent(turn(idx=0, num=3, corr="b"))
        assert is_final is False
        assert c.end_session_early(skipped_turns=2) is True

    @pytest.mark.parametrize(
        "config",
        [
            param(cfg(reqs=10), id="request_count"),
        ],
    )  # fmt: skip
    def test_end_session_early_without_session_target_never_completes_sending(
        self, config: CreditPhaseConfig
    ) -> None:
        c = CreditCounter(config)
        c.increment_sent(turn(idx=0, num=3))
        assert c.end_session_early(skipped_turns=2) is False

    def test_end_session_early_after_sent_counts_frozen_returns_false(self) -> None:
        c = CreditCounter(cfg(sessions=1))
        c.increment_sent(turn(idx=0, num=3))
        c.freeze_sent_counts()
        assert c.end_session_early(skipped_turns=2) is False

    @pytest.mark.parametrize(
        "config,freeze",
        [
            param(cfg(reqs=1), False, id="request_cap_reached"),
            param(cfg(dur=5.0), True, id="sending_complete"),
        ],
    )  # fmt: skip
    def test_end_session_early_after_sending_stops_not_attributed_to_truncation(
        self, config: CreditPhaseConfig, freeze: bool
    ) -> None:
        c = CreditCounter(config)
        c.increment_sent(turn(idx=0, num=3))
        if freeze:
            c.freeze_sent_counts()
        c.end_session_early(skipped_turns=2)
        assert c.sessions_ended_on_truncation == 0
        assert c.turns_skipped_on_truncation == 0
        assert c.total_session_turns == 1

    def test_end_session_early_back_to_back_returns_share_remaining_budget(
        self,
    ) -> None:
        c = CreditCounter(cfg(reqs=6))
        for i in range(5):
            c.increment_sent(turn(idx=0, num=3, corr=f"s{i}"))
        c.end_session_early(skipped_turns=2)
        c.end_session_early(skipped_turns=2)
        assert c.sessions_ended_on_truncation == 1
        assert c.turns_skipped_on_truncation == 1

    def test_end_session_early_replacement_sends_release_reserved_budget(
        self,
    ) -> None:
        c = CreditCounter(cfg(reqs=20))
        for i in range(4):
            c.increment_sent(turn(idx=0, num=2, corr=f"s{i}"))
        for i in range(4, 20):
            c.end_session_early(skipped_turns=1)
            c.increment_sent(turn(idx=0, num=2, corr=f"s{i}"))
        for _ in range(4):
            c.end_session_early(skipped_turns=1)
        assert c.sessions_ended_on_truncation == 16
        assert c.turns_skipped_on_truncation == 16

    def test_end_session_early_caps_skipped_turns_at_remaining_request_budget(
        self,
    ) -> None:
        c = CreditCounter(cfg(reqs=2))
        c.increment_sent(turn(idx=0, num=5))
        c.end_session_early(skipped_turns=4)
        assert c.sessions_ended_on_truncation == 1
        assert c.turns_skipped_on_truncation == 1
        assert c.total_session_turns == 1
