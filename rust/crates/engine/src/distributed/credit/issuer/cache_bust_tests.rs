// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller source marker identity, binding order and failure propagation.

use super::*;
use crate::distributed::fixed_schedule_cursor::FixedScheduleCursor;
use crate::distributed::user_centric_cursor::UserCentricCursor;
use crate::kernel::distributed_hooks::{
    DistributedCacheBustFacts, FixedScheduleConversationFacts, FixedSchedulePhaseFacts,
    FixedScheduleTurnTiming,
};
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::cache_bust::build_cache_bust_marker;

fn corpus(ids: &[&str], turns: u32) -> ControllerCorpus {
    ControllerCorpus::in_order(CorpusTurnCounts::uniform(ids.len() as u64, turns))
        .with_cache_bust(Some(&DistributedCacheBustFacts {
            benchmark_id: "cache-probe".into(),
            target: CacheBustTarget::SystemPrefix,
            conversation_ids: ids.iter().map(|id| (*id).to_owned()).collect(),
        }))
        .unwrap()
}

fn at_frontier(mut corpus: ControllerCorpus, base: u64) -> ControllerCorpus {
    let markers = corpus.markers.as_ref().unwrap().for_phase(0);
    markers.activate(base).unwrap();
    corpus.markers = Some(markers);
    corpus
}

fn expected(ordinal: u64, id: &str) -> String {
    build_cache_bust_marker(
        "cache-probe",
        ordinal as i64,
        ordinal as i64,
        id,
        CacheBustTarget::SystemPrefix,
    )
    .unwrap()
}

fn schedule() -> std::sync::Arc<FixedSchedulePhaseFacts> {
    std::sync::Arc::new(FixedSchedulePhaseFacts {
        phase_index: 0,
        requests: 3,
        sessions: 2,
        conversations: vec![
            FixedScheduleConversationFacts {
                conversation_id: "late-authored".into(),
                first_offset_ns: 100,
                continuations: vec![],
            },
            FixedScheduleConversationFacts {
                conversation_id: "early-authored".into(),
                first_offset_ns: 0,
                continuations: vec![FixedScheduleTurnTiming::OnCompletion],
            },
        ],
    })
}

#[test]
fn controller_marker_source_rejects_misaligned_ids_without_minting() {
    let invalid = ControllerCorpus::in_order(CorpusTurnCounts::uniform(2, 1)).with_cache_bust(
        Some(&DistributedCacheBustFacts {
            benchmark_id: "cache-probe".into(),
            target: CacheBustTarget::SystemPrefix,
            conversation_ids: vec!["c0".into()],
        }),
    );
    assert!(matches!(invalid, Err(CreditIssuerError::CursorSource(_))));
    let corpus = corpus(&["c0"], 1);
    assert!(matches!(
        corpus.mint_marker(1),
        Err(CreditIssuerError::CursorSource(_))
    ));
    assert_eq!(
        corpus.mint_marker(0).unwrap().unwrap().text.as_ref(),
        expected(0, "c0")
    );
    assert_eq!(corpus.marker_allocator().unwrap().seal().unwrap(), 1);
}

#[test]
fn controller_marker_source_counts_new_roots_across_cursor_phases() {
    let corpus = corpus(&["c0", "authored-not-index-one"], 2);
    let mut first_phase = CorpusConversationCursor::over(corpus.clone());
    let first = first_phase.next_new_session().unwrap().unwrap();
    assert_eq!(
        first.cache_bust.as_ref().unwrap().text.as_ref(),
        "[rid:3af359325ea9]\n\n"
    );
    first_phase.return_unplaced(first.clone());
    let retry = first_phase
        .next_credit(CursorAdmission::ANY)
        .unwrap()
        .unwrap();
    first_phase.on_settled(&retry, CreditReturnKind::Normal);
    let continuation = first_phase
        .next_credit(CursorAdmission::ANY)
        .unwrap()
        .unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &first.cache_bust.unwrap().text,
        &continuation.cache_bust.unwrap().text
    ));
    let mut second_phase = CorpusConversationCursor::over(corpus.clone());
    let second = second_phase.next_new_session().unwrap().unwrap();
    assert_eq!(second.conversation_index, 1);
    assert_eq!(
        second.cache_bust.unwrap().text.as_ref(),
        expected(1, "authored-not-index-one")
    );
    assert_eq!(corpus.marker_allocator().unwrap().seal().unwrap(), 2);
}

#[test]
fn controller_fixed_markers_bind_in_enumeration_order_and_retain_caller_state() {
    let clock = Rc::new(SimClock::new());
    let markers = corpus(&["unused"], 1).marker_allocator().unwrap();
    let mut cursor =
        FixedScheduleCursor::new(schedule(), clock.clone(), 0, Some(markers.clone())).unwrap();
    let first = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
    assert_eq!(first.conversation_index, 1);
    assert_eq!(
        first.cache_bust.as_ref().unwrap().text.as_ref(),
        expected(1, "early-authored")
    );
    let retained = markers
        .mint(
            "early-authored",
            Some("fixed-schedule-early-authored"),
            None,
        )
        .unwrap()
        .unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &retained.text,
        &first.cache_bust.as_ref().unwrap().text
    ));
    cursor.return_unplaced(first.clone());
    let retry = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
    cursor.on_settled(&retry, CreditReturnKind::Normal);
    let next = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &next.cache_bust.unwrap().text,
        &retained.text
    ));
    drop(cursor);
    let fresh = markers
        .mint(
            "early-authored",
            Some("fixed-schedule-early-authored"),
            None,
        )
        .unwrap()
        .unwrap();
    assert!(std::sync::Arc::ptr_eq(&fresh.text, &retained.text));
    let frontier = markers.seal().unwrap();
    assert_eq!(frontier, 2);
    let next_markers = markers.for_phase(0);
    next_markers.activate(frontier).unwrap();
    let mut next_schedule = schedule();
    std::sync::Arc::make_mut(&mut next_schedule).phase_index = 1;
    let mut next_phase =
        FixedScheduleCursor::new(next_schedule, clock, 0, Some(next_markers.clone())).unwrap();
    let next_root = next_phase
        .next_credit(CursorAdmission::ANY)
        .unwrap()
        .unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &next_root.cache_bust.unwrap().text,
        &retained.text
    ));
    drop(next_phase);
    assert_eq!(next_markers.seal().unwrap(), frontier);
}

#[test]
fn controller_fixed_partial_binding_failure_releases_only_bound_callers() {
    let corpus = at_frontier(corpus(&["unused"], 1), i64::MAX as u64);
    let markers = corpus.marker_allocator().unwrap();
    let result = FixedScheduleCursor::new(
        schedule(),
        Rc::new(SimClock::new()),
        0,
        Some(markers.clone()),
    );
    assert!(matches!(result, Err(CreditIssuerError::CursorSource(_))));
    assert!(
        markers
            .mint("late-authored", Some("fixed-schedule-late-authored"), None)
            .is_err()
    );
    assert_eq!(markers.seal().unwrap(), i64::MAX as u64 + 1);
}

#[test]
fn controller_fixed_failed_setup_preserves_existing_and_rolls_back_only_new_callers() {
    for allow_one_new in [false, true] {
        let root = corpus(&["unused"], 1).marker_allocator().unwrap();
        let retained = root
            .mint("kept", Some("fixed-schedule-kept"), None)
            .unwrap()
            .unwrap();
        let frontier = root.seal().unwrap();
        assert_eq!(frontier, 1);
        let markers = root.for_phase(0);
        markers
            .activate(i64::MAX as u64 + u64::from(!allow_one_new))
            .unwrap();
        let conversations = ["kept", "new", "overflow"]
            .map(|id| FixedScheduleConversationFacts {
                conversation_id: id.into(),
                first_offset_ns: 0,
                continuations: vec![],
            })
            .to_vec();
        let schedule = std::sync::Arc::new(FixedSchedulePhaseFacts {
            phase_index: 1,
            requests: 3,
            sessions: 3,
            conversations,
        });
        assert!(matches!(
            FixedScheduleCursor::new(schedule, Rc::new(SimClock::new()), 0, Some(markers.clone())),
            Err(CreditIssuerError::CursorSource(_))
        ));
        assert!(markers.has_retained_marker("fixed-schedule-kept"));
        assert!(!markers.has_retained_marker("fixed-schedule-new"));
        assert!(!markers.has_retained_marker("fixed-schedule-overflow"));
        let kept = markers
            .mint("kept", Some("fixed-schedule-kept"), None)
            .unwrap()
            .unwrap();
        assert!(std::sync::Arc::ptr_eq(&retained.text, &kept.text));
        assert_eq!(markers.seal().unwrap(), i64::MAX as u64 + 1);
    }
}

#[test]
fn controller_fixed_disabled_markers_do_not_retain_callers() {
    let markers = aiperf_workloads::multiturn::cache_bust::RunScopedMarkers::new(
        "cache-probe".into(),
        CacheBustTarget::None,
        None,
    );
    let mut cursor = FixedScheduleCursor::new(
        schedule(),
        Rc::new(SimClock::new()),
        0,
        Some(markers.clone()),
    )
    .unwrap();
    assert!(
        cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .unwrap()
            .cache_bust
            .is_none()
    );
    drop(cursor);
    assert!(!markers.has_retained_marker("fixed-schedule-early-authored"));
    assert!(!markers.has_retained_marker("fixed-schedule-late-authored"));
    assert_eq!(markers.seal().unwrap(), 0);
}

#[test]
fn controller_user_markers_reuse_bound_population_identity() {
    let corpus = corpus(&["authored-user"], 2);
    let mut ordinary = CorpusConversationCursor::over(corpus.clone());
    ordinary.next_new_session().unwrap().unwrap();
    let shape = UserCentricShape {
        users: 1,
        request_rate: 2.0,
        average_turns: 2,
    };
    let plan = aiperf_workloads::timing::plan_user_centric(
        shape.users,
        shape.average_turns,
        shape.request_rate,
    );
    let first_index = plan
        .initial_users
        .iter()
        .position(|user| user.first_send_offset_ns == 0)
        .unwrap();
    let clock = Rc::new(SimClock::new());
    let mut users = UserCentricCursor::new(&shape, corpus.clone(), clock.clone(), 1, 0).unwrap();
    let first = users.next_credit(CursorAdmission::ANY).unwrap().unwrap();
    assert_eq!(
        first.cache_bust.as_ref().unwrap().text.as_ref(),
        expected(1 + first_index as u64, "authored-user")
    );
    users.return_unplaced(first.clone());
    let retry = users.next_credit(CursorAdmission::ANY).unwrap().unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &first.cache_bust.as_ref().unwrap().text,
        &retry.cache_bust.as_ref().unwrap().text
    ));
    assert!(!retry.is_final_turn);
    users.on_settled(&retry, CreditReturnKind::Normal);
    clock.advance_to(1_000_000_000);
    let next = users.next_credit(CursorAdmission::ANY).unwrap().unwrap();
    assert_eq!(next.x_correlation_id, first.x_correlation_id);
    assert!(std::sync::Arc::ptr_eq(
        &next.cache_bust.unwrap().text,
        &first.cache_bust.unwrap().text
    ));
    assert_eq!(
        corpus.marker_allocator().unwrap().seal().unwrap(),
        1 + plan.initial_users.len() as u64
    );
}

#[test]
fn controller_user_replacement_failure_does_not_install_a_user() {
    let shape = UserCentricShape {
        users: 1,
        request_rate: 2.0,
        average_turns: 2,
    };
    let initial = aiperf_workloads::timing::plan_user_centric(
        shape.users,
        shape.average_turns,
        shape.request_rate,
    )
    .initial_users
    .len();
    let corpus = at_frontier(
        corpus(&["authored-user"], 2),
        i64::MAX as u64 + 1 - initial as u64,
    );
    let clock = Rc::new(SimClock::new());
    let mut users = UserCentricCursor::new(&shape, corpus.clone(), clock.clone(), 0, 0).unwrap();
    clock.advance_to(10_000_000_000);
    let mut failed = false;
    for _ in 0..=initial * 2 {
        let before = users.pool().snapshot();
        match users.next_credit(CursorAdmission::ANY) {
            Ok(Some(credit)) => users.on_settled(&credit, CreditReturnKind::Normal),
            Err(CreditIssuerError::CursorSource(_)) => {
                assert_eq!(users.pool().snapshot(), before);
                failed = true;
                break;
            }
            other => panic!("expected an initial turn or replacement source error: {other:?}"),
        }
    }
    assert!(failed);
    assert_eq!(
        corpus.marker_allocator().unwrap().seal().unwrap(),
        i64::MAX as u64 + 1
    );
}

#[tokio::test]
async fn controller_mint_failures_reach_issuer_without_phase_completion() {
    use crate::distributed::credit::router::ControllerCreditRouter;
    use crate::distributed::credit::transport::{LoopbackCreditTransport, WorkerGroupCreditClient};
    for mode in 0..4 {
        let corpus = at_frontier(corpus(&["c0"], 1), i64::MAX as u64 + 1);
        let clock = Rc::new(SimClock::new());
        let (transport, mut ends) = LoopbackCreditTransport::pair(1);
        let (sink, mut events) = transport.split();
        let dispatcher =
            ControllerCreditDispatcher::new(ControllerCreditRouter::new(1, clock.clone()), sink);
        let mut issuer = ControllerCreditIssuer::new(
            dispatcher,
            CorpusConversationCursor::over(corpus.clone()),
            clock,
        )
        .with_corpus(corpus);
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: crate::distributed::credit::protocol::worker_group_worker_id(0),
                    worker_slots: 1,
                    at: aiperf_workloads::routing::ids::Tick(0),
                },
            ))
            .unwrap();
        let mut phase = IssuerPhase {
            requests: Some(2),
            ..Default::default()
        };
        match mode {
            1 => phase.rate_per_sec = Some(2.0),
            2 => {
                phase.user_centric = Some(UserCentricShape {
                    users: 1,
                    request_rate: 2.0,
                    average_turns: 1,
                })
            }
            3 => phase.fixed_schedule = Some(schedule()),
            _ => {}
        }
        assert!(matches!(
            issuer.run(&mut events, &[phase]).await,
            Err(CreditIssuerError::CursorSource(_))
        ));
        let mut lane = ends.pop().unwrap();
        assert!(futures::poll!(WorkerGroupCreditClient::recv(&mut lane)).is_pending());
    }
}
