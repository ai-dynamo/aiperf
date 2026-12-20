// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A gap notice recorded after a client is fully current must reach that
//! client. Gap notices are projection events with their own deliverable
//! boundary: each recorded notice advances the projection revision, so a
//! cursor at the pre-notice boundary replays a gap-only batch and a cursor
//! past it is never re-delivered the same notice.

use aiperf_eval::model::observe::bounds::MAX_RETAINED_GAP_NOTICES;
use aiperf_eval::model::observe::capability::{ReasonCode, TypedReason};
use aiperf_eval::model::observe::identity::{ObservationEpoch, StreamSequence};
use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::observe::reducer::{ApplyOutcome, CursorToken, Projector};
use aiperf_eval::model::observe::snapshot::GapNotice;
use aiperf_eval::model::wire::trial::stage::TrialStage;

use crate::model_observe::harness::{
    Stream, TestClock, capabilities, new_projector, repetition, trial, trial_entity,
};

/// A notice recorded while the client is fully current is delivered as a
/// gap-only batch; once delivered it is never redelivered, and the snapshot
/// presents the running dropped total coalesced.
#[test]
fn a_gap_recorded_at_the_current_revision_reaches_a_fully_current_client() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-gap-delivery", &clock);
    let mut stream = Stream::new("run-gap-delivery");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    for envelope in [stream.seed(&repetitions, 1), stream.opened(0, 0)] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // The client is fully current at revision 2; the serving edge then
    // records a queue-overflow drop.
    let head = projector.subscription_token(None);
    projector.note_gap(GapNotice::ObservationDropped { count: 3 });

    let batch = projector.deltas_since(&head, None).expect("retained");
    assert!(
        batch.envelopes.is_empty(),
        "a gap notice is a projection event without an envelope"
    );
    assert_eq!(
        batch.gaps,
        vec![GapNotice::ObservationDropped { count: 3 }],
        "the notice recorded after the cursor must reach the current client"
    );
    assert!(
        batch.revision > 2,
        "the batch brings the client past the notice's boundary"
    );

    // Delivered notices are never redelivered to the advanced cursor.
    let followup = projector
        .deltas_since(&projector.subscription_token(None), None)
        .expect("retained");
    assert!(followup.envelopes.is_empty());
    assert!(
        followup.gaps.is_empty(),
        "a delivered gap notice is not redelivered"
    );

    // Further notices accumulate per event for delta consumers while the
    // snapshot presents the coalesced running total.
    projector.note_gap(GapNotice::ObservationDropped { count: 2 });
    projector.note_gap(GapNotice::ObservationDropped { count: 4 });
    let batch = projector
        .deltas_since(&projector.subscription_token(None), None)
        .expect("retained");
    assert!(batch.gaps.is_empty());
    let mid = CursorToken {
        run_id: "run-gap-delivery".to_owned(),
        observation_epoch: ObservationEpoch(0),
        revision: 3,
        query_fingerprint: None,
        position: None,
    }
    .encode();
    let batch = projector.deltas_since(&mid, None).expect("retained");
    assert_eq!(
        batch.gaps,
        vec![
            GapNotice::ObservationDropped { count: 2 },
            GapNotice::ObservationDropped { count: 4 },
        ],
        "each recorded notice is delivered exactly once, in order"
    );
    assert_eq!(
        projector.snapshot().gaps,
        vec![GapNotice::ObservationDropped { count: 9 }],
        "the snapshot presents the coalesced running total"
    );
}

/// Window evictions prune per-event gap entries below the evicted-envelope
/// watermark — clients that old resync and see the coalesced totals in the
/// fresh snapshot — while a client at or above the watermark is served
/// precisely: no false-positive resync from gap-only revisions, and every
/// notice above its cursor still arrives.
#[test]
fn eviction_prunes_gap_delivery_entries_but_never_the_visible_totals() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = Projector::with_window_capacity(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: "run-gap-watermark".to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        capabilities(),
        clock.clone(),
        2,
    )
    .expect("valid identity");
    let mut stream = Stream::new("run-gap-watermark");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    for envelope in [stream.seed(&repetitions, 1), stream.opened(0, 0)] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }
    // Revision 3 is a gap-only boundary between the committed records.
    projector.note_gap(GapNotice::ObservationDropped { count: 7 });
    let at_gap = projector.subscription_token(None);
    for envelope in [
        stream.started(0, 1, &key, false),
        stream.live(
            trial_entity(&key),
            ObservationPayload::TrialStageChanged {
                stage: TrialStage::Agent,
            },
        ),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }
    // The two-entry window evicted the seed and the opening; the gap notice
    // at revision 3 is above the evicted-envelope watermark and stays
    // deliverable.
    let batch = projector.deltas_since(&at_gap, None).expect("served");
    assert_eq!(batch.envelopes.len(), 2);
    assert_eq!(
        batch.gaps,
        vec![GapNotice::WindowEvicted {
            evicted_before: StreamSequence(1),
        }],
        "the drop notice at the cursor is not re-delivered; the eviction \
         high-water above the cursor is new information"
    );

    // A client one revision older — at the last evicted envelope — missed
    // nothing: no false-positive resync from the gap-only revision between.
    let at_watermark = CursorToken {
        run_id: "run-gap-watermark".to_owned(),
        observation_epoch: ObservationEpoch(0),
        revision: 2,
        query_fingerprint: None,
        position: None,
    }
    .encode();
    let batch = projector.deltas_since(&at_watermark, None).expect("served");
    assert_eq!(batch.envelopes.len(), 2);
    assert_eq!(
        batch.gaps,
        vec![
            GapNotice::ObservationDropped { count: 7 },
            GapNotice::WindowEvicted {
                evicted_before: StreamSequence(1),
            },
        ],
        "every notice above the cursor is delivered exactly once, in order"
    );

    // A client behind the evicted envelopes resyncs, and the fresh snapshot
    // still shows the eviction high-water and the dropped total.
    let ancient = CursorToken {
        run_id: "run-gap-watermark".to_owned(),
        observation_epoch: ObservationEpoch(0),
        revision: 1,
        query_fingerprint: None,
        position: None,
    }
    .encode();
    assert!(matches!(
        projector.deltas_since(&ancient, None),
        Err(
            aiperf_eval::model::observe::error::ObserveError::ResyncRequired {
                reason: aiperf_eval::model::observe::error::ResyncReason::WindowEvicted,
            }
        )
    ));
    let snapshot = projector.snapshot();
    assert_eq!(
        snapshot.gaps,
        vec![
            GapNotice::WindowEvicted {
                evicted_before: StreamSequence(1),
            },
            GapNotice::ObservationDropped { count: 7 },
        ],
        "eviction and drop totals stay visible in every later snapshot"
    );
}

/// Gap-only traffic (no envelope evictions to prune the log) must not grow
/// the per-event delivery log without limit: the log is bounded, and every
/// dropped observation still survives as the snapshot's running total.
///
/// Retiring a delivery entry must invalidate every cursor below the retired
/// attribution — otherwise an old cursor would receive a silently incomplete
/// gap batch and advance past notices it never saw. A cursor behind the
/// frontier resyncs to the snapshot's durable totals; a cursor at or above
/// it is served exactly the retained notices.
#[test]
fn the_gap_delivery_log_is_bounded_and_totals_survive() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-gap-log-bound", &clock);
    let mut stream = Stream::new("run-gap-log-bound");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    for envelope in [stream.seed(&repetitions, 1), stream.opened(0, 0)] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }
    // The cursor sits at revision 2; notice i (1-based) attributes at
    // revision 2 + i. Three log-capacities of notices retire the oldest two
    // capacities: the frontier lands on revision 2 + 2 * capacity.
    let stale = projector.subscription_token(None);
    let notices = (MAX_RETAINED_GAP_NOTICES * 3) as u64;
    for _ in 0..notices {
        projector.note_gap(GapNotice::ObservationDropped { count: 1 });
    }
    let frontier = 2 + (MAX_RETAINED_GAP_NOTICES * 2) as u64;

    // A cursor behind the retired attributions is refused: serving the
    // retained suffix would silently omit notices it never received.
    let below_frontier = CursorToken {
        run_id: "run-gap-log-bound".to_owned(),
        observation_epoch: ObservationEpoch(0),
        revision: frontier - 1,
        query_fingerprint: None,
        position: None,
    }
    .encode();
    for (token, revision) in [(stale.as_str(), 2), (below_frontier.as_str(), frontier - 1)] {
        assert!(
            matches!(
                projector.deltas_since(token, None),
                Err(
                    aiperf_eval::model::observe::error::ObserveError::ResyncRequired {
                        reason: aiperf_eval::model::observe::error::ResyncReason::WindowEvicted,
                    }
                )
            ),
            "a cursor at revision {revision} predates the retired frontier"
        );
    }

    // A cursor exactly at the frontier is served precisely the retained
    // suffix: every still-retained notice, delivered exactly once, bounded
    // by the log capacity.
    let at_frontier = CursorToken {
        run_id: "run-gap-log-bound".to_owned(),
        observation_epoch: ObservationEpoch(0),
        revision: frontier,
        query_fingerprint: None,
        position: None,
    }
    .encode();
    let batch = projector.deltas_since(&at_frontier, None).expect("served");
    assert!(batch.envelopes.is_empty());
    assert_eq!(
        batch.gaps.len(),
        MAX_RETAINED_GAP_NOTICES,
        "exactly the retained delivery entries are served"
    );
    assert!(
        batch
            .gaps
            .iter()
            .all(|notice| *notice == GapNotice::ObservationDropped { count: 1 }),
        "each retained notice is delivered exactly once"
    );
    // Delivered notices are never redelivered to the advanced cursor.
    let followup = projector
        .deltas_since(&projector.subscription_token(None), None)
        .expect("served");
    assert!(followup.gaps.is_empty());

    assert_eq!(
        projector.snapshot().gaps,
        vec![GapNotice::ObservationDropped { count: notices }],
        "the snapshot's running total covers every recorded drop, including \
         entries the bounded delivery log retired"
    );
}

/// Window eviction prunes per-event delivery entries, but
/// coverage-degraded and producer-restart warnings persist as durable
/// snapshot state — eviction never silently prunes a warning, and the
/// pruned entries are never redelivered.
#[test]
fn coverage_and_restart_warnings_survive_delivery_pruning() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = Projector::with_window_capacity(
        aiperf_eval::model::observe::identity::RunIdentity {
            run_id: "run-gap-warnings".to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        capabilities(),
        clock.clone(),
        2,
    )
    .expect("valid identity");
    let mut stream = Stream::new("run-gap-warnings");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    for envelope in [stream.seed(&repetitions, 1), stream.opened(0, 0)] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }
    // Gap-only warnings at revisions 3 and 4.
    projector.note_gap(GapNotice::CoverageDegraded {
        entity: None,
        reason: TypedReason::new(
            ReasonCode::ProducerNotAttached,
            Some("producer not attached"),
        ),
    });
    projector.note_gap(GapNotice::ProducerRestarted {
        new_epoch: ObservationEpoch(1),
    });
    // Apply enough envelopes to evict past both notices' revisions.
    for envelope in [
        stream.started(0, 1, &key, false),
        stream.live(
            trial_entity(&key),
            ObservationPayload::TrialStageChanged {
                stage: TrialStage::Agent,
            },
        ),
        stream.finished(
            0,
            2,
            &key,
            crate::model_observe::harness::scored(true),
            Some(1.0),
        ),
        stream.started(0, 3, &key, true),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // The delivery entries were pruned: a client at the head is served
    // neither notice again.
    let batch = projector
        .deltas_since(&projector.subscription_token(None), None)
        .expect("served");
    assert!(batch.gaps.is_empty(), "pruned entries are not redelivered");

    // But the snapshot still presents both warnings from durable state,
    // beside the eviction high-water.
    let gaps = projector.snapshot().gaps;
    assert!(
        gaps.iter()
            .any(|notice| matches!(notice, GapNotice::WindowEvicted { .. })),
        "the eviction high-water survives: {gaps:?}"
    );
    assert!(
        gaps.contains(&GapNotice::CoverageDegraded {
            entity: None,
            reason: TypedReason::new(
                ReasonCode::ProducerNotAttached,
                Some("producer not attached")
            ),
        }),
        "the coverage warning survives pruning: {gaps:?}"
    );
    assert!(
        gaps.contains(&GapNotice::ProducerRestarted {
            new_epoch: ObservationEpoch(1),
        }),
        "the restart warning survives pruning: {gaps:?}"
    );
}
