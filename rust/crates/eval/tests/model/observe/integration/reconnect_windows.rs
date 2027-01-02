// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic projection streams: ordering, reconnect, and identity
//! boundaries.
//!
//! Fixture stream 8 of the reducer assignment plus the identity
//! boundary checks: duplicate and out-of-order revisions, epoch and run
//! mismatches, retained-window eviction with typed resync, cursor replay,
//! query invalidation, and the bounded span-guard retention with its
//! tombstone replay semantics.

use aiperf_eval::model::observe::bounds;
use aiperf_eval::model::observe::capability::CapabilityMap;
use aiperf_eval::model::observe::envelope::ObservationEnvelope;
use aiperf_eval::model::observe::error::{ObserveError, ResyncReason};
use aiperf_eval::model::observe::identity::{
    EntityId, ObservationEpoch, RunIdentity, StreamSequence,
};
use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::observe::reducer::{ApplyOutcome, CursorToken, Projector};
use aiperf_eval::model::observe::snapshot::{GapNotice, RepetitionState};
use aiperf_eval::model::wire::trial::stage::TrialStage;

use crate::model_observe::harness::{
    Stream, TestClock, capabilities, new_projector, repetition, scored, settled, trial,
    trial_entity, usage,
};

/// Duplicate and out-of-order revisions are idempotent or stale per fact
/// dimension; distinct out-of-order settled calls still count once each.
#[test]
fn duplicate_out_of_order_revisions() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-fixture-8", &clock);
    let mut stream = Stream::new("run-fixture-8");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    for envelope in [
        stream.seed(&repetitions, 1),
        stream.opened(0, 0),
        stream.started(0, 1, &key, false),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // Provisional stage dimension: newer wins, older is stale, equal is a
    // duplicate — regardless of arrival order.
    let stage_older = stream.live(
        trial_entity(&key),
        ObservationPayload::TrialStageChanged {
            stage: TrialStage::Agent,
        },
    );
    let stage_newer = stream.live(
        trial_entity(&key),
        ObservationPayload::TrialStageChanged {
            stage: TrialStage::Verify,
        },
    );
    assert_eq!(
        projector.apply(&stage_newer).expect("applies"),
        ApplyOutcome::Applied
    );
    assert_eq!(
        projector.apply(&stage_older).expect("applies"),
        ApplyOutcome::Stale
    );
    assert_eq!(
        projector.apply(&stage_newer).expect("applies"),
        ApplyOutcome::Duplicate
    );
    assert_eq!(
        projector.snapshot().repetitions[0].state,
        RepetitionState::Active {
            trial_index: 0,
            stage: Some(TrialStage::Verify),
        }
    );

    // Committed terminal dimension: the same journal position is a
    // duplicate, an earlier one is stale.
    let terminal = stream.finished(0, 2, &key, scored(true), Some(1.0));
    let mut stale_terminal = terminal.clone();
    stale_terminal.journal = Some(aiperf_eval::model::observe::identity::JournalPosition {
        generation: 0,
        seq: 0,
    });
    stale_terminal.entity_revision = aiperf_eval::model::observe::identity::EntityRevision(0);
    assert_eq!(
        projector.apply(&terminal).expect("applies"),
        ApplyOutcome::Applied
    );
    assert_eq!(
        projector.apply(&terminal).expect("applies"),
        ApplyOutcome::Duplicate
    );
    assert_eq!(
        projector.apply(&stale_terminal).expect("applies"),
        ApplyOutcome::Stale
    );

    // The settled-set dimension dedupes exactly: one revision counts once,
    // and a distinct out-of-order revision still counts.
    let call_late = stream.live(
        trial_entity(&key),
        settled(true, true, Some(usage(10, 0, 1))),
    );
    let mut call_early = stream.live(
        trial_entity(&key),
        settled(true, true, Some(usage(20, 0, 2))),
    );
    // Reorder: apply the later revision first, then the earlier distinct
    // revision, then the later one again.
    assert_eq!(
        projector.apply(&call_late).expect("applies"),
        ApplyOutcome::Applied
    );
    call_early.stream_sequence = call_late.stream_sequence;
    assert_eq!(
        projector.apply(&call_early).expect("applies"),
        ApplyOutcome::Applied
    );
    assert_eq!(
        projector.apply(&call_late).expect("applies"),
        ApplyOutcome::Duplicate
    );
    let usage_totals = projector.snapshot().aggregates.token_usage;
    assert_eq!(usage_totals.calls_known, 2);
    assert_eq!(usage_totals.prompt_tokens, 30);
}

/// Cross-run and cross-epoch envelopes and cursors fail closed with typed
/// refusals; identity bounds reject control characters at every boundary.
#[test]
fn epoch_and_run_mismatch_refused() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-a", &clock);
    let mut stream = Stream::new("run-a");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let seed = stream.seed(&repetitions, 1);
    assert_eq!(
        projector.apply(&seed).expect("applies"),
        ApplyOutcome::Applied
    );

    // A foreign-epoch envelope is an identity mismatch, never a merge.
    let mut wrong_epoch = stream.opened(0, 0);
    wrong_epoch.observation_epoch = ObservationEpoch(1);
    assert!(matches!(
        projector.apply(&wrong_epoch),
        Err(ObserveError::IdentityMismatch { .. })
    ));
    // A foreign run id is an identity mismatch.
    let mut wrong_run = stream.opened(0, 0);
    wrong_run.run_id = "run-b".to_owned();
    assert!(matches!(
        projector.apply(&wrong_run),
        Err(ObserveError::IdentityMismatch { .. })
    ));
    // An over-bounded run id is rejected at the admission boundary.
    let mut bad_id = stream.opened(0, 0);
    bad_id.run_id = "run-\u{7}".to_owned();
    assert!(matches!(
        projector.apply(&bad_id),
        Err(ObserveError::IdentityMismatch { .. })
    ));
    // Envelope decode rejects the same id before the projection sees it.
    let encoded = bad_id.encode().expect("encodes");
    assert!(matches!(
        ObservationEnvelope::decode(encoded.as_bytes()),
        Err(ObserveError::IdentityMismatch { .. })
    ));
    // Construction validates the run identity too.
    assert!(matches!(
        Projector::new(
            RunIdentity {
                run_id: String::new(),
                deployment: None,
            },
            ObservationEpoch(0),
            CapabilityMap::default(),
            clock.clone(),
        ),
        Err(ObserveError::IdentityMismatch { .. })
    ));

    // Cursors bind run and epoch: cross-run is a run mismatch, cross-epoch
    // is an epoch change.
    let token = projector.subscription_token(None);
    let other_run = new_projector("run-b", &clock);
    assert!(matches!(
        other_run.deltas_since(&token, None),
        Err(ObserveError::ResyncRequired {
            reason: ResyncReason::RunMismatch,
        })
    ));
    let restarted = Projector::new(
        RunIdentity {
            run_id: "run-a".to_owned(),
            deployment: None,
        },
        ObservationEpoch(1),
        capabilities(),
        clock.clone(),
    )
    .expect("valid identity");
    assert!(matches!(
        restarted.deltas_since(&token, None),
        Err(ObserveError::ResyncRequired {
            reason: ResyncReason::EpochChanged,
        })
    ));
}

/// The retained window evicts visibly: gap notices coalesce, cursors inside
/// the window replay, and cursors older than the window get a typed resync.
#[test]
fn window_eviction_cursor_replay_and_gaps() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = Projector::with_window_capacity(
        RunIdentity {
            run_id: "run-bounded".to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        capabilities(),
        clock.clone(),
        4,
    )
    .expect("valid identity");
    let mut stream = Stream::new("run-bounded");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    // Six applied envelopes into a four-entry window: revisions 3..=6 stay
    // retained (sequences 2..=5).
    for envelope in [
        stream.seed(&repetitions, 1),
        stream.opened(0, 0),
        stream.started(0, 1, &key, false),
        stream.live(
            trial_entity(&key),
            ObservationPayload::TrialStageChanged {
                stage: TrialStage::Agent,
            },
        ),
        stream.live(
            trial_entity(&key),
            ObservationPayload::TrialStageChanged {
                stage: TrialStage::Verify,
            },
        ),
        stream.finished(0, 2, &key, scored(true), Some(1.0)),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    let snapshot = projector.snapshot();
    assert_eq!(snapshot.snapshot_revision, 6);
    assert_eq!(snapshot.event_window.earliest, Some(StreamSequence(2)));
    assert_eq!(snapshot.event_window.latest, Some(StreamSequence(5)));
    assert_eq!(snapshot.stream_boundary, Some(StreamSequence(5)));
    // The eviction is visible: one coalesced notice naming the oldest
    // sequence no longer retained.
    assert_eq!(
        snapshot.gaps,
        vec![GapNotice::WindowEvicted {
            evicted_before: StreamSequence(1),
        }]
    );

    // A cursor at the head replays nothing; a cursor inside the window
    // replays the suffix above it, including the gap notice attributed
    // above it.
    let head = projector.subscription_token(None);
    let batch = projector.deltas_since(&head, None).expect("retained");
    assert!(batch.envelopes.is_empty());
    assert_eq!(batch.revision, 6);

    let mid = CursorToken {
        run_id: "run-bounded".to_owned(),
        observation_epoch: ObservationEpoch(0),
        revision: 4,
        query_fingerprint: None,
        position: None,
    }
    .encode();
    let batch = projector.deltas_since(&mid, None).expect("retained");
    assert_eq!(batch.envelopes.len(), 2);
    assert_eq!(batch.revision, 6);
    assert_eq!(batch.stream_boundary, Some(StreamSequence(5)));
    assert_eq!(
        batch.gaps,
        vec![GapNotice::WindowEvicted {
            evicted_before: StreamSequence(1),
        }]
    );

    // A cursor older than the retained window gets the typed resync, never
    // a silently incomplete replay.
    let ancient = CursorToken {
        run_id: "run-bounded".to_owned(),
        observation_epoch: ObservationEpoch(0),
        revision: 1,
        query_fingerprint: None,
        position: None,
    }
    .encode();
    assert!(matches!(
        projector.deltas_since(&ancient, None),
        Err(ObserveError::ResyncRequired {
            reason: ResyncReason::WindowEvicted,
        })
    ));
}

/// A journal repair hole-fill invalidates cursors minted before it: the
/// restored fact's bare event frame in the bridge replay would be
/// suppressed by the client's journal-position precedence (its snapshot's
/// high-water already passed the hole), and the live resync frame reaches
/// only subscribers connected at broadcast time — so the durable frontier
/// refuses the stale cursor with `journal_repaired`. A cursor minted at or
/// after the repair bridges normally, and the frontier alone never forces
/// a resync loop.
#[test]
fn a_journal_repair_hole_fill_invalidates_pre_repair_cursors() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-repair-resync", &clock);
    let mut stream = Stream::new("run-repair-resync");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    for envelope in [
        stream.seed(&repetitions, 1),
        stream.opened(0, 0),
        stream.started(0, 1, &key, false),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // The pre-repair snapshot boundary.
    let stale = projector.subscription_token(None);
    let batch = projector.deltas_since(&stale, None).expect("served");
    assert!(batch.envelopes.is_empty());

    // The repair pass restores a holed fact and records the frontier.
    assert_eq!(
        projector
            .apply(&stream.finished(0, 2, &key, scored(true), Some(1.0)))
            .expect("applies"),
        ApplyOutcome::Applied
    );
    projector.note_journal_repaired();

    // The pre-repair cursor is refused with the typed repair reason...
    assert!(matches!(
        projector.deltas_since(&stale, None),
        Err(ObserveError::ResyncRequired {
            reason: ResyncReason::JournalRepaired,
        })
    ));
    // ...while the resynced client's fresh cursor (at the frontier) and a
    // later boundary both bridge normally — the marker never resync-loops.
    let at_frontier = projector.subscription_token(None);
    assert!(projector.deltas_since(&at_frontier, None).is_ok());
    assert_eq!(
        projector
            .apply(&stream.closed(0, 3, true))
            .expect("applies"),
        ApplyOutcome::Applied
    );
    assert!(projector.deltas_since(&at_frontier, None).is_ok());
}

/// A changed filter/sort invalidates pagination and subscription tokens;
/// forged or malformed tokens fail closed.
#[test]
fn query_invalidation_and_cursor_bounds() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-queries", &clock);
    let mut stream = Stream::new("run-queries");

    let repetitions: Vec<_> = (0..3)
        .map(|task| repetition("profile-a", &format!("task-{task}"), 0))
        .collect();
    for envelope in [stream.seed(&repetitions, 1), stream.opened(0, 0)] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // Subscription tokens bind the query fingerprint.
    let token = projector.subscription_token(Some("sort:task"));
    assert!(projector.deltas_since(&token, Some("sort:task")).is_ok());
    assert!(matches!(
        projector.deltas_since(&token, Some("sort:stage")),
        Err(ObserveError::ResyncRequired {
            reason: ResyncReason::QueryChanged,
        })
    ));
    assert!(matches!(
        projector.deltas_since(&token, None),
        Err(ObserveError::ResyncRequired {
            reason: ResyncReason::QueryChanged,
        })
    ));

    // Pagination tokens bind it too.
    let first_page = projector.snapshot_with(2, Some("density:compact"));
    let cursor = first_page.next_cursor.expect("one row remains");
    assert!(
        projector
            .repetitions_page(&cursor, Some("density:compact"), 2)
            .is_ok()
    );
    assert!(matches!(
        projector.repetitions_page(&cursor, Some("density:roomy"), 2),
        Err(ObserveError::ResyncRequired {
            reason: ResyncReason::QueryChanged,
        })
    ));

    // A cursor from beyond the projection, a malformed token, an oversize
    // token, and an identity-violating token all fail closed.
    let future = CursorToken {
        run_id: "run-queries".to_owned(),
        observation_epoch: ObservationEpoch(0),
        revision: 999,
        query_fingerprint: None,
        position: None,
    }
    .encode();
    assert!(matches!(
        projector.deltas_since(&future, None),
        Err(ObserveError::CursorInvalid { .. })
    ));
    assert!(matches!(
        projector.deltas_since("!!!not-base64!!!", None),
        Err(ObserveError::CursorInvalid { .. })
    ));
    let oversized = "a".repeat(2048);
    assert!(matches!(
        projector.deltas_since(&oversized, None),
        Err(ObserveError::CursorInvalid { .. })
    ));
    let bad_id = CursorToken {
        run_id: "run-\u{1}".to_owned(),
        observation_epoch: ObservationEpoch(0),
        revision: 0,
        query_fingerprint: None,
        position: None,
    }
    .encode();
    assert!(matches!(
        projector.deltas_since(&bad_id, None),
        Err(ObserveError::CursorInvalid { .. })
    ));
}

/// A long suite's span-guard map stays bounded: guards past
/// [`bounds::MAX_RETAINED_SPAN_GUARDS`] retire (terminal-and-evicted first)
/// into the bounded tombstones, a replayed fact for a retired entity reads
/// duplicate against its tombstone instead of resurrecting the
/// window-evicted span into the delta stream, and a genuinely newer fact
/// revives the full guard history.
#[test]
fn span_guards_stay_bounded_and_retired_replays_read_duplicate() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = Projector::with_window_capacity(
        RunIdentity {
            run_id: "run-span-guards".to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        capabilities(),
        clock.clone(),
        8,
    )
    .expect("valid identity");
    let mut stream = Stream::new("run-span-guards");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    for envelope in [
        stream.seed(&repetitions, 1),
        stream.opened(0, 0),
        stream.started(0, 1, &key, false),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // A long suite of short-lived model-call spans, each terminal by its
    // settle; the first two entities' settles are kept as replay probes.
    let call = |call_index: u64| EntityId::ModelCall {
        trial: key.clone(),
        session: "[]".to_owned(),
        call_index,
    };
    let mut kept_settles: Vec<ObservationEnvelope> = Vec::new();
    let entity_count = bounds::MAX_RETAINED_SPAN_GUARDS as u64 + 8;
    for index in 0..entity_count {
        let started = stream.live(
            call(index),
            ObservationPayload::ModelCallStarted {
                max_output_tokens: None,
            },
        );
        let settled = stream.live(
            call(index),
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: true,
                latency_ns: None,
                time_to_first_token_ns: None,
                usage: None,
                record_uuid: None,
            },
        );
        if index < 2 {
            kept_settles.push(settled.clone());
        }
        assert_eq!(
            projector.apply(&started).expect("applies"),
            ApplyOutcome::Applied
        );
        assert_eq!(
            projector.apply(&settled).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // The guard map stayed bounded through the sweep; every entity's guard
    // is either hot or tombstoned — retirement is never a silent drop — and
    // the retirement order tracks the live tombstones exactly.
    let (hot, tombstoned, ordered) = projector.span_guard_retention();
    assert!(hot <= bounds::MAX_RETAINED_SPAN_GUARDS);
    assert!(tombstoned > 0);
    assert!(tombstoned <= bounds::MAX_RETIRED_SPAN_GUARDS);
    assert_eq!(hot + tombstoned, entity_count as usize);
    assert_eq!(ordered, tombstoned);

    // A replayed pre-eviction settle for a retired entity reads as the
    // duplicate it is: no resurrection into the retained window, no
    // projection event.
    let revision_before = projector.revision();
    assert_eq!(
        projector.apply(&kept_settles[0]).expect("applies"),
        ApplyOutcome::Duplicate
    );
    assert_eq!(projector.revision(), revision_before);

    // A genuinely newer fact for a retired entity — a dimension the
    // projection never saw — revives the full guard history, so replays of
    // the older dimensions still read duplicate afterwards.
    let late_first_token = stream.live(call(1), ObservationPayload::ModelCallFirstTokenObserved {});
    assert_eq!(
        projector.apply(&late_first_token).expect("applies"),
        ApplyOutcome::Applied
    );
    assert_eq!(
        projector.apply(&kept_settles[1]).expect("applies"),
        ApplyOutcome::Duplicate
    );
}

/// Tombstones past [`bounds::MAX_RETIRED_SPAN_GUARDS`] drop oldest-first
/// under an explicit snapshot coverage marker; a replayed pre-eviction fact
/// beyond the tombstone horizon is indistinguishable from a late first
/// delivery, so it re-enters the retained window as a duplicate event —
/// span facts are window-only and never fold back into projection state.
#[test]
fn span_guard_tombstone_overflow_surfaces_a_coverage_marker() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = Projector::with_window_capacity(
        RunIdentity {
            run_id: "run-span-tombstones".to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        capabilities(),
        clock.clone(),
        8,
    )
    .expect("valid identity");
    let mut stream = Stream::new("run-span-tombstones");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    for envelope in [
        stream.seed(&repetitions, 1),
        stream.opened(0, 0),
        stream.started(0, 1, &key, false),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // Enough terminal spans to trip the guard bound twice: the second
    // sweep overflows the tombstones and the oldest drop.
    let call = |call_index: u64| EntityId::ModelCall {
        trial: key.clone(),
        session: "[]".to_owned(),
        call_index,
    };
    let mut first_settle: Option<ObservationEnvelope> = None;
    let entity_count =
        (bounds::MAX_RETAINED_SPAN_GUARDS + bounds::MAX_RETIRED_SPAN_GUARDS) as u64 + 64;
    for index in 0..entity_count {
        let started = stream.live(
            call(index),
            ObservationPayload::ModelCallStarted {
                max_output_tokens: None,
            },
        );
        let settled = stream.live(
            call(index),
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: true,
                latency_ns: None,
                time_to_first_token_ns: None,
                usage: None,
                record_uuid: None,
            },
        );
        if index == 0 {
            first_settle = Some(settled.clone());
        }
        assert_eq!(
            projector.apply(&started).expect("applies"),
            ApplyOutcome::Applied
        );
        assert_eq!(
            projector.apply(&settled).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // Both populations stayed bounded, the retirement order tracks the
    // live tombstones exactly, and the horizon drop is an explicit coverage
    // marker on the snapshot, never silent.
    let (hot, tombstoned, ordered) = projector.span_guard_retention();
    assert!(hot <= bounds::MAX_RETAINED_SPAN_GUARDS);
    assert!(tombstoned <= bounds::MAX_RETIRED_SPAN_GUARDS);
    assert_eq!(ordered, tombstoned);
    let snapshot = projector.snapshot();
    let marker = snapshot.gaps.iter().any(|notice| {
        matches!(notice, GapNotice::CoverageDegraded { entity: None, reason }
            if reason
                .detail
                .as_deref()
                .is_some_and(|detail| detail.contains("span-guard tombstones")))
    });
    assert!(
        marker,
        "the tombstone horizon drop is an explicit coverage marker: {:?}",
        snapshot.gaps
    );

    // Beyond the horizon the replayed settle re-applies as a late first
    // delivery — a duplicate window event, never projection state.
    assert_eq!(
        projector
            .apply(&first_settle.expect("kept"))
            .expect("applies"),
        ApplyOutcome::Applied
    );
}

/// The tombstone-horizon overflow is not snapshot-only: a continuously
/// connected delta consumer receives the marker through the delivery log,
/// coalesced to one entry carrying the running dropped total (the same
/// notice the snapshot synthesizes from durable state), no matter how many
/// drop sweeps ran above its cursor.
#[test]
fn span_guard_tombstone_overflow_reaches_delta_consumers() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = Projector::with_window_capacity(
        RunIdentity {
            run_id: "run-span-tombstone-delta".to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        capabilities(),
        clock.clone(),
        // Retain every envelope so the cursor minted before the sweep stays
        // valid: with window evictions the watermark would outrun it.
        40_960,
    )
    .expect("valid identity");
    let mut stream = Stream::new("run-span-tombstone-delta");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    for envelope in [
        stream.seed(&repetitions, 1),
        stream.opened(0, 0),
        stream.started(0, 1, &key, false),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }
    // The connected consumer's cursor, minted before any guard retirement.
    let token = projector.subscription_token(None);

    let call = |call_index: u64| EntityId::ModelCall {
        trial: key.clone(),
        session: "[]".to_owned(),
        call_index,
    };
    let entity_count =
        (bounds::MAX_RETAINED_SPAN_GUARDS + bounds::MAX_RETIRED_SPAN_GUARDS) as u64 + 64;
    for index in 0..entity_count {
        for payload in [
            ObservationPayload::ModelCallStarted {
                max_output_tokens: None,
            },
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: true,
                latency_ns: None,
                time_to_first_token_ns: None,
                usage: None,
                record_uuid: None,
            },
        ] {
            assert_eq!(
                projector
                    .apply(&stream.live(call(index), payload))
                    .expect("applies"),
                ApplyOutcome::Applied
            );
        }
    }

    // The delta replay above the consumer's cursor carries the horizon
    // marker exactly once, identical to the snapshot's durable marker.
    let batch = projector.deltas_since(&token, None).expect("cursor valid");
    let is_marker = |notice: &GapNotice| {
        matches!(notice, GapNotice::CoverageDegraded { entity: None, reason }
            if reason
                .detail
                .as_deref()
                .is_some_and(|detail| detail.contains("span-guard tombstones")))
    };
    let delivered: Vec<&GapNotice> = batch
        .gaps
        .iter()
        .filter(|notice| is_marker(notice))
        .collect();
    assert_eq!(
        delivered.len(),
        1,
        "the marker coalesces to one delivery-log entry across drop sweeps: {:?}",
        batch.gaps
    );
    let snapshot = projector.snapshot();
    let presented = snapshot
        .gaps
        .iter()
        .find(|notice| is_marker(notice))
        .expect("the snapshot presents the durable marker");
    assert_eq!(
        delivered[0], presented,
        "the delivered marker is the snapshot's durable marker"
    );
}

/// Retire/revive churn keeps the retirement-order structure in lockstep with
/// the live tombstones: a genuinely newer fact for a tombstoned entity
/// revives its guard AND removes its order entry, so repeated
/// higher-revision updates over the same entities never grow the order past
/// the tombstone bound — each round's retirement sweep replaces the order
/// instead of stacking stale entries on it.
#[test]
fn retire_revive_churn_keeps_the_retirement_order_bounded() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = Projector::with_window_capacity(
        RunIdentity {
            run_id: "run-span-churn".to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        capabilities(),
        clock.clone(),
        8,
    )
    .expect("valid identity");
    let mut stream = Stream::new("run-span-churn");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    for envelope in [
        stream.seed(&repetitions, 1),
        stream.opened(0, 0),
        stream.started(0, 1, &key, false),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // One more nonterminal entity than the hot bound, kept fixed across
    // rounds: the entities cycle between hot and tombstoned instead of the
    // working set growing.
    let call = |call_index: u64| EntityId::ModelCall {
        trial: key.clone(),
        session: "[]".to_owned(),
        call_index,
    };
    let started = |stream: &mut Stream, call_index: u64| {
        stream.live(
            call(call_index),
            ObservationPayload::ModelCallStarted {
                max_output_tokens: None,
            },
        )
    };
    let entity_count = bounds::MAX_RETAINED_SPAN_GUARDS as u64 + 1;
    for index in 0..entity_count {
        assert_eq!(
            projector
                .apply(&started(&mut stream, index))
                .expect("applies"),
            ApplyOutcome::Applied
        );
    }
    // The first sweep retired the overflow oldest-first into tombstones.
    let overflow = entity_count as usize - bounds::MAX_RETAINED_SPAN_GUARDS / 4 * 3;
    let (hot, tombstoned, ordered) = projector.span_guard_retention();
    assert_eq!(hot, bounds::MAX_RETAINED_SPAN_GUARDS / 4 * 3);
    assert_eq!(tombstoned, overflow);
    assert_eq!(ordered, tombstoned);
    assert!(tombstoned > 0);

    // Bookkeeping for the churn rounds: the hot population in age order
    // (oldest first) and the tombstoned population the next round revives.
    let mut tombstoned: Vec<u64> = (0..overflow as u64).collect();
    let mut hot_aged: std::collections::VecDeque<u64> = (overflow as u64..entity_count).collect();
    // Every round revives each tombstoned entity with a genuinely newer
    // start (the stream's revisions only ever advance); the revivals build
    // the hot overflow that trips exactly one sweep on the final revival,
    // re-retiring the oldest hot entities — the rounds churn the same fixed
    // population through retire → revive → retire. The order must track the
    // live tombstones exactly, round after round: one stale entry per
    // revival would stack the order past the tombstone bound.
    let rounds = 4;
    for _ in 0..rounds {
        for &index in &tombstoned {
            assert_eq!(
                projector
                    .apply(&started(&mut stream, index))
                    .expect("applies"),
                ApplyOutcome::Applied
            );
        }
        hot_aged.extend(tombstoned.iter().copied());
        tombstoned = hot_aged.drain(..overflow).collect();
        let (hot, tombstoned_count, ordered) = projector.span_guard_retention();
        assert_eq!(hot, hot_aged.len());
        assert_eq!(tombstoned_count, tombstoned.len());
        assert!(tombstoned_count <= bounds::MAX_RETIRED_SPAN_GUARDS);
        assert_eq!(
            ordered, tombstoned_count,
            "the retirement order stays in lockstep with the live tombstones"
        );
    }
}
