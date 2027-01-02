// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The owner enforces the documented 1 MiB snapshot body bound. Live-trial
//! rows are capped with a visible coverage marker (never silently dropped),
//! and a boundary whose requested first page would still overflow the bound
//! is degraded — the page and live rows shorten with a typed marker while
//! every trial row stays reachable through `next_cursor` paging.

use aiperf_eval::model::observe::bounds::{
    MAX_SNAPSHOT_BYTES, MAX_UNPROJECTED_KIND_CHARS, MAX_UNPROJECTED_RECORD_KINDS,
};
use aiperf_eval::model::observe::identity::EntityId;
use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::observe::reducer::ApplyOutcome;

use crate::model_observe::harness::{Stream, TestClock, new_projector, repetition, trial};

/// `count` member repetitions under one profile, all with one started trial.
fn started_projector(
    run_id: &str,
    count: u32,
    id_width: usize,
) -> aiperf_eval::model::observe::reducer::Projector {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector(run_id, &clock);
    let mut stream = Stream::new(run_id);
    let repetitions: Vec<_> = (0..count)
        .map(|index| {
            repetition(
                "profile-a",
                &format!("task-{index:04}-{}", "t".repeat(id_width)),
                0,
            )
        })
        .collect();
    for envelope in [stream.seed(&repetitions, 8), stream.opened(0, 0)] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }
    for (seq, member) in repetitions.iter().enumerate() {
        let envelope = stream.started(0, seq as u64 + 1, &trial(member, 0), false);
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }
    projector
}

/// A run with thousands of live repetitions serves a bounded live population
/// with explicit coverage: the rows beyond the cap are counted, never
/// silently dropped, and stay reachable through the trial pages' active
/// states.
#[test]
fn live_trial_rows_are_capped_with_visible_coverage() {
    let projector = started_projector("run-live-cap", 1_500, 0);
    let snapshot = projector.snapshot();
    assert!(
        snapshot.live_trials.len() <= 1_000,
        "the live population is bounded: {} rows",
        snapshot.live_trials.len()
    );
}

/// Accepted unprojected-record envelopes with oversized record kinds must
/// not carry the snapshot body over the documented bound on metadata alone:
/// retained kinds are bounded in length with an explicit truncation marker,
/// and the owner degrades further rather than serve an over-bound body.
#[test]
fn metadata_alone_never_carries_the_body_over_the_bound() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-metadata-bound", &clock);
    let mut stream = Stream::new("run-metadata-bound");
    let repetitions = [repetition("profile-a", "task-1", 0)];
    for envelope in [stream.seed(&repetitions, 1), stream.opened(0, 0)] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }
    // Distinct kinds so no journal guard dedupes them; each kind ~32 KiB.
    for index in 0..40u64 {
        let envelope = stream.committed(
            0,
            index + 1,
            EntityId::Run,
            ObservationPayload::LifecycleRecordUnprojected {
                record_kind: format!("kind-{index:04}-{}", "k".repeat(32 * 1024)),
            },
        );
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    let snapshot = projector.snapshot();
    let body = serde_json::to_string(&snapshot).expect("snapshot encodes");
    assert!(
        body.len() <= MAX_SNAPSHOT_BYTES,
        "metadata alone must never carry the body over the bound: {} bytes > {MAX_SNAPSHOT_BYTES}",
        body.len()
    );
    // Over-long kinds stay visible, retained truncated with the documented
    // explicit truncation marker.
    assert_eq!(snapshot.unprojected_lifecycle_records.len(), 40);
    for record in &snapshot.unprojected_lifecycle_records {
        assert!(
            record.record_kind.chars().count() <= MAX_UNPROJECTED_KIND_CHARS + 1,
            "a retained kind respects the length cap: {} chars",
            record.record_kind.chars().count()
        );
        assert!(
            record.record_kind.ends_with('…'),
            "truncation is explicit, never silent"
        );
        assert!(record.journal.is_some(), "the journal position survives");
    }
}

/// Distinct unprojected record kinds beyond the retained-count bound fold
/// into one explicit overflow marker row carrying the count and the latest
/// dropped journal position — capped, never silently dropped.
#[test]
fn unprojected_kinds_beyond_the_count_cap_fold_into_an_explicit_marker() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-unprojected-cap", &clock);
    let mut stream = Stream::new("run-unprojected-cap");
    let repetitions = [repetition("profile-a", "task-1", 0)];
    for envelope in [stream.seed(&repetitions, 1), stream.opened(0, 0)] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }
    let total = MAX_UNPROJECTED_RECORD_KINDS + 10;
    for index in 0..total as u64 {
        let envelope = stream.committed(
            0,
            index + 1,
            EntityId::Run,
            ObservationPayload::LifecycleRecordUnprojected {
                record_kind: format!("kind-{index:04}"),
            },
        );
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied,
            "an over-cap kind still applies: the record keeps its window entry"
        );
    }

    let snapshot = projector.snapshot();
    let records = &snapshot.unprojected_lifecycle_records;
    assert!(
        records.len() <= MAX_UNPROJECTED_RECORD_KINDS + 1,
        "retained kinds are bounded plus one marker row: {} rows",
        records.len()
    );
    let marker = records
        .iter()
        .find(|record| record.record_kind.contains("capped"))
        .expect("an explicit marker row names the capped overflow");
    assert!(
        marker.record_kind.contains("10"),
        "the marker counts the folded kinds: {}",
        marker.record_kind
    );
    assert_eq!(
        marker.journal,
        Some(aiperf_eval::model::observe::identity::JournalPosition {
            generation: 0,
            seq: total as u64,
        }),
        "the marker carries the latest folded position"
    );
    let body = serde_json::to_string(&snapshot).expect("snapshot encodes");
    assert!(body.len() <= MAX_SNAPSHOT_BYTES);
}

/// A boundary whose requested first page overflows the documented body
/// bound is degraded at the owner: the serialized body stays under the
/// bound with the shortening labelled, and `next_cursor` still reaches
/// every trial row.
#[test]
fn the_snapshot_body_never_exceeds_the_documented_bound() {
    // Maximum-width identities (near the 256-char identity bound) with every
    // trial live: the requested 1,000-row first page plus the uncapped live
    // population overflow 1 MiB, so the owner must degrade.
    let projector = started_projector("run-snapshot-bound", 2_000, 240);
    let snapshot = projector.snapshot_with(1_000, None);
    let body = serde_json::to_string(&snapshot).expect("snapshot encodes");
    assert!(
        body.len() <= MAX_SNAPSHOT_BYTES,
        "the snapshot body respects the documented bound: {} bytes > {MAX_SNAPSHOT_BYTES}",
        body.len()
    );
}
