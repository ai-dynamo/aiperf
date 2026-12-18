// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixture-drift guard: the shipped browser fixtures must keep decoding
//! against the final snapshot shape and envelope wire format.
//!
//! The fixtures live with the canonical browser assets
//! (the aiperf crate's checked-in browser assets); this suite deserializes
//! `sample-snapshot.json` as [`ObserveSnapshot`] and every line of
//! `sample-events.jsonl` as an [`ObservationEnvelope`], then applies the
//! events above the snapshot's stream boundary to prove the two fixtures
//! stay coherent with each other.

use std::path::PathBuf;

use aiperf_eval::model::observe::envelope::ObservationEnvelope;
use aiperf_eval::model::observe::identity::JournalPosition;
use aiperf_eval::model::observe::reducer::{ApplyOutcome, Projector};
use aiperf_eval::model::observe::schema::OBSERVE_SCHEMA;
use aiperf_eval::model::observe::snapshot::ObserveSnapshot;

use crate::model_observe::harness::{Stream, TestClock, capabilities};

/// The fixtures directory, resolved from this crate's manifest.
fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../aiperf/assets/eval/fixtures")
}

/// The shipped snapshot fixture decodes against the final snapshot shape
/// and exercises the full additive contract surface.
#[test]
fn sample_snapshot_decodes_against_the_final_shape() {
    let raw = std::fs::read_to_string(fixtures_dir().join("sample-snapshot.json"))
        .expect("the snapshot fixture is readable");
    let snapshot: ObserveSnapshot =
        serde_json::from_str(&raw).expect("the snapshot fixture decodes as ObserveSnapshot");

    assert_eq!(snapshot.schema, OBSERVE_SCHEMA);
    snapshot
        .run
        .validate()
        .expect("the fixture run id is in bounds");
    // The additive fields are populated.
    assert!(snapshot.stream_boundary.is_some());
    assert!(snapshot.generated_at_ns > 0);
    assert!(!snapshot.unprojected_lifecycle_records.is_empty());
    assert!(snapshot.admission_concurrency.is_some());
    assert!(snapshot.aggregates.not_admitted_repetitions > 0);
    assert!(snapshot.aggregates.pass_at_1.is_some());
    // The canonical population identity holds in the fixture story:
    // requested = finished + pending + not-admitted + active.
    let aggregates = snapshot.aggregates.clone();
    assert_eq!(
        aggregates.requested_repetitions,
        aggregates.finished_repetitions
            + aggregates.pending_repetitions
            + aggregates.not_admitted_repetitions
            + aggregates.active_trials,
        "the fixture keeps every requested repetition in exactly one population"
    );

    // The fixture round-trips byte-semantically through the wire type.
    let encoded = serde_json::to_string(&snapshot).expect("re-encodes");
    let decoded: ObserveSnapshot = serde_json::from_str(&encoded).expect("re-decodes");
    assert_eq!(decoded, snapshot);
}

/// Every line of the shipped event fixture decodes as an envelope, belongs
/// to the snapshot's run and epoch, and sits above the snapshot's stream
/// boundary so a subscribing client dedupes like-with-like.
#[test]
fn sample_events_decode_and_apply_above_the_snapshot_boundary() {
    let snapshot: ObserveSnapshot = serde_json::from_str(
        &std::fs::read_to_string(fixtures_dir().join("sample-snapshot.json"))
            .expect("the snapshot fixture is readable"),
    )
    .expect("the snapshot fixture decodes");
    let boundary = snapshot
        .stream_boundary
        .expect("the snapshot fixture names its stream boundary");

    let raw = std::fs::read_to_string(fixtures_dir().join("sample-events.jsonl"))
        .expect("the event fixture is readable");
    let events: Vec<ObservationEnvelope> = raw
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| ObservationEnvelope::decode(line.as_bytes()).expect("each line decodes"))
        .collect();
    assert!(!events.is_empty());
    for envelope in &events {
        assert_eq!(envelope.run_id, snapshot.run.run_id);
        assert_eq!(envelope.observation_epoch, snapshot.observation_epoch);
        assert!(
            envelope.stream_sequence > boundary,
            "every fixture event is a delta above the snapshot boundary"
        );
    }

    // The events apply cleanly onto a projection seeded with the fixture
    // story's membership: the two fixtures tell one coherent story.
    let mut member_repetitions: Vec<_> = snapshot
        .repetitions
        .iter()
        .map(|row| row.repetition.clone())
        .collect();
    for envelope in &events {
        if let aiperf_eval::model::observe::identity::EntityId::Trial { trial } =
            &envelope.entity_id
            && !member_repetitions.contains(&trial.repetition)
        {
            member_repetitions.push(trial.repetition.clone());
        }
    }
    member_repetitions.sort();

    let clock = TestClock::new(snapshot.generated_at_ns);
    let mut projector = Projector::new(
        snapshot.run.clone(),
        snapshot.observation_epoch,
        capabilities(),
        clock,
    )
    .expect("the fixture identity is in bounds");
    let mut stream = Stream::new(&snapshot.run.run_id);
    let seed = stream.seed(
        &member_repetitions,
        snapshot.admission_concurrency.unwrap_or(1),
    );
    assert_eq!(
        projector.apply(&seed).expect("applies"),
        ApplyOutcome::Applied
    );
    for envelope in &events {
        assert_eq!(
            projector.apply(envelope).expect("fixture events apply"),
            ApplyOutcome::Applied,
            "fixture event {:?} applies as a fresh fact",
            envelope.stream_sequence
        );
    }
    // The applied events move the projection's journal to the fixture's
    // latest committed position.
    assert_eq!(
        projector.snapshot().journal,
        Some(JournalPosition {
            generation: 0,
            seq: 41,
        })
    );
}
