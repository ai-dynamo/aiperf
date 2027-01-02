// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pass@1 estimate never pools score authorities. `harbor_reported`,
//! `aiperf_verified`, and unverified scored terminals each carry their own
//! canonical task-level estimate; the plain `pass_at_1` carries a value only
//! when every contributing terminal shares one authority.

use aiperf_eval::model::observe::capability::Coverage;
use aiperf_eval::model::observe::reducer::ApplyOutcome;
use aiperf_eval::model::observe::snapshot::ScoreAuthority;
use aiperf_eval::model::report::vocabulary::Authority as ReportAuthority;

use crate::model_observe::harness::{
    Stream, TestClock, new_projector, repetition, scored_as, trial,
};

/// Applies every envelope, asserting each is a fresh fact.
fn apply_all(
    projector: &mut aiperf_eval::model::observe::reducer::Projector,
    envelopes: impl IntoIterator<Item = aiperf_eval::model::observe::envelope::ObservationEnvelope>,
) {
    for envelope in envelopes {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }
}

/// One task scored pass under `aiperf_verified`, another scored fail under
/// `harbor_reported`: the authorities never pool. The pooled repetition
/// ratio (0.5) is not an estimate of anything and must never surface as
/// `pass_at_1`.
#[test]
fn score_authorities_never_pool_into_one_estimate() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-authorities", &clock);
    let mut stream = Stream::new("run-authorities");

    let repetitions = [
        repetition("profile-a", "task-1", 0),
        repetition("profile-a", "task-2", 0),
    ];
    let native = trial(&repetitions[0], 0);
    let harbor = trial(&repetitions[1], 0);
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.started(0, 1, &native, false),
            stream.finished(
                0,
                2,
                &native,
                scored_as(true, ReportAuthority::AiperfVerified),
                Some(1.0),
            ),
            stream.started(0, 3, &harbor, false),
            stream.finished(
                0,
                4,
                &harbor,
                scored_as(false, ReportAuthority::HarborReported),
                Some(0.0),
            ),
        ],
    );

    let aggregates = projector.snapshot().aggregates;
    assert_eq!(aggregates.finished_repetitions, 2);
    assert_eq!(aggregates.scored, 2);
    assert_eq!(aggregates.tasks_with_scored_coverage, 2);
    assert_eq!(
        aggregates.pass_at_1, None,
        "two contributing authorities never pool into one estimate"
    );
    // Each authority keeps its own canonical task-level estimate.
    let expected: std::collections::BTreeMap<ScoreAuthority, f64> = [
        (ScoreAuthority::AiperfVerified, 1.0),
        (ScoreAuthority::HarborReported, 0.0),
    ]
    .into_iter()
    .collect();
    assert_eq!(aggregates.pass_at_1_by_authority, expected);

    // The breakdown round-trips on the wire with the vocabulary's
    // snake_case authority tokens as keys.
    let encoded = serde_json::to_string(&aggregates).expect("encodes");
    let value: serde_json::Value = serde_json::from_str(&encoded).expect("valid json");
    assert_eq!(
        value["pass_at_1_by_authority"],
        serde_json::json!({"aiperf_verified": 1.0, "harbor_reported": 0.0})
    );
    assert!(value.get("pass_at_1").is_none(), "pooled estimate absent");
    let decoded: aiperf_eval::model::observe::snapshot::RunAggregates =
        serde_json::from_str(&encoded).expect("decodes");
    assert_eq!(decoded, aggregates);
}

/// Every contributing terminal under one authority: the plain `pass_at_1`
/// carries that authority's estimate and the breakdown agrees.
#[test]
fn a_single_authority_carries_the_plain_estimate() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-one-authority", &clock);
    let mut stream = Stream::new("run-one-authority");

    let repetitions = [
        repetition("profile-a", "task-1", 0),
        repetition("profile-a", "task-2", 0),
    ];
    let first = trial(&repetitions[0], 0);
    let second = trial(&repetitions[1], 0);
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.started(0, 1, &first, false),
            stream.finished(
                0,
                2,
                &first,
                scored_as(true, ReportAuthority::AiperfVerified),
                Some(1.0),
            ),
            stream.started(0, 3, &second, false),
            stream.finished(
                0,
                4,
                &second,
                scored_as(false, ReportAuthority::AiperfVerified),
                Some(0.0),
            ),
        ],
    );

    let aggregates = projector.snapshot().aggregates;
    assert_eq!(aggregates.pass_at_1, Some(0.5));
    assert_eq!(
        aggregates.pass_at_1_by_authority,
        [(ScoreAuthority::AiperfVerified, 0.5)]
            .into_iter()
            .collect()
    );
}

/// A task id shared across profiles pools its repetitions within the one
/// authority (the documented estimator population), while a second
/// authority on another task still never pools with it.
#[test]
fn repetitions_pool_within_a_task_and_authority_but_never_across_authorities() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-authority-populations", &clock);
    let mut stream = Stream::new("run-authority-populations");

    let repetitions = [
        repetition("profile-a", "task-1", 0),
        repetition("profile-b", "task-1", 0),
        repetition("profile-a", "task-2", 0),
    ];
    let a1 = trial(&repetitions[0], 0);
    let b1 = trial(&repetitions[1], 0);
    let a2 = trial(&repetitions[2], 0);
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 2),
            stream.opened(0, 0),
            // task-1 under both profiles, both natively verified: 1/2 passed.
            stream.started(0, 1, &a1, false),
            stream.finished(
                0,
                2,
                &a1,
                scored_as(true, ReportAuthority::AiperfVerified),
                Some(1.0),
            ),
            stream.started(0, 3, &b1, false),
            stream.finished(
                0,
                4,
                &b1,
                scored_as(false, ReportAuthority::AiperfVerified),
                Some(0.0),
            ),
            // task-2 under the foreign-reported authority: passed.
            stream.started(0, 5, &a2, false),
            stream.finished(
                0,
                6,
                &a2,
                scored_as(true, ReportAuthority::HarborReported),
                Some(1.0),
            ),
        ],
    );

    let aggregates = projector.snapshot().aggregates;
    assert_eq!(aggregates.tasks_with_scored_coverage, 2);
    assert_eq!(aggregates.pass_at_1, None, "two authorities never pool");
    // aiperf_verified: task-1 fraction 1/2; harbor_reported: task-2
    // fraction 1/1. A pooled repetition ratio would be 2/3.
    assert_eq!(
        aggregates.pass_at_1_by_authority,
        [
            (ScoreAuthority::AiperfVerified, 0.5),
            (ScoreAuthority::HarborReported, 1.0),
        ]
        .into_iter()
        .collect()
    );
}

/// `Scored { authority: Unverified }` is not verifier evidence. The
/// canonical owner (`eval-report`'s `classify_verification`) classifies
/// unverified replay as excluded with invalid-verifier evidence, and
/// unverified replay contributes no accuracy sample. It must enter NO pass@1
/// population: no per-authority estimate, no pooling, no scored coverage —
/// its presence is excluded coverage, never an estimate.
#[test]
fn unverified_authority_contributes_no_accuracy_sample() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-unverified", &clock);
    let mut stream = Stream::new("run-unverified");

    let repetitions = [
        repetition("profile-a", "task-1", 0),
        repetition("profile-a", "task-2", 0),
    ];
    let verified = trial(&repetitions[0], 0);
    let unverified = trial(&repetitions[1], 0);
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.started(0, 1, &verified, false),
            stream.finished(
                0,
                2,
                &verified,
                scored_as(true, ReportAuthority::AiperfVerified),
                Some(1.0),
            ),
            stream.started(0, 3, &unverified, false),
            stream.finished(
                0,
                4,
                &unverified,
                scored_as(true, ReportAuthority::Unverified),
                Some(1.0),
            ),
        ],
    );

    let aggregates = projector.snapshot().aggregates;
    assert_eq!(aggregates.finished_repetitions, 2);
    assert_eq!(
        aggregates.scored, 1,
        "unverified replay is not scored evidence"
    );
    assert_eq!(
        aggregates.excluded, 1,
        "unverified replay counts as excluded coverage, matching the \
         canonical owner's invalid-verifier exclusion"
    );
    assert_eq!(aggregates.tasks_with_scored_coverage, 1);
    assert_eq!(
        aggregates.pass_at_1_by_authority,
        [(ScoreAuthority::AiperfVerified, 1.0)]
            .into_iter()
            .collect(),
        "the unverified terminal never keys an estimate"
    );
    // One contributing authority carries the plain estimate; unverified
    // replay neither pools into it nor suppresses it as a second authority.
    assert_eq!(aggregates.pass_at_1, Some(1.0));
    assert_eq!(
        aggregates.scoring_coverage,
        Coverage {
            known: 1,
            unknown: 1
        },
        "the unverified terminal stays visible as uncovered, never zero-filled"
    );
}
