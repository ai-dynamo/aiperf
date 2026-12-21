// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A trial-page token minted at one projection boundary must serve rows as
//! of that boundary or refuse with a typed resync — never return rows
//! reflecting later revisions, and never silently rebase a page chain's
//! boundary forward.
//!
//! The seeded membership fixes the stable repetition ordering, so a page is
//! servable exactly while no trial-row content has changed since the
//! token's boundary; run-scoped facts (generation lifecycle, admission,
//! streamed run summaries) do not disturb an in-flight page chain.

use aiperf_eval::model::observe::error::{ObserveError, ResyncReason};
use aiperf_eval::model::observe::identity::EntityId;
use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::observe::reducer::{ApplyOutcome, CursorToken};
use aiperf_eval::model::wire::trial::stage::TrialStage;

use crate::model_observe::harness::{
    Stream, TestClock, new_projector, repetition, scored, trial, trial_entity,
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

/// Five repetitions, two rows per page: the chain walks all three pages.
fn five_trial_projector(
    clock: &std::sync::Arc<TestClock>,
) -> (aiperf_eval::model::observe::reducer::Projector, Stream) {
    let mut projector = new_projector("run-pagination", clock);
    let mut stream = Stream::new("run-pagination");
    let repetitions: Vec<_> = (0..5)
        .map(|task| repetition("profile-a", &format!("task-{task}"), 0))
        .collect();
    let seed = stream.seed(&repetitions, 2);
    let opened = stream.opened(0, 0);
    apply_all(&mut projector, [seed, opened]);
    (projector, stream)
}

/// A trial-content change after the token's boundary refuses the page with
/// a typed resync; run-scoped facts in between do not.
#[test]
fn a_page_token_refuses_once_trial_rows_have_moved() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let (mut projector, mut stream) = five_trial_projector(&clock);

    let first = projector.snapshot_with(2, None);
    let cursor = first.next_cursor.clone().expect("three pages remain");

    // Run-scoped facts do not disturb the chain: the page still serves.
    apply_all(
        &mut projector,
        [stream.live(
            EntityId::Run,
            ObservationPayload::AdmissionPaused {
                is_paused: true,
                reason: None,
                generation: 0,
            },
        )],
    );
    let page = projector
        .repetitions_page(&cursor, None, 2)
        .expect("run-scoped facts never rebase trial rows");
    assert_eq!(page.repetitions.len(), 2);

    // A trial-row change after the boundary refuses the minted token.
    let key = trial(&repetition("profile-a", "task-0", 0), 0);
    apply_all(&mut projector, [stream.started(0, 1, &key, false)]);
    assert!(
        matches!(
            projector.repetitions_page(&cursor, None, 2),
            Err(ObserveError::ResyncRequired {
                reason: ResyncReason::QueryChanged,
            })
        ),
        "a page token whose boundary no longer matches the rows must refuse"
    );
    assert!(
        matches!(
            projector.repetitions_page(&page.next_cursor.expect("mid-chain token"), None, 2),
            Err(ObserveError::ResyncRequired {
                reason: ResyncReason::QueryChanged,
            })
        ),
        "every token in the chain is bound to the minted boundary"
    );

    // Provisional trial-scoped facts (stages, settled calls) move the rows
    // too: they change `last_activity_at_ns` and `settled_calls`.
    let (mut projector, mut stream) = five_trial_projector(&clock);
    let cursor = projector
        .snapshot_with(2, None)
        .next_cursor
        .expect("pages remain");
    apply_all(
        &mut projector,
        [stream.live(
            trial_entity(&trial(&repetition("profile-a", "task-4", 0), 0)),
            ObservationPayload::TrialStageChanged {
                stage: TrialStage::Agent,
            },
        )],
    );
    assert!(matches!(
        projector.repetitions_page(&cursor, None, 2),
        Err(ObserveError::ResyncRequired {
            reason: ResyncReason::QueryChanged,
        })
    ));
}

/// An undisturbed chain walks every page; each next token carries the
/// ORIGINAL minted boundary — the chain never silently rebases forward.
#[test]
fn an_undisturbed_page_chain_keeps_its_minted_boundary() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let (mut projector, mut stream) = five_trial_projector(&clock);

    let first = projector.snapshot_with(2, None);
    let boundary = first.snapshot_revision;
    assert_eq!(first.repetitions.len(), 2);

    // A run-scoped fact lands between pages: the chain must not rebase.
    apply_all(
        &mut projector,
        [stream.live(
            EntityId::Run,
            ObservationPayload::AdmissionPaused {
                is_paused: false,
                reason: None,
                generation: 0,
            },
        )],
    );
    assert!(projector.revision() > boundary);

    let second_cursor = first.next_cursor.expect("page two");
    let second = projector
        .repetitions_page(&second_cursor, None, 2)
        .expect("rows undisturbed since the boundary");
    assert_eq!(second.repetitions.len(), 2);
    let third_cursor = second.next_cursor.expect("page three");
    let decoded = CursorToken::decode(&third_cursor).expect("decodes");
    assert_eq!(
        decoded.revision, boundary,
        "the chain keeps the minted boundary; it never silently rebases"
    );

    let third = projector
        .repetitions_page(&third_cursor, None, 2)
        .expect("rows undisturbed since the boundary");
    assert_eq!(third.repetitions.len(), 1);
    assert!(third.next_cursor.is_none());

    let walked: Vec<_> = first
        .repetitions
        .iter()
        .chain(second.repetitions.iter())
        .chain(third.repetitions.iter())
        .map(|row| row.repetition.clone())
        .collect();
    assert_eq!(walked.len(), 5, "the pages tile the membership ordering");
}

/// A page token from beyond the projection fails closed, exactly like a
/// subscription cursor from the future.
#[test]
fn a_page_token_from_beyond_the_projection_fails_closed() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let (projector, _stream) = five_trial_projector(&clock);
    let future = CursorToken {
        run_id: "run-pagination".to_owned(),
        observation_epoch: aiperf_eval::model::observe::identity::ObservationEpoch(0),
        revision: projector.revision() + 100,
        query_fingerprint: None,
        position: Some(2),
    }
    .encode();
    assert!(matches!(
        projector.repetitions_page(&future, None, 2),
        Err(ObserveError::CursorInvalid { .. })
    ));
}

/// A finished trial's row content moving between pages — a terminal landing
/// after the boundary — refuses the minted token just like a start does.
#[test]
fn a_terminal_landing_after_the_boundary_refuses_the_token() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let (mut projector, mut stream) = five_trial_projector(&clock);
    let key = trial(&repetition("profile-a", "task-1", 0), 0);
    apply_all(&mut projector, [stream.started(0, 1, &key, false)]);

    let cursor = projector
        .snapshot_with(2, None)
        .next_cursor
        .expect("pages remain");
    apply_all(
        &mut projector,
        [stream.finished(0, 2, &key, scored(true), Some(1.0))],
    );
    assert!(matches!(
        projector.repetitions_page(&cursor, None, 2),
        Err(ObserveError::ResyncRequired {
            reason: ResyncReason::QueryChanged,
        })
    ));
}
