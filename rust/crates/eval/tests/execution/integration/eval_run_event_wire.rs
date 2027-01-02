// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `EvalRunEventV2` wire contract at its boundary: an independently
//! written producer frame decodes strictly, re-encodes byte-identically, and
//! is refused once any part of the contract is violated.
//!
//! The fixture under `tests/fixtures/eval_run_event/` is synthetic (no real
//! run's data) and is written the way a producer outside this crate would
//! write it — explicit field order and wire spellings — so a decoding change
//! that silently accepts a different spelling, or an encoding change that
//! reorders or renames a field, fails here rather than at a live consumer.

use std::io::Cursor;

use crate::model::report::classification::TrialClassification;
use crate::model::report::vocabulary::Authority;
use crate::model::wire::eval_run::event::{
    EVAL_RUN_PROTOCOL_VERSION, EvalRunEventError, EvalRunEventKindV2, EvalRunEventV2,
    MAX_EVAL_RUN_EVENT_FRAME_BYTES, decode_eval_run_event, read_bounded_eval_run_frame,
};
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use aiperf_core::model::agent::stop::AgentStopReason;
use serde_json::{Value, json};

const FRAME: &str = include_str!("../fixtures/eval_run_event/trial_finished.json");

fn expected() -> EvalRunEventV2 {
    EvalRunEventV2::TrialFinished(
        crate::model::wire::eval_run::event::EvalRunTrialFinishedV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::TrialFinished,
            sequence: 9,
            eval_run_id: "run-abc".to_owned(),
            generation: 0,
            observed_at_ns: 1_700_000_000_000_000_000,
            journal_seq: Some(5),
            revision: None,
            trial: TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "bf16".to_owned(),
                    task_id: "alpha".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 1,
            },
            classification: TrialClassification::Scored {
                passed: true,
                authority: Authority::AiperfVerified,
            },
            reward: Some(1.0),
            record: crate::model::wire::trial::identity::RunRelativePath::new(
                "records/bf16/verify-1/verification.json",
            )
            .expect("safe"),
            trajectory_sha256: Some("ab".repeat(32)),
            stop: Some(AgentStopReason::Submitted),
            frozen_patch: true,
            session_retire_errors: 2,
            is_replayed: false,
        },
    )
}

#[test]
fn an_independently_written_frame_decodes_and_re_encodes_byte_identically() {
    let decoded = decode_eval_run_event(FRAME.as_bytes()).expect("the fixture decodes strictly");
    assert_eq!(decoded, expected());
    assert_eq!(decoded.kind(), EvalRunEventKindV2::TrialFinished);
    assert_eq!(decoded.sequence(), 9);
    assert_eq!(decoded.eval_run_id(), "run-abc");
    assert_eq!(decoded.generation(), 0);
    assert_eq!(decoded.journal_seq(), Some(5));
    assert_eq!(decoded.revision(), None);
    assert_eq!(
        decoded.encode().expect("re-encodes"),
        FRAME.trim_end_matches('\n')
    );
}

#[test]
fn the_boundary_refuses_a_frame_that_violates_the_contract() {
    let frame: Value = serde_json::from_str(FRAME).expect("valid json");
    let mutated = |mutate: &dyn Fn(&mut Value)| {
        let mut frame = frame.clone();
        mutate(&mut frame);
        serde_json::to_vec(&frame).expect("re-encodes")
    };

    // An unknown field, an unknown kind, an unknown protocol version, a
    // missing required field, a bad vocabulary spelling, and a claimed
    // journal position on a provisional kind are each refused.
    assert!(matches!(
        decode_eval_run_event(&mutated(&|frame| {
            frame["extra"] = json!(1);
        })),
        Err(EvalRunEventError::Malformed(_))
    ));
    assert!(matches!(
        decode_eval_run_event(&mutated(&|frame| {
            frame["event"] = json!("eval_event");
        })),
        Err(EvalRunEventError::UnknownKind { .. })
    ));
    assert!(matches!(
        decode_eval_run_event(&mutated(&|frame| {
            frame["protocol_version"] = json!(3);
        })),
        Err(EvalRunEventError::UnsupportedVersion { .. })
    ));
    assert!(matches!(
        decode_eval_run_event(&mutated(&|frame| {
            frame.as_object_mut().expect("object").remove("trial");
        })),
        Err(EvalRunEventError::Malformed(_))
    ));
    assert!(matches!(
        decode_eval_run_event(&mutated(&|frame| {
            frame["classification"] =
                json!({"kind": "scored", "passed": "yes", "authority": "aiperf_verified"});
        })),
        Err(EvalRunEventError::Malformed(_))
    ));
    assert!(matches!(
        decode_eval_run_event(&mutated(&|frame| {
            frame["revision"] = json!(1);
        })),
        Err(EvalRunEventError::RevisionRule { .. })
    ));
    assert!(matches!(
        decode_eval_run_event(&mutated(&|frame| {
            frame.as_object_mut().expect("object").remove("journal_seq");
        })),
        Err(EvalRunEventError::JournalPositionRule { .. })
    ));
}

#[test]
fn a_bounded_stream_of_frames_decodes_one_at_a_time() {
    let stream = format!("{FRAME}{FRAME}");
    let mut reader = Cursor::new(stream.into_bytes());
    let mut decoded = 0;
    while let Some(frame) =
        read_bounded_eval_run_frame(&mut reader, MAX_EVAL_RUN_EVENT_FRAME_BYTES).expect("reads")
    {
        assert_eq!(
            decode_eval_run_event(&frame).expect("decodes"),
            expected(),
            "every frame in the stream decodes to the same fact"
        );
        decoded += 1;
    }
    assert_eq!(decoded, 2, "both frames were read");
}
