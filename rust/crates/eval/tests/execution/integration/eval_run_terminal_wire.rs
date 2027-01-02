// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `EvalRunTerminalV2` wire contract at its boundary: an independently
//! written producer frame decodes strictly, re-encodes byte-identically, and
//! is refused once any part of the contract is violated.
//!
//! The fixture under `tests/fixtures/eval_run_terminal/` is synthetic (no real
//! run's data) and is written the way a producer outside this crate would
//! write it — explicit field order and wire spellings — so a decoding change
//! that silently accepts a different spelling, or an encoding change that
//! reorders or renames a field, fails here rather than at a live consumer.

use crate::model::wire::eval_run::event::EvalRunCountsV2;
use crate::model::wire::eval_run::request::{EvalRunRouteV2, EvalRunTokenV2};
use crate::model::wire::eval_run::terminal::{
    EvalRunCompletionKindV2, EvalRunDocumentKindV2, EvalRunDocumentV2, EvalRunOutcomeV2,
    EvalRunTerminalCompletedV2, EvalRunTerminalError, EvalRunTerminalKindV2,
    EvalRunTerminalSummaryV2, EvalRunTerminalV2, decode_eval_run_terminal,
};
use serde_json::{Value, json};

const FRAME: &str = include_str!("../fixtures/eval_run_terminal/completed.json");

fn expected() -> EvalRunTerminalV2 {
    EvalRunTerminalV2::Completed(EvalRunTerminalCompletedV2 {
        protocol_version: 2,
        event: EvalRunTerminalKindV2::Completed,
        session_id: "session-7f3a".to_owned(),
        session_ordinal: 42,
        route: Some(EvalRunRouteV2::SingleTrial),
        completion_kind: EvalRunCompletionKindV2::PackageTerminalResult,
        outcome: Some(EvalRunOutcomeV2 {
            run_dir_ref: EvalRunTokenV2::new("run-dir").expect("a valid token"),
            generation: 0,
            complete: true,
            counts: EvalRunCountsV2 {
                repetitions: 1,
                scored: 1,
                passed: 1,
                ..EvalRunCountsV2::default()
            },
            results_sha256: Some("c".repeat(64)),
            environment: None,
        }),
        summary: EvalRunTerminalSummaryV2 {
            single_trial: Some(
                EvalRunDocumentV2::admit(
                    EvalRunDocumentKindV2::SingleTrialSummary,
                    serde_json::from_value(json!({
                            "agent_kind": "external",
                            "run_dir": "eval-run",
                            "schema_version": "aiperf.eval.run-summary/1",
                    "scope": "single_trial",
                            "stop": "submitted"
                        }))
                    .expect("object"),
                )
                .expect("admitted"),
            ),
            runtime_disclosure: Some(
                EvalRunDocumentV2::admit(
                    EvalRunDocumentKindV2::TerminalRuntimeDisclosure,
                    serde_json::from_value(json!({
                        "budgets": {"policy": "ready_v2"},
                        "implementation_package_version": "aiperf test",
                        "mechanism": {"backend": "docker"},
                        "version": 1
                    }))
                    .expect("object"),
                )
                .expect("admitted"),
            ),
            prepared_image_observations: Some(
                EvalRunDocumentV2::admit(
                    EvalRunDocumentKindV2::PreparedImageObservations,
                    serde_json::from_value(json!({"status": "unrecorded"})).expect("object"),
                )
                .expect("admitted"),
            ),
            retained_verification_pass: None,
            external_wall_time_ns: Some(1_500_000_000),
        },
        exit_code: 0,
    })
}

#[test]
fn an_independently_written_frame_decodes_and_re_encodes_byte_identically() {
    let decoded = decode_eval_run_terminal(FRAME.as_bytes()).expect("the fixture decodes strictly");
    assert_eq!(decoded, expected());
    assert_eq!(decoded.kind(), EvalRunTerminalKindV2::Completed);
    assert_eq!(decoded.route(), Some(EvalRunRouteV2::SingleTrial));
    assert_eq!(decoded.session_id(), "session-7f3a");
    assert_eq!(decoded.session_ordinal(), 42);
    assert_eq!(decoded.exit_code(), 0);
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

    // An unknown field, an unknown kind, an unknown route, an unknown protocol
    // version, a missing required field, a bad digest and an empty report
    // document are each refused.
    assert!(matches!(
        decode_eval_run_terminal(&mutated(&|frame| {
            frame["extra"] = json!(1);
        })),
        Err(EvalRunTerminalError::Malformed(_))
    ));
    assert!(matches!(
        decode_eval_run_terminal(&mutated(&|frame| {
            frame["event"] = json!("finished");
        })),
        Err(EvalRunTerminalError::UnknownKind { .. })
    ));
    assert!(matches!(
        decode_eval_run_terminal(&mutated(&|frame| {
            frame["route"] = json!("fallback");
        })),
        Err(EvalRunTerminalError::Malformed(_))
    ));
    assert!(matches!(
        decode_eval_run_terminal(&mutated(&|frame| {
            frame["protocol_version"] = json!(3);
        })),
        Err(EvalRunTerminalError::UnsupportedVersion { .. })
    ));
    assert!(matches!(
        decode_eval_run_terminal(&mutated(&|frame| {
            frame.as_object_mut().expect("object").remove("outcome");
        })),
        Err(EvalRunTerminalError::MissingRequiredSlot {
            kind: "package_terminal_result",
            slot: "outcome"
        })
    ));
    assert!(matches!(
        decode_eval_run_terminal(&mutated(&|frame| {
            frame["outcome"]["results_sha256"] = json!("short");
        })),
        Err(EvalRunTerminalError::InvalidDigest { .. })
    ));
    // A slot is not a passthrough: an unadmitted key, an unrecognized schema
    // marker and a document admitted for another slot are each refused.
    assert!(matches!(
        decode_eval_run_terminal(&mutated(&|frame| {
            frame["summary"]["runtime_disclosure"]["document"]["endpoint_urls"] =
                json!(["https://user:token@example.invalid/v1"]);
        })),
        Err(EvalRunTerminalError::UnadmittedDocumentKey { .. })
    ));
    // The wrapper version is the envelope's own identity, so an unknown one is
    // refused; the payload's own `version` belongs to the owning decoder and is
    // not re-checked here.
    assert!(matches!(
        decode_eval_run_terminal(&mutated(&|frame| {
            frame["summary"]["runtime_disclosure"]["slot_version"] = json!(2);
        })),
        Err(EvalRunTerminalError::UnknownDocumentVersion { .. })
    ));
    assert!(
        decode_eval_run_terminal(&mutated(&|frame| {
            frame["summary"]["runtime_disclosure"]["document"]["version"] = json!(2);
        }))
        .is_ok(),
        "the payload's own version is the owning decoder's business"
    );
    assert!(matches!(
        decode_eval_run_terminal(&mutated(&|frame| {
            frame["summary"]["runtime_disclosure"]["kind"] = json!("single_trial_summary");
        })),
        Err(EvalRunTerminalError::SlotKindMismatch { .. })
    ));
    assert!(matches!(
        decode_eval_run_terminal(&mutated(&|frame| {
            frame["summary"]["runtime_disclosure"]["document"] = json!({});
        })),
        Err(EvalRunTerminalError::EmptyDocument)
    ));
}
