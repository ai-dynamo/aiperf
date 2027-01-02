// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `EvalRunRequestV2` wire contract at its boundary: an independently
//! written producer frame decodes strictly, re-encodes byte-identically, and
//! is refused once any part of the contract is violated.
//!
//! The fixture under `tests/fixtures/eval_run_request/` is synthetic (no real
//! run's data) and is written the way a producer outside this crate would
//! write it — explicit field order and wire spellings — so a decoding change
//! that silently accepts a different spelling, or an encoding change that
//! reorders or renames a field, fails here rather than at a live consumer.

use std::collections::BTreeMap;

use crate::model::wire::eval_run::request::{
    EvalRunAgentKindV2, EvalRunAgentPresetV2, EvalRunAgentV2, EvalRunAuthoredSourceV2,
    EvalRunConcurrencyV2, EvalRunDatasetV2, EvalRunDatasetVisibilityV2, EvalRunEndpointIdV2,
    EvalRunEndpointProfileV2, EvalRunExecutionFieldsV2, EvalRunFreshIntentV2, EvalRunIntentV2,
    EvalRunLimitsV2, EvalRunOperationV2, EvalRunPresentationV2, EvalRunPrivateFieldV2,
    EvalRunPrivateInputRefV2, EvalRunPrivatePhaseV2, EvalRunRequestError, EvalRunRequestV2,
    EvalRunRetryV2, EvalRunRunOrderV2, EvalRunRunSectionV2, EvalRunSamplingV2,
    EvalRunSandboxBackendV2, EvalRunSandboxV2, EvalRunSchemaV2, EvalRunTokenV2, EvalRunUiV2,
    EvalRunVerifierV2, MAX_EVAL_RUN_REQUEST_BYTES, decode_eval_run_request,
};
use crate::model::wire::policy::{VerifierEgress, VerifyMode};
use serde_json::{Value, json};

const FRAME: &str = include_str!("../fixtures/eval_run_request/fresh_run.json");

fn expected() -> EvalRunRequestV2 {
    EvalRunRequestV2 {
        protocol_version: 2,
        session_id: "session-7f3a".to_owned(),
        intent: EvalRunIntentV2::Run(EvalRunFreshIntentV2 {
            source: EvalRunAuthoredSourceV2::Document,
            execution: EvalRunExecutionFieldsV2 {
                schema: EvalRunSchemaV2::V2,
                dataset: EvalRunDatasetV2::Harbor {
                    fetch: false,
                    max_source_bytes: u64::MAX,
                    max_source_entries: usize::MAX,
                    visibility: EvalRunDatasetVisibilityV2::Private,
                    tasks: vec![EvalRunTokenV2::new("task-0000").expect("a valid token")],
                    selected_ordinals: None,
                },
                endpoint_profiles: BTreeMap::from([(
                    EvalRunTokenV2::new("profile-0000").expect("a valid token"),
                    EvalRunEndpointProfileV2 {
                        endpoint_id: EvalRunEndpointIdV2::Chat,
                        streaming: true,
                        use_legacy_max_tokens: false,
                        api_key_env: Some("OPENAI_API_KEY".to_owned()),
                        auth_type: None,
                        bearer_token_env: None,
                        headers_env: BTreeMap::new(),
                        concurrency: Some(2),
                    },
                )]),
                agent: EvalRunAgentV2 {
                    env: vec!["AGENT_TOKEN".to_owned()],
                    kind: EvalRunAgentKindV2::Native,
                    preset: Some(EvalRunAgentPresetV2::AiperfShellV1),
                    limits: EvalRunLimitsV2 {
                        model_calls: Some(200),
                        ..EvalRunLimitsV2::default()
                    },
                    sampling: Some(EvalRunSamplingV2 {
                        temperature: Some(0.0),
                        max_output_tokens: None,
                    }),
                    delegation: None,
                    provider: None,
                    has_version: false,
                },
                verifier: EvalRunVerifierV2 {
                    env: vec!["AGENT_TOKEN".to_owned()],
                },
                sandbox: Some(EvalRunSandboxV2 {
                    force_build: false,
                    kubernetes: false,
                    backend: EvalRunSandboxBackendV2::Auto,
                    verify: VerifyMode::Authored,
                    verifier_egress: VerifierEgress::Authored,
                    offline_images: None,
                }),
                run: Some(EvalRunRunSectionV2 {
                    repetitions: 2,
                    order: EvalRunRunOrderV2::Interleaved,
                    seed: 7,
                    retry: EvalRunRetryV2::default(),
                    concurrency: EvalRunConcurrencyV2::default(),
                    budgets: None,
                    timeout_multipliers: None,
                }),
                capture: None,
            },
            task_environment: vec!["HARBOR_HOST_TOKEN".to_owned()],
            private_inputs: vec![
                EvalRunPrivateInputRefV2::Environment {
                    phase: EvalRunPrivatePhaseV2::Agent,
                    name: "AGENT_TOKEN".to_owned(),
                    endpoint_profile_id: None,
                },
                EvalRunPrivateInputRefV2::Environment {
                    phase: EvalRunPrivatePhaseV2::Verifier,
                    name: "AGENT_TOKEN".to_owned(),
                    endpoint_profile_id: None,
                },
                EvalRunPrivateInputRefV2::Environment {
                    phase: EvalRunPrivatePhaseV2::Credential,
                    name: "OPENAI_API_KEY".to_owned(),
                    endpoint_profile_id: Some(
                        EvalRunTokenV2::new("profile-0000").expect("a valid token"),
                    ),
                },
                EvalRunPrivateInputRefV2::EndpointExtra {
                    endpoint_profile_id: EvalRunTokenV2::new("profile-0000")
                        .expect("a valid token"),
                },
                EvalRunPrivateInputRefV2::ProfileUrls {
                    endpoint_profile_id: EvalRunTokenV2::new("profile-0000")
                        .expect("a valid token"),
                },
                EvalRunPrivateInputRefV2::ProfileModel {
                    endpoint_profile_id: EvalRunTokenV2::new("profile-0000")
                        .expect("a valid token"),
                },
                EvalRunPrivateInputRefV2::Field {
                    field: EvalRunPrivateFieldV2::RunDir,
                },
                EvalRunPrivateInputRefV2::Field {
                    field: EvalRunPrivateFieldV2::Base,
                },
                EvalRunPrivateInputRefV2::Field {
                    field: EvalRunPrivateFieldV2::DatasetHarborLock,
                },
                EvalRunPrivateInputRefV2::Field {
                    field: EvalRunPrivateFieldV2::DatasetTasks,
                },
                EvalRunPrivateInputRefV2::Field {
                    field: EvalRunPrivateFieldV2::ProfileIds,
                },
                EvalRunPrivateInputRefV2::AuthoredDocument {
                    sha256: "a".repeat(64),
                },
                EvalRunPrivateInputRefV2::Environment {
                    phase: EvalRunPrivatePhaseV2::Task,
                    name: "HARBOR_HOST_TOKEN".to_owned(),
                    endpoint_profile_id: None,
                },
            ],
        }),
        run_dir_ref: Some(EvalRunTokenV2::new("run-dir").expect("a valid token")),
        base_ref: Some(EvalRunTokenV2::new("base").expect("a valid token")),
        presentation: EvalRunPresentationV2 {
            ui: EvalRunUiV2::Dashboard,
            is_explicit: true,
        },
        web: true,
    }
}

#[test]
fn an_independently_written_frame_decodes_and_re_encodes_byte_identically() {
    let decoded = decode_eval_run_request(FRAME.as_bytes()).expect("the fixture decodes strictly");
    assert_eq!(decoded, expected());
    assert_eq!(decoded.intent.operation(), EvalRunOperationV2::Run);
    assert_eq!(decoded.session_id, "session-7f3a");
    assert_eq!(
        decoded.run_dir_ref.as_ref().map(EvalRunTokenV2::as_str),
        Some("run-dir")
    );
    assert_eq!(
        decoded.base_ref.as_ref().map(EvalRunTokenV2::as_str),
        Some("base")
    );
    assert!(decoded.web);
    assert_eq!(
        decoded.encode().expect("re-encodes"),
        FRAME.trim_end_matches('\n')
    );
}

#[test]
fn unknown_execution_policy_keys_are_not_decode_aliases() {
    for (section, key, value) in [
        ("retry", "max_attempts", json!(3)),
        ("concurrency", "attempts", json!("auto")),
    ] {
        let mut frame: Value = serde_json::from_str(FRAME).expect("valid json");
        frame["intent"]["execution"]["run"][section][key] = value;
        assert!(matches!(
            decode_eval_run_request(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunRequestError::Malformed(_))
        ));
    }
}

#[test]
fn the_boundary_refuses_a_frame_that_violates_the_contract() {
    let frame: Value = serde_json::from_str(FRAME).expect("valid json");
    let mutated = |mutate: &dyn Fn(&mut Value)| {
        let mut frame = frame.clone();
        mutate(&mut frame);
        serde_json::to_vec(&frame).expect("re-encodes")
    };

    // An unknown field, an unknown operation tag, an unknown dataset kind, an
    // unknown schema tag, an unknown protocol version, a missing required
    // field and an unresolved private reference are each refused.
    assert!(matches!(
        decode_eval_run_request(&mutated(&|frame| {
            frame["extra"] = json!(1);
        })),
        Err(EvalRunRequestError::Malformed(_))
    ));
    assert!(matches!(
        decode_eval_run_request(&mutated(&|frame| {
            frame["intent"]["operation"] = json!("execute");
        })),
        Err(EvalRunRequestError::UnknownOperation { .. })
    ));
    assert!(matches!(
        decode_eval_run_request(&mutated(&|frame| {
            frame["intent"]["execution"]["dataset"]["kind"] = json!("harbour");
        })),
        Err(EvalRunRequestError::Malformed(_))
    ));
    assert!(matches!(
        decode_eval_run_request(&mutated(&|frame| {
            frame["intent"]["execution"]["dataset"]["unexpected"] = json!("x");
        })),
        Err(EvalRunRequestError::Malformed(_))
    ));
    assert!(matches!(
        decode_eval_run_request(&mutated(&|frame| {
            frame["intent"]["private_inputs"][0]["unexpected"] = json!("x");
        })),
        Err(EvalRunRequestError::Malformed(_))
    ));
    assert!(matches!(
        decode_eval_run_request(&mutated(&|frame| {
            frame["intent"]["execution"]["schema"] = json!("aiperf.eval/3");
        })),
        Err(EvalRunRequestError::Malformed(_))
    ));
    assert!(matches!(
        decode_eval_run_request(&mutated(&|frame| {
            frame["protocol_version"] = json!(3);
        })),
        Err(EvalRunRequestError::UnsupportedVersion { .. })
    ));
    // A reference without its private binding is a mismatched pair, not a
    // silently absent location.
    assert!(matches!(
        decode_eval_run_request(&mutated(&|frame| {
            frame.as_object_mut().expect("object").remove("run_dir_ref");
        })),
        Err(EvalRunRequestError::UnresolvedPrivateInput { what }) if what == "run_dir"
    ));
    assert!(matches!(
        decode_eval_run_request(&mutated(&|frame| {
            frame["intent"]["private_inputs"]
                .as_array_mut()
                .expect("array")
                .push(json!({
                    "kind": "endpoint_extra",
                    "endpoint_profile_id": "fp8"
                }));
        })),
        Err(EvalRunRequestError::UnresolvedPrivateInput { .. })
    ));
    assert!(matches!(
        decode_eval_run_request(&mutated(&|frame| {
            frame["intent"]["private_inputs"][11]["sha256"] = json!("not-a-digest");
        })),
        Err(EvalRunRequestError::InvalidDigest { .. })
    ));

    // A field whose whole value travels privately is not a request field, so
    // adding one back is an unknown field rather than a silently accepted
    // literal.
    for (path, value) in [
        (
            "endpoint_profiles.bf16.urls",
            json!(["https://user:token@example.invalid/v1"]),
        ),
        ("agent.command", json!(["agent", "--token", "secret"])),
        (
            "dataset.repositories",
            json!({"https://user:token@x.invalid": "/tmp/r"}),
        ),
    ] {
        assert!(
            matches!(
                decode_eval_run_request(&mutated(&|frame| {
                    let mut cursor = &mut frame["intent"]["execution"];
                    let mut segments = path.split('.');
                    let last = segments.next_back().expect("a leaf");
                    for segment in segments {
                        cursor = &mut cursor[segment];
                    }
                    cursor[last] = value.clone();
                })),
                Err(EvalRunRequestError::Malformed(_))
            ),
            "{path} must not be a request field"
        );
    }
}

#[test]
fn an_oversized_frame_is_refused_before_parsing() {
    let frame = vec![b' '; MAX_EVAL_RUN_REQUEST_BYTES + 1];
    assert!(matches!(
        decode_eval_run_request(&frame),
        Err(EvalRunRequestError::Oversize { .. })
    ));
}
