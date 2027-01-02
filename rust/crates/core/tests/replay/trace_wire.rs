// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The replay trace wire, named from outside the crate as `workloads` and
//! `engine` will name it.

use std::num::NonZeroU32;

use aiperf_core::clock::LogicalInstant;
use aiperf_core::config::model::DispatchMode;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::replay::{
    ErrorClass, IdentityPolicy, Observation, ObservationClass, REPLAY_TRACE_VERSION, ReplayContext,
    ReplayTrace, ReplayTraceValidationError, RequestId, RngPolicy, TerminalStatus, Topology,
};
use aiperf_core::rng::RuntimeRngBackend;
use serde_json::json;

const FIRST: &str = "0193a0c4-7d2e-8f00-8000-000000000001";
const SECOND: &str = "0193a0c4-7d2e-8f00-8000-000000000002";
const THIRD: &str = "0193a0c4-7d2e-8f00-8000-000000000003";

fn request(text: &str) -> RequestId {
    RequestId::from_uuid(uuid::Uuid::parse_str(text).unwrap())
}

fn one() -> NonZeroU32 {
    NonZeroU32::new(1).unwrap()
}

fn trace() -> ReplayTrace {
    ReplayTrace {
        context: ReplayContext {
            trace_version: REPLAY_TRACE_VERSION,
            workload: ArtifactDigest::from_bytes(b"prepared input"),
            seed: 42,
            rng: RngPolicy::new(RuntimeRngBackend::Python),
            identity: IdentityPolicy::CoordinateV1,
            topology: Topology {
                worker_groups: one(),
                workers_per_group: one(),
            },
            dispatch: DispatchMode::Centralized,
            origin: LogicalInstant::from_nanos(-100),
        },
        observations: vec![
            Observation {
                at: LogicalInstant::from_nanos(10),
                request: request(FIRST),
                class: ObservationClass::Admitted { reused_tokens: 16 },
            },
            Observation {
                at: LogicalInstant::from_nanos(20),
                request: request(FIRST),
                class: ObservationClass::Tokens {
                    count: NonZeroU32::new(3).unwrap(),
                },
            },
            Observation {
                at: LogicalInstant::from_nanos(30),
                request: request(FIRST),
                class: ObservationClass::Terminal {
                    status: TerminalStatus::Completed,
                    cached_tokens: Some(16),
                    error: None,
                },
            },
            Observation {
                at: LogicalInstant::from_nanos(30),
                request: request(SECOND),
                class: ObservationClass::Terminal {
                    status: TerminalStatus::Rejected,
                    cached_tokens: None,
                    error: Some(ErrorClass::ContextOverflow),
                },
            },
            Observation {
                at: LogicalInstant::from_nanos(40),
                request: request(THIRD),
                class: ObservationClass::Terminal {
                    status: TerminalStatus::Failed,
                    cached_tokens: None,
                    error: Some(ErrorClass::Transport(ErrorKind::Timeout)),
                },
            },
        ],
    }
}

#[test]
fn replay_trace_wire_is_pinned_and_round_trips() {
    let trace = trace();
    trace.validate().unwrap();
    let wire = serde_json::to_value(&trace).unwrap();
    assert_eq!(
        wire,
        json!({
            "context": {
                "trace_version": 1,
                "workload": ArtifactDigest::from_bytes(b"prepared input").as_str(),
                "seed": 42,
                "rng": {"backend": "python", "algorithm_version": 1},
                "identity": "coordinate_v1",
                "topology": {"worker_groups": 1, "workers_per_group": 1},
                "dispatch": "centralized",
                "origin": -100,
            },
            "observations": [
                {"at": 10, "request": FIRST, "class": {"kind": "admitted", "reused_tokens": 16}},
                {"at": 20, "request": FIRST, "class": {"kind": "tokens", "count": 3}},
                {"at": 30, "request": FIRST, "class": {
                    "kind": "terminal", "status": "completed", "cached_tokens": 16, "error": null,
                }},
                {"at": 30, "request": SECOND, "class": {
                    "kind": "terminal", "status": "rejected", "cached_tokens": null,
                    "error": "context_overflow",
                }},
                {"at": 40, "request": THIRD, "class": {
                    "kind": "terminal", "status": "failed", "cached_tokens": null,
                    "error": {"transport": "Timeout"},
                }},
            ],
        })
    );
    let decoded: ReplayTrace = serde_json::from_value(wire).unwrap();
    assert_eq!(decoded, trace);
}

fn assert_invalid_trace(trace: ReplayTrace, expected: ReplayTraceValidationError) {
    assert_eq!(trace.validate(), Err(expected));
    let wire = serde_json::to_value(&trace).unwrap();
    let error = serde_json::from_value::<ReplayTrace>(wire)
        .unwrap_err()
        .to_string();
    let expected_message = expected.to_string();
    assert!(
        error.contains(expected_message.as_str()),
        "deserialization error {error:?} does not contain {expected_message:?}"
    );
}

#[test]
fn trace_validation_rejects_pre_origin_and_out_of_order_observations() {
    let mut pre_origin = trace();
    pre_origin.observations[0].at = LogicalInstant::from_nanos(-101);
    assert_invalid_trace(
        pre_origin,
        ReplayTraceValidationError::ObservationBeforeOrigin {
            index: 0,
            at: LogicalInstant::from_nanos(-101),
            origin: LogicalInstant::from_nanos(-100),
        },
    );

    let mut out_of_order = trace();
    out_of_order.observations[0].at = LogicalInstant::from_nanos(50);
    assert_invalid_trace(
        out_of_order,
        ReplayTraceValidationError::ObservationsOutOfOrder {
            index: 1,
            previous_at: LogicalInstant::from_nanos(50),
            at: LogicalInstant::from_nanos(20),
        },
    );
}

#[test]
fn trace_validation_rejects_duplicate_and_post_terminal_observations() {
    let mut duplicate = trace();
    duplicate.observations.push(Observation {
        at: LogicalInstant::from_nanos(50),
        request: request(FIRST),
        class: ObservationClass::Terminal {
            status: TerminalStatus::Completed,
            cached_tokens: None,
            error: None,
        },
    });
    assert_invalid_trace(
        duplicate,
        ReplayTraceValidationError::DuplicateTerminal {
            index: 5,
            request: request(FIRST),
        },
    );

    let mut post_terminal = trace();
    post_terminal.observations.push(Observation {
        at: LogicalInstant::from_nanos(50),
        request: request(FIRST),
        class: ObservationClass::Tokens { count: one() },
    });
    assert_invalid_trace(
        post_terminal,
        ReplayTraceValidationError::ObservationAfterTerminal {
            index: 5,
            request: request(FIRST),
        },
    );
}

#[test]
fn trace_validation_rejects_errors_for_completed_and_canceled_terminals() {
    for status in [TerminalStatus::Completed, TerminalStatus::Canceled] {
        let mut invalid = trace();
        invalid.observations[2].class = ObservationClass::Terminal {
            status,
            cached_tokens: Some(16),
            error: Some(ErrorClass::ContextOverflow),
        };
        assert_invalid_trace(
            invalid,
            ReplayTraceValidationError::UnexpectedTerminalError {
                index: 2,
                request: request(FIRST),
                status,
            },
        );
    }
}

#[test]
fn another_trace_version_is_refused_by_name() {
    let mut wire = serde_json::to_value(trace()).unwrap();
    wire["context"]["trace_version"] = json!(REPLAY_TRACE_VERSION + 1);
    let error = serde_json::from_value::<ReplayTrace>(wire)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("replay trace version 2 is not readable by this build"),
        "{error}"
    );
}

#[test]
fn unknown_fields_and_empty_token_deliveries_are_refused() {
    let mut extra = serde_json::to_value(trace()).unwrap();
    extra["context"]["clock"] = json!("wall");
    assert!(serde_json::from_value::<ReplayTrace>(extra).is_err());

    let mut extra_class_field = serde_json::to_value(trace()).unwrap();
    extra_class_field["observations"][1]["class"]["token_ids"] = json!([7]);
    assert!(serde_json::from_value::<ReplayTrace>(extra_class_field).is_err());

    let mut zero = serde_json::to_value(trace()).unwrap();
    zero["observations"][1]["class"]["count"] = json!(0);
    assert!(serde_json::from_value::<ReplayTrace>(zero).is_err());

    let mut no_workers = serde_json::to_value(trace()).unwrap();
    no_workers["context"]["topology"]["workers_per_group"] = json!(0);
    assert!(serde_json::from_value::<ReplayTrace>(no_workers).is_err());
}

#[test]
fn request_id_is_the_uuid_a_request_carries() {
    let uuid = uuid::Uuid::parse_str(FIRST).unwrap();
    let id = RequestId::from_uuid(uuid);
    assert_eq!(id.as_uuid(), uuid);
    assert_eq!(id.to_string(), FIRST);
    // The AISim seam carries the same identity as UUID bytes.
    let bytes = *uuid.as_bytes();
    assert_eq!(RequestId::from_uuid(uuid::Uuid::from_bytes(bytes)), id);
    assert!(request(FIRST) < request(SECOND));
}

#[test]
fn logical_instants_order_and_serialize_as_signed_nanoseconds() {
    let early = LogicalInstant::from_nanos(-5);
    let late = LogicalInstant::from_nanos(5);
    assert!(early < late);
    assert_eq!(early.as_nanos(), -5);
    assert_eq!(early.to_string(), "-5ns");
    assert_eq!(serde_json::to_value(late).unwrap(), json!(5));
    assert_eq!(
        serde_json::from_value::<LogicalInstant>(json!(-5)).unwrap(),
        early
    );
}

#[test]
fn rng_backends_pin_their_canonical_spelling_and_algorithm_version() {
    for backend in [RuntimeRngBackend::Rust, RuntimeRngBackend::Python] {
        assert_eq!(
            serde_json::to_value(backend).unwrap(),
            json!(backend.as_str())
        );
        assert_eq!(backend.algorithm_version(), NonZeroU32::MIN);
        let policy = RngPolicy::new(backend);
        assert_eq!(policy.backend, backend);
        assert_eq!(policy.algorithm_version, backend.algorithm_version());
    }
}
