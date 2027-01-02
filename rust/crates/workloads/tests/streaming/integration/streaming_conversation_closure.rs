// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conversation session closure policy tests.
//!
//! Verifies the five `SessionQuarantineClosureProof` paths through
//! `SessionClosurePolicy::decide`, the `MissingPredecessorPolicy` retirement
//! semantics, and the `ConversationProgramConfig` validation — all without
//! checkpoint participants.
use aiperf_core::model::exchange::catalog::WorkloadDescriptor;
use aiperf_workloads::streaming::{
    failure::SessionFailureCode,
    format::{FormatProjection, FormatStateRetention, StreamingFormatDescriptor},
    identity::ContentDigest,
    session::{
        StreamingSessionProgramFactory,
        closure::{
            MissingPredecessorPolicy, SessionClosureDecision, SessionClosureEvidence,
            SessionClosurePolicy, SessionQuarantineClosureProof,
        },
        conversation::{CONVERSATION_SESSION_PROGRAM_ID, StreamingConversationProgramFactory},
    },
    source::PartitionAccessKind,
    unit::EventTimeUtc,
};
use serde_json::value::RawValue;

fn authored(text: &str) -> Box<RawValue> {
    RawValue::from_string(text.to_string()).expect("valid authored JSON")
}

static CONVERSATION_FORMAT: StreamingFormatDescriptor = StreamingFormatDescriptor {
    id: "test_conversation_format",
    description: "test-only conversation fragment format",
    semantic_digest: ContentDigest::from_bytes([0x0c; 32]),
    media_types: &["application/jsonl"],
    input_schemas: &["test.source.v1"],
    required_access: PartitionAccessKind::Sequential,
    projection: FormatProjection::FullRecord,
    output_schema: "aiperf.stream.session-fragment.v1",
    has_event_time: true,
    has_stable_record_ids: true,
    retention: FormatStateRetention::BoundedMemory,
    supports_virtual_clock: true,
};

static CONVERSATION_WORKLOAD: WorkloadDescriptor = WorkloadDescriptor {
    id: "request_rate",
    description: "test-only workload descriptor",
};

// ---------------------------------------------------------------------------
// SessionQuarantineClosureProof tags
// ---------------------------------------------------------------------------

#[test]
fn closure_proof_tags_are_stable_machine_readable_identifiers() {
    assert_eq!(
        SessionQuarantineClosureProof::AuthoredClose.tag(),
        "authored_close"
    );
    assert_eq!(
        SessionQuarantineClosureProof::HardWatermark.tag(),
        "hard_watermark"
    );
    assert_eq!(
        SessionQuarantineClosureProof::VerifiedFiniteSeal.tag(),
        "verified_finite_seal"
    );
    assert_eq!(
        SessionQuarantineClosureProof::VerifiedCompleteSortedRun.tag(),
        "verified_complete_sorted_run"
    );
    assert_eq!(
        SessionQuarantineClosureProof::ExhaustedMissingPredecessorPolicy.tag(),
        "exhausted_missing_predecessor_policy"
    );
}

// ---------------------------------------------------------------------------
// SessionClosurePolicy::decide — all five proof paths
// ---------------------------------------------------------------------------

#[test]
fn authored_close_always_closes_under_any_policy() {
    let policy = SessionClosurePolicy::default();
    let decision = policy.decide(SessionClosureEvidence::AuthoredClose);
    assert_eq!(
        decision,
        SessionClosureDecision::Close(SessionQuarantineClosureProof::AuthoredClose),
        "an explicit producer-authored close always closes the session"
    );
}

#[test]
fn hard_watermark_past_session_closes_under_default_policy() {
    let policy = SessionClosurePolicy::default();
    let watermark = EventTimeUtc::new(100).expect("valid watermark");
    let session_event_time = EventTimeUtc::new(50).expect("valid session time");
    let decision = policy.decide(SessionClosureEvidence::HardWatermarkPastSession {
        watermark,
        session_event_time,
    });
    assert_eq!(
        decision,
        SessionClosureDecision::Close(SessionQuarantineClosureProof::HardWatermark),
        "a hard watermark beyond the session's last event time closes it"
    );
}

#[test]
fn hard_watermark_before_session_event_time_waits() {
    let policy = SessionClosurePolicy::default();
    let watermark = EventTimeUtc::new(50).expect("valid watermark");
    let session_event_time = EventTimeUtc::new(100).expect("valid session time");
    let decision = policy.decide(SessionClosureEvidence::HardWatermarkPastSession {
        watermark,
        session_event_time,
    });
    assert_eq!(
        decision,
        SessionClosureDecision::Wait,
        "a hard watermark before the session's last event time keeps the session open"
    );
}

#[test]
fn hard_watermark_disabled_by_policy_waits() {
    let policy = SessionClosurePolicy {
        honors_hard_watermark: false,
        ..SessionClosurePolicy::default()
    };
    let watermark = EventTimeUtc::new(200).expect("valid watermark");
    let session_event_time = EventTimeUtc::new(10).expect("valid session time");
    let decision = policy.decide(SessionClosureEvidence::HardWatermarkPastSession {
        watermark,
        session_event_time,
    });
    assert_eq!(
        decision,
        SessionClosureDecision::Wait,
        "a policy with honors_hard_watermark=false ignores hard watermark evidence"
    );
}

#[test]
fn finite_seal_without_gap_closes_with_verified_finite_seal_proof() {
    let policy = SessionClosurePolicy::default();
    let decision = policy.decide(SessionClosureEvidence::FiniteSeal {
        has_causal_gap: false,
    });
    assert_eq!(
        decision,
        SessionClosureDecision::Close(SessionQuarantineClosureProof::VerifiedFiniteSeal),
        "a finite seal with no causal gap closes the session"
    );
}

#[test]
fn finite_seal_with_gap_fails_under_strict_policy() {
    let policy = SessionClosurePolicy {
        finite_seal_requires_complete: true,
        ..SessionClosurePolicy::default()
    };
    let decision = policy.decide(SessionClosureEvidence::FiniteSeal {
        has_causal_gap: true,
    });
    assert!(
        matches!(decision, SessionClosureDecision::Fail(_)),
        "a sealed source cannot resolve a causal gap — it must fail, not wait"
    );
}

#[test]
fn complete_sorted_run_closes_under_default_policy() {
    let policy = SessionClosurePolicy::default();
    let decision = policy.decide(SessionClosureEvidence::CompleteSortedRun {
        is_verified_complete: true,
    });
    assert_eq!(
        decision,
        SessionClosureDecision::Close(SessionQuarantineClosureProof::VerifiedCompleteSortedRun),
    );
}

#[test]
fn partition_eof_without_missing_predecessor_waits() {
    let policy = SessionClosurePolicy::default();
    let decision = policy.decide(SessionClosureEvidence::PartitionEof {
        has_missing_predecessor: false,
    });
    assert_eq!(
        decision,
        SessionClosureDecision::Wait,
        "partition exhaustion alone does not close a session"
    );
}

// ---------------------------------------------------------------------------
// MissingPredecessorPolicy retirement semantics
// ---------------------------------------------------------------------------

#[test]
fn wait_policy_cannot_retire_without_evidence() {
    assert!(!MissingPredecessorPolicy::Wait.can_retire_without_evidence());
}

#[test]
fn spill_drop_and_fail_policies_can_retire_without_evidence() {
    assert!(MissingPredecessorPolicy::Spill.can_retire_without_evidence());
    assert!(MissingPredecessorPolicy::Drop.can_retire_without_evidence());
    assert!(MissingPredecessorPolicy::Fail.can_retire_without_evidence());
}

// ---------------------------------------------------------------------------
// ConversationProgramConfig validation
// ---------------------------------------------------------------------------

#[test]
fn conversation_factory_descriptor_names_canonical_session_program() {
    assert_eq!(
        StreamingConversationProgramFactory.descriptor().id,
        CONVERSATION_SESSION_PROGRAM_ID,
    );
}

#[test]
fn zero_max_active_sessions_is_refused_as_unbounded_causality_state() {
    let error = StreamingConversationProgramFactory
        .validate(
            &authored("{\"max_active_sessions\":0}"),
            &CONVERSATION_FORMAT,
            &CONVERSATION_WORKLOAD,
        )
        .expect_err("a zero session bound is unbounded causality state");
    assert_eq!(
        error,
        aiperf_workloads::streaming::failure::SessionCoordinatorError::session(
            SessionFailureCode::UnboundedCausalityState
        )
    );
}

#[test]
fn default_conversation_config_is_accepted() {
    let result = StreamingConversationProgramFactory.validate(
        &authored("{}"),
        &CONVERSATION_FORMAT,
        &CONVERSATION_WORKLOAD,
    );
    assert!(result.is_ok(), "default conversation config is valid");
}

#[test]
fn conversation_factory_refuses_a_format_with_an_incompatible_schema() {
    static BAD_FORMAT: StreamingFormatDescriptor = StreamingFormatDescriptor {
        id: "bad_format",
        description: "format whose output schema does not match the conversation fragment schema",
        semantic_digest: ContentDigest::from_bytes([0xff; 32]),
        media_types: &["application/jsonl"],
        input_schemas: &["test.source.v1"],
        required_access: PartitionAccessKind::Sequential,
        projection: FormatProjection::FullRecord,
        output_schema: "some.other.schema",
        has_event_time: true,
        has_stable_record_ids: true,
        retention: FormatStateRetention::BoundedMemory,
        supports_virtual_clock: true,
    };
    let error = StreamingConversationProgramFactory
        .validate(&authored("{}"), &BAD_FORMAT, &CONVERSATION_WORKLOAD)
        .expect_err(
            "a format whose output schema is not the conversation fragment schema is refused",
        );
    assert_eq!(
        error,
        aiperf_workloads::streaming::failure::SessionCoordinatorError::session(
            SessionFailureCode::UnsupportedMutation
        )
    );
}
