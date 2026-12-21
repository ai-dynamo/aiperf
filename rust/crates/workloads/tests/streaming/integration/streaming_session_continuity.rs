// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conversation session-program surface for the `conversation` program.
//!
//! This suite covers the canonical capability descriptor and validation
//! refusals for unbounded causality state and unmatched fragment schemas.
//! It does not establish cross-partition continuity, checkpoint/restart
//! survival or endpoint-reply folding; those require execution-level coverage.

use aiperf_core::model::exchange::catalog::WorkloadDescriptor;
use aiperf_workloads::streaming::{
    failure::{SessionCoordinatorError, SessionFailureCode},
    format::{FormatProjection, FormatStateRetention, StreamingFormatDescriptor},
    identity::ContentDigest,
    session::{StreamingSessionProgramFactory, conversation::StreamingConversationProgramFactory},
    source::PartitionAccessKind,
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
// Tests
// ---------------------------------------------------------------------------

#[test]
fn descriptor_declares_the_canonical_conversation_capability_axis() {
    let descriptor = StreamingConversationProgramFactory.descriptor();
    assert_eq!(descriptor.id, "conversation");
    assert_eq!(
        descriptor.fragment_input_schemas,
        ["aiperf.stream.session-fragment.v1"]
    );
    assert_eq!(
        descriptor.action_schemas,
        [
            "aiperf.action.request.v1",
            "aiperf.action.session_terminal.v1"
        ]
    );
    assert!(descriptor.supports_virtual_clock);
}

#[test]
fn zero_bounds_are_refused_as_unbounded_causality_state() {
    let error = StreamingConversationProgramFactory
        .validate(
            &authored("{\"max_active_sessions\":0}"),
            &CONVERSATION_FORMAT,
            &CONVERSATION_WORKLOAD,
        )
        .expect_err("a zero bound is unbounded causality state with extra steps");
    assert_eq!(
        error,
        SessionCoordinatorError::session(SessionFailureCode::UnboundedCausalityState)
    );
}

static OTHER_FORMAT: StreamingFormatDescriptor = StreamingFormatDescriptor {
    id: "test_other_format",
    description: "test-only alternate fragment format",
    semantic_digest: ContentDigest::from_bytes([0x0d; 32]),
    media_types: &["application/jsonl"],
    input_schemas: &["test.source.v1"],
    required_access: PartitionAccessKind::Sequential,
    projection: FormatProjection::FullRecord,
    output_schema: "other.fragment.v1",
    has_event_time: true,
    has_stable_record_ids: true,
    retention: FormatStateRetention::BoundedMemory,
    supports_virtual_clock: true,
};

#[test]
fn unmatched_fragment_schema_is_refused_at_validation() {
    let error = StreamingConversationProgramFactory
        .validate(&authored("{}"), &OTHER_FORMAT, &CONVERSATION_WORKLOAD)
        .expect_err("an unmatched canonical fragment schema is refused");
    assert_eq!(
        error,
        SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
    );
}
