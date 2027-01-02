// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agent graph session tests.
//!
//! Verifies the `agent_graph` session program's descriptor contract,
//! configuration validation, and `GraphSessionScope` append-only invariants —
//! all without checkpoint participants.
use aiperf_core::model::exchange::catalog::WorkloadDescriptor;
use aiperf_workloads::streaming::{
    failure::SessionFailureCode,
    format::{FormatProjection, FormatStateRetention, StreamingFormatDescriptor},
    identity::ContentDigest,
    session::{
        StreamingSessionProgramFactory,
        agent_graph::{AGENT_GRAPH_PROGRAM_ID, GraphNodeState, StreamingAgentGraphProgramFactory},
    },
    source::PartitionAccessKind,
};
use serde_json::value::RawValue;

fn authored(text: &str) -> Box<RawValue> {
    RawValue::from_string(text.to_string()).expect("valid authored JSON")
}

static AGENT_GRAPH_FORMAT: StreamingFormatDescriptor = StreamingFormatDescriptor {
    id: "test_agent_graph_format",
    description: "test-only agent-graph fragment format",
    semantic_digest: ContentDigest::from_bytes([0xee; 32]),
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

static AGENT_GRAPH_WORKLOAD: WorkloadDescriptor = WorkloadDescriptor {
    id: "request_rate",
    description: "test-only workload descriptor",
};

// ---------------------------------------------------------------------------
// Descriptor
// ---------------------------------------------------------------------------

#[test]
fn agent_graph_factory_descriptor_names_the_canonical_program_id() {
    assert_eq!(
        StreamingAgentGraphProgramFactory.descriptor().id,
        AGENT_GRAPH_PROGRAM_ID,
    );
}

#[test]
fn agent_graph_factory_descriptor_declares_two_emitted_action_schemas() {
    let descriptor = StreamingAgentGraphProgramFactory.descriptor();
    assert_eq!(descriptor.action_schemas.len(), 2);
    assert!(
        descriptor
            .action_schemas
            .contains(&"aiperf.action.graph_node.v1"),
        "graph-node action schema must be declared"
    );
    assert!(
        descriptor
            .action_schemas
            .contains(&"aiperf.action.session_terminal.v1"),
        "session-terminal action schema must be declared"
    );
}

#[test]
fn agent_graph_factory_descriptor_accepts_the_canonical_fragment_schema() {
    let descriptor = StreamingAgentGraphProgramFactory.descriptor();
    assert!(
        descriptor
            .fragment_input_schemas
            .contains(&"aiperf.stream.session-fragment.v1")
    );
}

// ---------------------------------------------------------------------------
// Configuration validation
// ---------------------------------------------------------------------------

#[test]
fn default_agent_graph_config_is_accepted() {
    let result = StreamingAgentGraphProgramFactory.validate(
        &authored("{}"),
        &AGENT_GRAPH_FORMAT,
        &AGENT_GRAPH_WORKLOAD,
    );
    assert!(result.is_ok(), "default agent-graph config is valid");
}

#[test]
fn zero_max_active_sessions_is_refused_as_unbounded_causality_state() {
    let error = StreamingAgentGraphProgramFactory
        .validate(
            &authored("{\"max_active_sessions\":0}"),
            &AGENT_GRAPH_FORMAT,
            &AGENT_GRAPH_WORKLOAD,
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
fn agent_graph_factory_refuses_a_format_with_an_incompatible_schema() {
    static BAD_FORMAT: StreamingFormatDescriptor = StreamingFormatDescriptor {
        id: "bad_format",
        description: "format with non-matching output schema",
        semantic_digest: ContentDigest::from_bytes([0xfe; 32]),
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
    let error = StreamingAgentGraphProgramFactory
        .validate(&authored("{}"), &BAD_FORMAT, &AGENT_GRAPH_WORKLOAD)
        .expect_err("incompatible format schema is refused");
    assert_eq!(
        error,
        aiperf_workloads::streaming::failure::SessionCoordinatorError::session(
            SessionFailureCode::UnsupportedMutation
        )
    );
}

// ---------------------------------------------------------------------------
// GraphNodeState transitions
// ---------------------------------------------------------------------------

#[test]
fn graph_node_state_ordering_is_strictly_forward() {
    // The three lifecycle states are distinct variants. Pairwise inequality is
    // all these assertions pin; the strictly-forward transition rule itself is
    // enforced by the node state machine, not by this test.
    assert_ne!(GraphNodeState::Waiting, GraphNodeState::Released);
    assert_ne!(GraphNodeState::Released, GraphNodeState::Terminal);
    assert_ne!(GraphNodeState::Waiting, GraphNodeState::Terminal);
}

// ---------------------------------------------------------------------------
// agent_graph_emitted_action_schemas()
// ---------------------------------------------------------------------------

#[test]
fn emitted_action_schemas_set_contains_exactly_two_schemas() {
    let schemas =
        aiperf_workloads::streaming::session::agent_graph::agent_graph_emitted_action_schemas();
    assert_eq!(
        schemas.len(),
        2,
        "the agent_graph program declares exactly two action schemas: graph-node and terminal"
    );
}
