// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared authored graph inputs and census observations.

use crate::graph::errors::TraceError;
use crate::graph::events::{GraphExecutionEvent, GraphExecutionEventSink};
use crate::scheduling::memory_inventory::{MemoryInventoryCensus, MemoryInventorySink};
use aiperf_core::model::graph::{
    input::GraphInputBundle,
    model::{ExecutableGraphNode, GraphRecord, GraphTracePlan, GraphTraceProgram, TraceRecord},
};
use aiperf_core::model::metrics::captured::{CapturedModelOutput, CapturedRecord};
use aiperf_core::protocol::{protocol_dto::PhaseSpec, runner_v2::event::MemoryInventoryPointV2};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug, Default)]
pub struct RecordingInventorySink(pub std::cell::RefCell<Vec<MemoryInventoryPointV2>>);

impl MemoryInventorySink for RecordingInventorySink {
    fn publish(&self, point: MemoryInventoryPointV2, census: MemoryInventoryCensus) {
        let _ = census;
        self.0.borrow_mut().push(point);
    }
}

#[expect(
    clippy::expect_used,
    reason = "test-util fixture: an empty segment store always freezes"
)]
pub fn wrap_policy_input(root_count: usize) -> GraphInputBundle {
    let programs = (0..root_count)
        .map(|index| GraphTracePlan {
            graph: GraphRecord::default(),
            trace: TraceRecord {
                id: format!("root-{index}"),
                graph_ref: None,
                initial_state: Default::default(),
            },
            arrival_offset_ns: None,
        })
        .map(GraphTraceProgram::static_graph)
        .collect();
    GraphInputBundle {
        programs,
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("test store freezes"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "weka_trace".into(),
            root_count,
            node_count: 0,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "test-util fixture: the literal concurrency phase document is a valid PhaseSpec"
)]
pub fn concurrency_phase(concurrency: usize, sessions: Option<u64>) -> PhaseSpec {
    let mut value = serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "concurrency": concurrency,
    });
    if let Some(sessions) = sessions {
        value["sessions"] = serde_json::json!(sessions);
    }
    serde_json::from_value(value).unwrap()
}

pub fn pressure_one_node_plan(id: &str) -> GraphTracePlan {
    use aiperf_core::model::graph::model::{GraphRecord, LlmNode, StaticEdge};
    use std::collections::BTreeMap;
    let mut nodes = BTreeMap::new();
    nodes.insert(
        "n_0".to_owned(),
        ExecutableGraphNode::Llm(LlmNode {
            output: "out".to_owned(),
            streaming: true,
            inputs: Vec::new(),
            min_start_delay_us: None,
            max_tokens: Some(1),
            program: Default::default(),
            request: None,
            recorded_assistant_response: None,
            current_turn_messages: None,
            metadata: BTreeMap::new(),
        }),
    );
    GraphTracePlan {
        graph: GraphRecord {
            nodes: nodes.into(),
            edges: vec![StaticEdge {
                source: "START".to_owned(),
                target: "n_0".to_owned(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            }],
            ..Default::default()
        },
        trace: TraceRecord {
            id: id.to_owned(),
            graph_ref: None,
            initial_state: Default::default(),
        },
        arrival_offset_ns: None,
    }
}

pub fn two_turn_chain_plan() -> GraphTracePlan {
    use aiperf_core::model::graph::model::{ChannelRequirement, GraphRecord, LlmNode, StaticEdge};
    use serde_json::json;
    use std::collections::BTreeMap;

    let node = |id: &str, arrival: u64, inputs: &[&str]| {
        let mut metadata = BTreeMap::new();
        metadata.insert("arrival_offset_us".to_owned(), json!(arrival));
        metadata.insert("conversation_id".to_owned(), json!("n"));
        ExecutableGraphNode::Llm(LlmNode {
            output: format!("{id}_out"),
            streaming: true,
            inputs: inputs
                .iter()
                .map(|c| ChannelRequirement {
                    channel: (*c).to_owned(),
                    count: Default::default(),
                })
                .collect(),
            min_start_delay_us: None,
            max_tokens: None,
            program: Default::default(),
            request: None,
            recorded_assistant_response: None,
            current_turn_messages: None,
            metadata,
        })
    };
    let edge = |source: &str, target: &str| StaticEdge {
        source: source.to_owned(),
        target: target.to_owned(),
        delay_after_predecessor_us: None,
        min_start_delay_us: None,
        delay_after_predecessor_start_us: None,
        delay_after_predecessor_first_token_us: None,
    };
    let mut nodes = BTreeMap::new();
    nodes.insert("n_0".to_owned(), node("n_0", 1_000_000, &[]));
    nodes.insert("n_1".to_owned(), node("n_1", 2_000_000, &["n_0_out"]));
    let graph = GraphRecord {
        nodes: nodes.into(),
        edges: vec![edge("START", "n_0"), edge("n_0", "n_1"), edge("n_1", "END")],
        ..Default::default()
    };
    GraphTracePlan {
        graph,
        trace: TraceRecord {
            id: "t".to_owned(),
            graph_ref: None,
            initial_state: Default::default(),
        },
        arrival_offset_ns: None,
    }
}

pub fn emit_fixture_report(
    events: &dyn GraphExecutionEventSink,
    event: GraphExecutionEvent,
) -> Result<(), TraceError> {
    if let GraphExecutionEvent::Record {
        trace_id,
        node_id,
        issue,
        record,
        ..
    } = &event
    {
        // A backend that bypasses the native dispatch policies must announce
        // each node itself: the coordinator counts sends on dispatch, so
        // without this event the trace's expected-node count never leaves zero
        // and the terminal below is rejected as an excess. Order matters —
        // `issued()` grows the expectation the terminal is measured against.
        // A record without a node id has no node to announce; such a fixture
        // keeps the plan-based accounting it had before.
        if let Some(node_id) = node_id.clone() {
            events.emit(GraphExecutionEvent::NodeIssued {
                trace_id: Arc::from(trace_id.as_str()),
                node_id,
                issue: *issue,
            })?;
        }
        events.emit(GraphExecutionEvent::NodeFinished {
            trace_id: trace_id.clone(),
            node_id: node_id.clone(),
            issue: *issue,
            finished: fixture_operation(record),
        })?;
    }
    events.emit(event)
}

pub fn fixture_operation(record: &CapturedRecord) -> crate::graph::events::GraphNodeFinished {
    use aiperf_core::model::exchange::dispatch::ObservedRequestScalars;
    use aiperf_core::model::exchange::dispatch::ObservedUsage;
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
    use aiperf_core::request_execution::dispatch::{OperationControlFacts, OperationSettlement};
    let ingest = &record.ingest;
    crate::graph::events::GraphNodeFinished {
        uuid: record.uuid,
        phase: ingest.phase,
        request_started_ns: ingest.start_ns,
        latency_started_ns: ingest.start_ns,
        run_origin_ns: 0,
        settlement: OperationSettlement {
            terminal: if ingest.canceled {
                ReplayTerminalStatus::Canceled
            } else if ingest.errored {
                ReplayTerminalStatus::Failed
            } else {
                ReplayTerminalStatus::Completed
            },
            at_ns: ingest.end_ns,
        },
        control: OperationControlFacts {
            context_overflow: ingest.context_overflow,
        },
        observations: Some(ObservedRequestScalars {
            credit_issued_ns: ingest.start_ns,
            dispatch_start_ns: None,
            first_token_ns: ingest.first_token_ns,
            last_token_ns: ingest.last_content_ns,
            token_frame_count: usize::from(ingest.first_token_ns.is_some()),
            usage: ObservedUsage::default(),
            first_content_chunk_explicit_empty: false,
        }),
        has_response: true,
    }
}

pub fn graph_phase_record(trace_id: &str, errored: bool, canceled: bool) -> CapturedRecord {
    let mut ingest = aiperf_core::model::metrics::RecordIngest::minimal(
        0,
        1,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    ingest.errored = errored;
    ingest.canceled = canceled;
    CapturedRecord {
        uuid: Uuid::nil(),
        x_correlation_id: trace_id.into(),
        output: CapturedModelOutput::default(),
        raw: None,
        ingest,
    }
}
