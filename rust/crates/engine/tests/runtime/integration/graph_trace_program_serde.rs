// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public GraphTraceProgram serialization coverage.

use std::path::Path;

use aiperf_core::model::graph::driver::ReplayTaskIdentity;
use aiperf_core::model::graph::model::{ExecutableGraphNode, GraphTraceProgram, ParsedGraph};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_workloads::graph::recorded_agent::{
    BuiltinReplayRequestProfileResolver, RecordedAgentInputSource, RecordedEnvironmentRequest,
    discover_recorded_agent_input, lower_recorded_agent_corpus, resolve_recorded_environment,
};
use aiperf_workloads::graph::snapshot::chop_trie_at_tstar;
use aiperf_workloads::graph::tools::{
    CommandTimeoutOverride, ContainerLifecycleBounds, EnvironmentRecipe, ResolvedTraceEnvironment,
    ToolExecutionBackend,
};
use serde_json::json;

const RECORDED_SOURCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../workloads/tests/fixtures/recorded_agent_replay/recordings/inspection.json"
);
const RECORDED_PROGRAM_WIRE: &str =
    include_str!("../fixtures/graph_trace_program_recorded_agent_wire.json");

#[test]
fn report_session_ordinal_round_trips_without_changing_source_identity() {
    let mut program: GraphTraceProgram = serde_json::from_str(RECORDED_PROGRAM_WIRE).unwrap();
    let profiling = serde_json::to_value(&program.profiling).unwrap();
    let driver = serde_json::to_value(&program.driver).unwrap();
    for ordinal in [0, u64::MAX] {
        program.report_session_num = Some(ordinal);
        let wire = serde_json::to_value(&program).unwrap();
        assert_eq!(wire["report_session_num"], json!(ordinal));
        let restored: GraphTraceProgram = serde_json::from_value(wire).unwrap();
        assert_eq!(restored.report_session_num, Some(ordinal));
        assert_eq!(
            serde_json::to_value(&restored.profiling).unwrap(),
            profiling
        );
        assert_eq!(serde_json::to_value(&restored.driver).unwrap(), driver);
    }
}

#[test]
fn absent_report_session_ordinal_preserves_wire_and_static_selection() {
    let program: GraphTraceProgram = serde_json::from_str(RECORDED_PROGRAM_WIRE).unwrap();
    assert_eq!(program.report_session_num, None);
    assert_eq!(
        serde_json::to_string(&program).unwrap(),
        RECORDED_PROGRAM_WIRE.trim_end()
    );
    let mut static_program = GraphTraceProgram::static_graph(program.profiling);
    assert!(
        serde_json::to_value(&static_program)
            .unwrap()
            .get("report_session_num")
            .is_none()
    );
    assert!(static_program.is_static_graph_program());
    static_program.report_session_num = Some(0);
    assert!(static_program.is_static_graph_program());
}

#[test]
fn decodes_empty_program_llm_nodes_and_tagged_tool_nodes() {
    let program: GraphTraceProgram = serde_json::from_value(json!({
        "profiling": {
            "graph": {"source_format": "auto", "execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0,
                "nodes": {
                    "request": {"output": "reply"},
                    "observation": {
                        "kind": "tool",
                        "output": "tool_result",
                        "commands": ["pwd"],
                        "timeout_ns": 100
                    }
                }
            },
            "trace": {"id": "trace-1"}
        },
        "driver": {"kind": "static_graph", "data": {}}
    }))
    .unwrap();

    let graph = &program.profiling.graph;
    assert!(matches!(
        graph.nodes["request"],
        ExecutableGraphNode::Llm(_)
    ));
    assert!(matches!(
        graph.nodes["observation"],
        ExecutableGraphNode::Tool(_)
    ));
    assert_eq!(graph.llm_node_count(), 1);
    assert_eq!(graph.total_node_count(), 2);
    assert_eq!(graph.nodes["observation"].static_request_count(), 0);
    assert!(
        graph.nodes["observation"]
            .read_channels(graph)
            .unwrap()
            .is_empty()
    );
    assert_eq!(graph.nodes["observation"].output(), "tool_result");
}

#[test]
fn rejects_unknown_kinds_and_preserves_tools_in_static_transforms() {
    let error = serde_json::from_value::<GraphTraceProgram>(json!({
        "profiling": {
            "graph": {"source_format": "auto", "execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "nodes": {"unknown": {"kind": "barrier"}}},
            "trace": {"id": "unknown-kind"}
        },
        "driver": {"kind": "static_graph", "data": {}}
    }))
    .unwrap_err();
    assert!(error.to_string().contains("unknown graph node kind"));

    let program: GraphTraceProgram = serde_json::from_value(json!({
        "profiling": {
            "graph": {"source_format": "auto", "execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "nodes": {"tool": {
                "kind": "tool", "output": "observation", "commands": []
            }}},
            "trace": {"id": "tool-transform"}
        },
        "driver": {"kind": "static_graph", "data": {}}
    }))
    .unwrap();
    let parsed = ParsedGraph {
        graph: program.profiling.graph,
        ..Default::default()
    };
    let transformed = chop_trie_at_tstar(&parsed, 1.0);
    assert!(matches!(
        transformed.graph.nodes["tool"],
        ExecutableGraphNode::Tool(_)
    ));
}

#[test]
fn recorded_source_compiler_output_crosses_graph_program_wire_boundary() {
    let source = Path::new(RECORDED_SOURCE);
    let source_root = source.parent().expect("recorded source has a parent");
    let source_name = source
        .file_name()
        .expect("recorded source has a file name")
        .into();
    let mut corpus = discover_recorded_agent_input(
        Some(source_root),
        RecordedAgentInputSource::Recording(source_name),
    )
    .expect("committed recorded-agent source is valid");
    let identity = ReplayTaskIdentity {
        adapter: "pinchbench".into(),
        family: "wire-fixture".into(),
        task_id: "graph-inspection".into(),
        primary_role: None,
    };
    corpus.traces[0].identity = Some(identity.clone());

    let environment = resolve_recorded_environment(
        &identity,
        &corpus.traces[0].recording.metadata,
        RecordedEnvironmentRequest {
            pinch_image: "",
            tool_image: None,
            is_scenario: false,
            lifecycle: ContainerLifecycleBounds::default(),
            command_timeout: CommandTimeoutOverride::NONE,
            // The fixture exercises the environment serde round-trip, not the
            // host-tools gate: the opt-in keeps the local-resolution path.
            allow_host_tools: true,
        },
    )
    .expect("fixture environment resolves")
    .to_spec()
    .expect("resolved environment encodes for transport");
    let mut segments = LayeredSegmentBuilder::new();
    let mut bundle = lower_recorded_agent_corpus(
        &corpus,
        &BuiltinReplayRequestProfileResolver::default(),
        &mut segments,
    )
    .expect("recorded source lowers into compiler output");
    let mut produced = bundle.programs.remove(0);
    produced.environment = Some(environment);

    let wire = serde_json::to_string(&produced).expect("compiler output encodes");
    assert_eq!(wire, RECORDED_PROGRAM_WIRE.trim_end());

    let consumed: GraphTraceProgram = serde_json::from_str(RECORDED_PROGRAM_WIRE)
        .expect("runtime consumer decodes the frozen compiler wire");
    consumed
        .profiling
        .graph
        .programs
        .validate(bundle.segments.as_ref())
        .expect("transported program views resolve against the compiler store");
    let node = consumed.profiling.graph.nodes["llm_0"].as_llm().unwrap();
    assert_eq!(
        consumed
            .profiling
            .graph
            .programs
            .node(node.program)
            .unwrap()
            .counts
            .messages,
        1
    );
    assert_eq!(consumed.profiling.trace.id, "graph-inspection");
    assert_eq!(consumed.driver.kind, "recorded_replay");
    assert_eq!(
        consumed
            .replay
            .as_ref()
            .expect("recorded replay metadata crosses the wire")
            .identity,
        identity
    );
    let resolved_environment = ResolvedTraceEnvironment::from_spec(
        consumed
            .environment
            .as_ref()
            .expect("environment recipe crosses the wire"),
    )
    .expect("runtime environment consumer accepts the compiler wire");
    assert_eq!(resolved_environment.kind, EnvironmentRecipe::PinchBench);
    assert_eq!(resolved_environment.backend, ToolExecutionBackend::Local);

    let parsed = ParsedGraph {
        graph: consumed.profiling.graph,
        ..Default::default()
    };
    let transformed = chop_trie_at_tstar(&parsed, 1.0);
    assert_eq!(transformed.graph.llm_node_count(), 0);
}
