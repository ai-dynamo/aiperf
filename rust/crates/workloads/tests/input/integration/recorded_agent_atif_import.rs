// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ATIF source admission and non-executable lowering, independent of Harbor runtime.

use std::fs;
use std::path::{Path, PathBuf};

use aiperf_core::config::model::dataset::{AtifAggregatedStepPolicy, RecordedAgentSourceFormat};
use aiperf_core::model::graph::model::ExecutableGraphNode;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::segment::ContentMetadata;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::graph::recorded_agent::{
    BuiltinReplayRequestProfileResolver, ImportedAgentSelectionRequest, ImportedAgentSource,
    detect_imported_agent_source, discover_imported_agent_read_set, lower_imported_agent_sessions,
    parse_imported_agent_sessions,
};
use aiperf_workloads::input::graph_input::selected_imported_agent_request;
use serde_json::{Value, json};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/input/fixtures/recorded_agent_session_import/atif")
        .join(name)
}

fn request(path: PathBuf) -> ImportedAgentSelectionRequest {
    ImportedAgentSelectionRequest::new(path, None, RecordedAgentSourceFormat::HarborAtif, None)
        .expect("valid ATIF selection request")
}

fn auto_request(path: PathBuf) -> ImportedAgentSelectionRequest {
    let dataset = json!({
        "type": "file",
        "format": "agent_recording",
        "path": path,
        "sampling": "sequential",
        "graph": {
            "source_format": "auto",
            "execute_tools": false,
            "emit_warmup": false,
            "resume": false,
            "container_stop_timeout_seconds": 5.0,
            "session_close_grace_seconds": 1.0
        }
    });
    selected_imported_agent_request(&dataset)
        .expect("Auto ATIF selection resolves")
        .expect("Auto ATIF enters imported acquisition")
}

#[test]
fn atif_v18_snapshot_preserves_call_boundaries_tool_ids_and_optional_definitions() {
    let selection = request(fixture("v1.8-tools.json"))
        .acquire()
        .expect("snapshot ATIF");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("parse ATIF");
    let session = &sessions[0];
    assert_eq!(session.calls.len(), 2);
    assert_eq!(session.completed_tool_count, 1);
    assert!(
        !session
            .atif
            .as_ref()
            .expect("ATIF fidelity")
            .call_count_inferred
    );
    let first: Vec<Value> = session
        .request_messages(0)
        .expect("first call")
        .iter()
        .map(|message| serde_json::from_slice(&message.wire).expect("JSON"))
        .collect();
    let second: Vec<Value> = session
        .request_messages(1)
        .expect("second call")
        .iter()
        .map(|message| serde_json::from_slice(&message.wire).expect("JSON"))
        .collect();
    assert_eq!(first.len(), 2);
    assert_eq!(second[2]["tool_calls"][0]["id"], "call_lookup_1");
    assert_eq!(second[3]["tool_call_id"], "call_lookup_1");
    assert_eq!(second[4]["content"], "Environment note");
    assert_eq!(second[5]["content"], "Use that value.");

    let bundle = lower_imported_agent_sessions(
        &sessions,
        &BuiltinReplayRequestProfileResolver::default(),
        &TiktokenTokenizer::builtin(),
        &mut LayeredSegmentBuilder::new(),
    )
    .expect("lower ATIF");
    let program = &bundle.programs[0];
    assert_eq!(program.profiling.graph.nodes.len(), 2);
    let replay = program.replay.as_ref().expect("replay metadata");
    assert_eq!(
        replay.comparability_annotations["source_version"],
        "ATIF-v1.8"
    );
    assert_eq!(
        replay.comparability_annotations["request_wire_exact"],
        false
    );
    assert_eq!(replay.source_digest.len(), 64);
    assert!(program.environment.is_none());
    for node in program.profiling.graph.nodes.values() {
        let ExecutableGraphNode::Llm(node) = node else {
            panic!("ATIF must never create tool nodes")
        };
        let handle = node
            .request
            .as_ref()
            .expect("request")
            .tools
            .expect("recorded definitions");
        let node = bundle
            .segments
            .required_node(handle)
            .expect("stored raw node");
        let ContentMetadata::Raw = node.metadata else {
            panic!("tool definitions must be raw JSON")
        };
        let wire_owner = bundle
            .segments
            .shared(bundle.segments.view(handle).expect("raw view"))
            .expect("sealed raw bytes");
        let wire = &wire_owner;
        let tools: Value = serde_json::from_slice(wire).expect("tool definitions JSON");
        assert_eq!(tools[0]["function"]["name"], "lookup");
    }
}

#[test]
fn atif_v17_inferred_and_missing_definitions_are_explicit() {
    let scratch = tempfile::tempdir().expect("scratch");
    let mut value: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    value["schema_version"] = json!("ATIF-v1.7");
    value["agent"]
        .as_object_mut()
        .unwrap()
        .remove("tool_definitions");
    value["steps"][5]
        .as_object_mut()
        .unwrap()
        .remove("llm_call_count");
    value["steps"][2]["model_name"] = json!("step-model");
    value["steps"][5]["reasoning_content"] = json!("private reasoning");
    let path = scratch.path().join("v17.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().expect("snapshot v1.7");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("parse v1.7");
    let fidelity = sessions[0].atif.as_ref().expect("ATIF fidelity");
    assert_eq!(fidelity.source_version, "ATIF-v1.7");
    assert!(fidelity.call_count_inferred);
    assert!(fidelity.tool_definitions.is_none());
    assert_eq!(sessions[0].omitted_reasoning_count, 1);
    let resolver = BuiltinReplayRequestProfileResolver::new(true, 32, false, true, false, false)
        .expect("recorded model profile");
    let bundle = lower_imported_agent_sessions(
        &sessions,
        &resolver,
        &TiktokenTokenizer::builtin(),
        &mut LayeredSegmentBuilder::new(),
    )
    .expect("lower recorded-model ATIF");
    let graph = &bundle.programs[0].profiling.graph;
    for (node_id, model) in [("llm_0", "step-model"), ("llm_1", "fixture-model")] {
        let ExecutableGraphNode::Llm(node) = &graph.nodes[node_id] else {
            panic!("ATIF call must be an LLM")
        };
        assert_eq!(node.request.as_ref().unwrap().model.as_deref(), Some(model));
    }
}

#[test]
fn auto_atif_v17_detects_acquires_and_parses_real_harbor_history() {
    let path = fixture("harbor-golden-terminus2-summarization.trajectory.json");
    assert_eq!(
        detect_imported_agent_source(&path).expect("detect ATIF v1.7"),
        ImportedAgentSource::HarborAtif
    );
    let selection = auto_request(path)
        .acquire()
        .expect("acquire Auto ATIF v1.7 through engine selection");
    assert_eq!(selection.read_set().source, ImportedAgentSource::HarborAtif);
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("parse Auto ATIF v1.7");
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].calls.len(), 3);
    assert_eq!(
        sessions[0]
            .atif
            .as_ref()
            .expect("ATIF fidelity")
            .source_version,
        "ATIF-v1.7"
    );
}

#[test]
fn auto_atif_v16_detection_acquisition_preserves_positional_observation_correlation() {
    let path = fixture("harbor-golden-terminus2-timeout.trajectory.json");
    assert_eq!(
        detect_imported_agent_source(&path).expect("detect ATIF v1.6"),
        ImportedAgentSource::HarborAtif
    );
    let selection = auto_request(path)
        .acquire()
        .expect("acquire Auto ATIF v1.6 through engine selection");
    assert_eq!(selection.read_set().source, ImportedAgentSource::HarborAtif);
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("parse Auto ATIF v1.6");
    let session = &sessions[0];
    assert_eq!(session.calls.len(), 3);
    assert_eq!(session.observed_tool_count, 3);
    assert_eq!(session.completed_tool_count, 3);
    assert_eq!(
        session.atif.as_ref().expect("ATIF fidelity").source_version,
        "ATIF-v1.6"
    );
    let second_request: Vec<Value> = session
        .request_messages(1)
        .expect("second call history")
        .iter()
        .map(|message| serde_json::from_slice(&message.wire).expect("message JSON"))
        .collect();
    let observation = second_request
        .iter()
        .find(|message| message["role"] == "tool")
        .expect("anonymous v1.6 observation correlates to its same-step call");
    assert_eq!(observation["tool_call_id"], "call_0_1");
    assert!(
        observation["content"]
            .as_str()
            .expect("tool observation text")
            .contains("Hello, world!")
    );
}

#[test]
fn atif_refuses_aggregated_steps_and_versions_before_lowering() {
    let scratch = tempfile::tempdir().expect("scratch");
    let mut value: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    value["steps"][5]["llm_call_count"] = json!(3);
    let path = scratch.path().join("aggregated.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().expect("snapshot aggregated");
    let error =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err();
    assert_eq!(error.aggregated_step(), Some((5, 3)));
    assert!(error.to_string().contains("llm_call_count=3"));
    value["schema_version"] = json!("ATIF-v1.9");
    let path = scratch.path().join("future.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().expect("snapshot future version");
    assert!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("unsupported ATIF schema_version")
    );
}

#[test]
fn atif_rejects_depth_and_step_budgets_without_inference() {
    let scratch = tempfile::tempdir().expect("scratch");
    let mut value: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    value["steps"] = Value::Array(vec![value["steps"][0].clone(); 4_097]);
    let path = scratch.path().join("too-many-steps.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().expect("bounded snapshot");
    assert!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("step budget")
    );

    let mut value: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    let mut nested = json!("leaf");
    for _ in 0..65 {
        nested = json!([nested]);
    }
    value["extra"] = nested;
    let path = scratch.path().join("too-deep.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().expect("bounded snapshot");
    assert!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("depth budget")
    );

    // Past serde's own 128-level recursion limit the parser never produces a
    // Value tree; the refusal still names the 64-level budget the document
    // certainly exceeds. This also pins the pinned serde_json's "recursion
    // limit exceeded" wording the classifier matches on. serde_json cannot
    // serialize a >128-deep Value either, so the document is built as text.
    let mut encoded = Vec::new();
    encoded.extend_from_slice(b"{\"schema_version\":\"ATIF-v1.8\",\"agent\":{\"name\":\"f\",\"version\":\"1\"},\"steps\":[{\"step_id\":1,\"source\":\"user\",\"message\":\"x\"}],\"extra\":");
    encoded.extend(std::iter::repeat_n(b'[', 200));
    encoded.extend_from_slice(b"\"leaf\"");
    encoded.extend(std::iter::repeat_n(b']', 200));
    encoded.push(b'}');
    let path = scratch.path().join("serde-deep.json");
    fs::write(&path, &encoded).unwrap();
    let selection = request(path).acquire().expect("bounded snapshot");
    assert!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("depth budget")
    );
}

#[test]
fn atif_bounds_cumulative_replay_work_before_lowering() {
    let scratch = tempfile::tempdir().expect("scratch");
    let mut steps = Vec::new();
    for index in 0..512 {
        steps.push(json!({
            "step_id": 2 * index + 1, "source": "user", "message": "x".repeat(1_024)
        }));
        steps.push(json!({
            "step_id": 2 * index + 2, "source": "agent", "message": "ok", "llm_call_count": 1
        }));
    }
    let path = scratch.path().join("large-replay.json");
    let value = json!({
        "schema_version": "ATIF-v1.8",
        "agent": {"name": "fixture", "version": "1"},
        "steps": steps,
    });
    let encoded = serde_json::to_vec(&value).unwrap();
    assert!(encoded.len() < 8 * 1024 * 1024);
    fs::write(&path, encoded).unwrap();
    let selection = request(path).acquire().expect("within source budget");
    assert!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("cumulative replay budget exceeded")
    );

    let mut steps = vec![json!({"step_id": 1, "source": "user", "message": "start"})];
    for index in 0..40 {
        steps.push(json!({
            "step_id": index + 2, "source": "agent", "message": "ok", "llm_call_count": 1
        }));
    }
    let value = json!({
        "schema_version": "ATIF-v1.8",
        "agent": {"name": "fixture", "version": "1", "tool_definitions": [{
            "type": "function", "function": {
                "name": "lookup", "description": "d".repeat(2 * 1024 * 1024),
                "parameters": {"type": "object", "properties": {}}
            }
        }]},
        "steps": steps,
    });
    let path = scratch.path().join("repeated-tool-schema.json");
    let encoded = serde_json::to_vec(&value).unwrap();
    assert!(encoded.len() < 8 * 1024 * 1024);
    fs::write(&path, encoded).unwrap();
    let selection = request(path).acquire().expect("within source byte budget");
    assert!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("cumulative replay budget exceeded")
    );
}

#[test]
fn atif_bounds_repeated_model_name_without_per_call_clones() {
    let scratch = tempfile::tempdir().expect("scratch");
    let mut value: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    value["agent"]["model_name"] = json!("m".repeat(4 * 1024 * 1024));
    let path = scratch.path().join("long-model.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().expect("within source byte budget");
    assert!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("model name exceeds 256 bytes")
    );
    value["agent"]["model_name"] = json!("fixture-model");
    value["steps"][5]["model_name"] = json!("s".repeat(257));
    let path = scratch.path().join("long-step-model.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path)
        .acquire()
        .expect("bounded step model snapshot");
    assert!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("model name exceeds 256 bytes")
    );
}

#[test]
fn atif_projects_uncorrelated_observations_and_zero_call_dispatch_as_context() {
    // Real pinned producers (Terminus2) emit environment observations without
    // a source_call_id and deterministic zero-call dispatches with tool_calls;
    // both project as context rather than refusing the trajectory.
    let scratch = tempfile::tempdir().expect("scratch");
    let mut value: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    value["steps"][2]["observation"]["results"][0]
        .as_object_mut()
        .unwrap()
        .remove("source_call_id");
    let path = scratch.path().join("uncorrelated.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().unwrap();
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("uncorrelated environment observation projects as a user message");
    let session = &sessions[0];
    assert_eq!(
        session
            .atif
            .as_ref()
            .expect("ATIF fidelity")
            .non_tool_observations,
        1
    );
    assert!(!session.tool_results_complete);
    let second: Vec<Value> = session
        .request_messages(1)
        .expect("second call")
        .iter()
        .map(|message| serde_json::from_slice(&message.wire).expect("JSON"))
        .collect();
    assert_eq!(second[3]["role"], "user");
    assert_eq!(second[3]["content"], "42");

    value["steps"][2]["observation"]["results"][0]["source_call_id"] = json!("call_lookup_1");
    value["steps"][2]["llm_call_count"] = json!(0);
    let path = scratch.path().join("zero-call-tool.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().unwrap();
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("zero-call tool dispatch is context only");
    let session = &sessions[0];
    assert_eq!(session.calls.len(), 1);
    let only: Vec<Value> = session
        .request_messages(0)
        .expect("one call")
        .iter()
        .map(|message| serde_json::from_slice(&message.wire).expect("JSON"))
        .collect();
    assert_eq!(only[2]["role"], "assistant");
    assert_eq!(only[2]["tool_calls"][0]["id"], "call_lookup_1");
    assert_eq!(only[3]["role"], "tool");
    assert_eq!(only[3]["tool_call_id"], "call_lookup_1");
}

#[test]
fn atif_refuses_invalid_timestamp_and_non_agent_reasoning() {
    let scratch = tempfile::tempdir().expect("scratch");
    let mut value: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    value["steps"][0]["reasoning_effort"] = json!("high");
    let path = scratch.path().join("non-agent-reasoning.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().unwrap();
    assert!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("non-agent ATIF step")
    );

    value["steps"][0]
        .as_object_mut()
        .unwrap()
        .remove("reasoning_effort");
    value["steps"][0]["timestamp"] = json!("not-ISO");
    let path = scratch.path().join("bad-timestamp.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().unwrap();
    assert!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("invalid ATIF ISO timestamp")
    );
    value["steps"][0]["timestamp"] = json!("2026-09-29");
    let path = scratch.path().join("date-only.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().unwrap();
    assert_eq!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap()[0]
            .calls
            .len(),
        2
    );
}

#[test]
fn atif_direct_read_set_is_bounded_before_allocation() {
    let scratch = tempfile::tempdir().expect("scratch");
    let path = scratch.path().join("oversized.json");
    fs::write(&path, vec![b' '; 8 * 1024 * 1024 + 1]).unwrap();
    let read_set =
        discover_imported_agent_read_set(&path, None, RecordedAgentSourceFormat::HarborAtif, None)
            .expect("direct read-set discovery");
    assert!(
        parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("byte budget")
    );
}

#[cfg(unix)]
#[test]
fn atif_direct_read_set_refuses_intermediate_symlink_swap() {
    use std::os::unix::fs::symlink;

    let trial = tempfile::tempdir().expect("trial");
    let agent = trial.path().join("agent");
    fs::create_dir(&agent).unwrap();
    fs::copy(fixture("v1.8-tools.json"), agent.join("trajectory.json")).unwrap();
    let read_set = discover_imported_agent_read_set(
        trial.path(),
        None,
        RecordedAgentSourceFormat::HarborAtif,
        None,
    )
    .expect("discover trial before swap");
    let outside = tempfile::tempdir().expect("outside");
    fs::copy(
        fixture("v1.8-tools.json"),
        outside.path().join("trajectory.json"),
    )
    .unwrap();
    fs::rename(&agent, trial.path().join("original-agent")).unwrap();
    symlink(outside.path(), &agent).unwrap();
    assert!(parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse).is_err());
}

#[test]
fn atif_directory_snapshot_refuses_symlinks_and_byte_budget() {
    let scratch = tempfile::tempdir().expect("scratch");
    let agent = scratch.path().join("agent");
    fs::create_dir(&agent).unwrap();
    let trajectory = agent.join("trajectory.json");
    fs::copy(fixture("v1.8-tools.json"), &trajectory).unwrap();
    let selection = request(scratch.path().to_path_buf())
        .acquire()
        .expect("trial directory");
    fs::write(&trajectory, b"replaced after acquisition").unwrap();
    assert_eq!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap()[0]
            .calls
            .len(),
        2
    );
    fs::write(&trajectory, vec![b' '; 8 * 1024 * 1024 + 1]).unwrap();
    assert!(
        request(scratch.path().to_path_buf())
            .acquire()
            .err()
            .unwrap()
            .to_string()
            .contains("byte budget")
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        fs::remove_file(&trajectory).unwrap();
        symlink(fixture("v1.8-tools.json"), &trajectory).unwrap();
        assert!(request(scratch.path().to_path_buf()).acquire().is_err());
    }
}

#[test]
fn atif_real_shapes_project_with_fidelity_annotations() {
    let selection = request(fixture("v1.8-real-shapes.json"))
        .acquire()
        .expect("snapshot real-shape ATIF");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("real Terminus2 shapes import exactly");
    assert_eq!(sessions.len(), 1);
    let session = &sessions[0];
    assert_eq!(session.calls.len(), 2);
    assert_eq!(session.completed_tool_count, 2);
    assert!(session.tool_results_complete);
    let fidelity = session.atif.as_ref().expect("ATIF fidelity");
    assert!(fidelity.call_count_inferred);
    assert_eq!(fidelity.copied_context_steps, 2);
    assert_eq!(fidelity.non_tool_observations, 1);
    assert_eq!(fidelity.subagent_trajectory_refs, 2);
    assert!(fidelity.continued_trajectory_ref_present);
    assert_eq!(fidelity.aggregated_steps, 0);
    assert_eq!(fidelity.context_boundaries_honored, 1);

    let first: Vec<Value> = session
        .request_messages(0)
        .expect("first call")
        .iter()
        .map(|message| serde_json::from_slice(&message.wire).expect("JSON"))
        .collect();
    assert_eq!(
        first,
        vec![
            json!({"role": "user", "content": "Solve the task."}),
            json!({"role": "assistant", "content": "I will inspect first.", "tool_calls": [{
                "id": "call_inspect_1", "type": "function",
                "function": {"name": "inspect", "arguments": "{\"path\":\"/app\"}"}
            }]}),
            json!({"role": "tool", "tool_call_id": "call_inspect_1", "content": "listed"}),
        ]
    );
    // The replace boundary (step 4) resets the context: the post-boundary call
    // replays only the later turns, never the pre-boundary steps.
    let second: Vec<Value> = session
        .request_messages(1)
        .expect("second call")
        .iter()
        .map(|message| serde_json::from_slice(&message.wire).expect("JSON"))
        .collect();
    assert_eq!(
        second,
        vec![json!({
            "role": "user",
            "content": "Here are the answers the other agent provided.\n\nAnswer summary.\n\nContinue working on this task from where the previous agent left off."
        })]
    );

    let bundle = lower_imported_agent_sessions(
        &sessions,
        &BuiltinReplayRequestProfileResolver::default(),
        &TiktokenTokenizer::builtin(),
        &mut LayeredSegmentBuilder::new(),
    )
    .expect("lower real-shape ATIF");
    let replay = bundle.programs[0].replay.as_ref().expect("replay metadata");
    assert_eq!(
        replay.comparability_annotations["aggregated_step_share"],
        json!(0.0)
    );
    assert_eq!(
        replay.comparability_annotations["copied_context_steps"],
        json!(2)
    );
    assert_eq!(
        replay.comparability_annotations["non_tool_observations"],
        json!(1)
    );
    assert_eq!(
        replay.comparability_annotations["subagent_trajectory_refs"],
        json!(2)
    );
    assert_eq!(
        replay.comparability_annotations["continued_trajectory_ref_present"],
        json!(true)
    );
    assert_eq!(
        replay.comparability_annotations["context_boundaries_honored"],
        json!(1)
    );
    // Only the final call recorded completion usage, so the per-call
    // availability annotation stays honest.
    assert_eq!(
        replay.comparability_annotations["output_tokens_available"],
        json!(false)
    );
    assert_eq!(session.calls[1].output_tokens, Some(12));
    // The run-level share is stated even for an exact import.
    let fact = bundle
        .metadata
        .warning_facts
        .iter()
        .find(|warning| warning.code == "agent_recording_atif_aggregated_step_share")
        .expect("run-level aggregated step share fact");
    assert_eq!(fact.context["aggregated_step_share"], "0.000000");
    assert_eq!(fact.context["model_calls"], "2");
    // The run-level honored-boundary count is stated alongside it.
    let fact = bundle
        .metadata
        .warning_facts
        .iter()
        .find(|warning| warning.code == "agent_recording_atif_context_boundaries_honored")
        .expect("run-level context boundary fact");
    assert_eq!(fact.context["context_boundaries_honored"], "1");
}

#[test]
fn atif_honors_replace_context_boundaries_per_the_rfc() {
    // Shaped on the pinned RFC's compaction example: the boundary step's
    // observation content replaces all prior context, and post-boundary calls
    // see only that content plus the later turns.
    let selection = request(fixture("v1.8-context-boundary.json"))
        .acquire()
        .expect("snapshot boundary ATIF");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("boundary trajectory imports");
    let session = &sessions[0];
    assert_eq!(session.calls.len(), 2);
    let fidelity = session.atif.as_ref().expect("ATIF fidelity");
    assert_eq!(fidelity.context_boundaries_honored, 1);
    assert_eq!(fidelity.non_tool_observations, 1);
    assert_eq!(fidelity.subagent_trajectory_refs, 1);
    // The boundary step's descriptive message is transformation metadata, not
    // model input; it is counted as ignored, never projected.
    assert_eq!(session.ignored_record_count, 1);

    let window = |call: usize| -> Vec<Value> {
        session
            .request_messages(call)
            .expect("call window")
            .iter()
            .map(|message| serde_json::from_slice(&message.wire).expect("JSON"))
            .collect()
    };
    assert_eq!(
        window(0),
        vec![
            json!({"role": "system", "content": "You are a helpful agent."}),
            json!({"role": "user", "content": "Work through the task."}),
        ]
    );
    assert_eq!(
        window(1),
        vec![
            json!({"role": "user", "content": "Summary: prior conversation covered topic X."}),
            json!({"role": "user", "content": "Continue from the summary."}),
        ]
    );

    let bundle = lower_imported_agent_sessions(
        &sessions,
        &BuiltinReplayRequestProfileResolver::default(),
        &TiktokenTokenizer::builtin(),
        &mut LayeredSegmentBuilder::new(),
    )
    .expect("lower boundary ATIF");
    let replay = bundle.programs[0].replay.as_ref().expect("replay metadata");
    assert_eq!(
        replay.comparability_annotations["context_boundaries_honored"],
        json!(1)
    );
}

#[test]
fn atif_context_boundary_refusals_are_typed_and_step_indexed() {
    let scratch = tempfile::tempdir().expect("scratch");
    let base: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-context-boundary.json")).unwrap()).unwrap();
    let refuse = |mutate: &dyn Fn(&mut Value), expected: &[&str]| {
        let mut value = base.clone();
        mutate(&mut value);
        let path = scratch.path().join("refused.json");
        fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let selection = request(path).acquire().expect("snapshot refused ATIF");
        let error =
            parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
                .unwrap_err()
                .to_string();
        for expected in expected {
            assert!(
                error.contains(expected),
                "expected {expected:?} in refusal: {error}"
            );
        }
    };
    // `truncate` is not recoverable from the trajectory: refuse, never guess.
    refuse(
        &|value| value["steps"][4]["extra"]["context_management"]["boundary"] = json!("truncate"),
        &[
            "ATIF truncate context boundaries are unsupported",
            "(step index 4)",
        ],
    );
    // Unknown boundary and type values fail closed.
    refuse(
        &|value| value["steps"][4]["extra"]["context_management"]["boundary"] = json!("rewind"),
        &["unsupported ATIF context_management boundary"],
    );
    refuse(
        &|value| value["steps"][4]["extra"]["context_management"]["type"] = json!("rewrite"),
        &["unsupported ATIF context_management type"],
    );
    // The convention is defined for system steps only.
    refuse(
        &|value| {
            value["steps"][1]["extra"] =
                json!({"context_management": {"type": "compaction", "boundary": "replace"}})
        },
        &[
            "ATIF context_management marker on a non-system step",
            "(step index 1)",
        ],
    );
    // A malformed marker is invalid, not ignored.
    refuse(
        &|value| value["steps"][4]["extra"]["context_management"] = json!("replace"),
        &["invalid ATIF context_management marker"],
    );
    refuse(
        &|value| value["steps"][4]["extra"]["context_management"] = json!({"type": "compaction"}),
        &["unsupported ATIF context_management boundary"],
    );
    // A call whose post-boundary window is empty refuses at parse time.
    refuse(
        &|value| {
            value["steps"][4]["observation"]["results"][0]
                .as_object_mut()
                .unwrap()
                .remove("content");
            value["steps"].as_array_mut().unwrap().remove(5);
            value["steps"][5]["step_id"] = json!(6);
        },
        &[
            "ATIF model call has an empty request history",
            "(step index 5)",
        ],
    );
    // A non-agent step with a multi-call count names the count and is refused
    // even under the lossy opt-in.
    let mut value = base.clone();
    value["steps"][1]["llm_call_count"] = json!(3);
    let path = scratch.path().join("non-agent-aggregated.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().expect("snapshot non-agent count");
    let error =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Reconstruct)
            .unwrap_err();
    assert_eq!(error.aggregated_step(), Some((1, 3)));
    let rendered = error.to_string();
    assert!(
        rendered.contains("non-agent ATIF step has llm_call_count > 1"),
        "{rendered}"
    );
    assert!(rendered.contains("llm_call_count=3"), "{rendered}");

    // `append` stays additive: the step joins the context and nothing resets.
    let mut value = base.clone();
    value["steps"][4]["extra"]["context_management"]["boundary"] = json!("append");
    let path = scratch.path().join("append.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().expect("snapshot append ATIF");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("append boundary is additive");
    let session = &sessions[0];
    assert_eq!(
        session
            .atif
            .as_ref()
            .expect("ATIF fidelity")
            .context_boundaries_honored,
        0
    );
    let second: Vec<Value> = session
        .request_messages(1)
        .expect("second call")
        .iter()
        .map(|message| serde_json::from_slice(&message.wire).expect("JSON"))
        .collect();
    assert_eq!(
        second.len(),
        7,
        "append keeps the pre-marker context: {second:?}"
    );
    assert_eq!(second[4]["role"], "system");
    assert_eq!(second[4]["content"], "Context compaction performed.");
    assert_eq!(
        second[5]["content"],
        "Summary: prior conversation covered topic X."
    );
}

#[test]
fn atif_aggregated_step_refuses_by_default_and_reconstructs_under_opt_in() {
    let selection = request(fixture("v1.8-aggregated.json"))
        .acquire()
        .expect("snapshot aggregated ATIF");
    let error =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err();
    assert_eq!(error.aggregated_step(), Some((1, 3)));
    assert!(error.to_string().contains("step index 1, llm_call_count=3"));
    assert!(
        error
            .to_string()
            .contains("--graph-atif-aggregated-steps reconstruct"),
        "the refusal names the lossy opt-in remedy: {error}"
    );

    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Reconstruct)
            .expect("lossy opt-in reconstructs the aggregated step");
    let session = &sessions[0];
    assert_eq!(session.calls.len(), 2);
    assert!(session.calls[0].aggregated_step);
    assert!(!session.calls[1].aggregated_step);
    assert_eq!(session.calls[0].source_id, "step_2");
    let fidelity = session.atif.as_ref().expect("ATIF fidelity");
    assert_eq!(fidelity.aggregated_steps, 1);
    let first: Vec<Value> = session
        .request_messages(0)
        .expect("aggregated call")
        .iter()
        .map(|message| serde_json::from_slice(&message.wire).expect("JSON"))
        .collect();
    assert_eq!(
        first,
        vec![json!({"role": "user", "content": "Summarize then write."})]
    );

    let bundle = lower_imported_agent_sessions(
        &sessions,
        &BuiltinReplayRequestProfileResolver::default(),
        &TiktokenTokenizer::builtin(),
        &mut LayeredSegmentBuilder::new(),
    )
    .expect("lower lossy ATIF");
    let program = &bundle.programs[0];
    let replay = program.replay.as_ref().expect("replay metadata");
    assert_eq!(
        replay.comparability_annotations["aggregated_step_share"],
        json!(0.5)
    );
    assert_eq!(
        replay.comparability_annotations["aggregated_steps"],
        json!(1)
    );
    let aggregated_node = &program.profiling.graph.nodes["llm_0"];
    let ExecutableGraphNode::Llm(aggregated_node) = aggregated_node else {
        panic!("aggregated step must lower to an LLM node");
    };
    assert_eq!(
        aggregated_node.metadata.get("aggregated_step"),
        Some(&json!(true)),
        "the reconstructed call is labeled aggregated_step"
    );
    let fact = bundle
        .metadata
        .warning_facts
        .iter()
        .find(|warning| warning.code == "agent_recording_atif_aggregated_step_share")
        .expect("run-level aggregated step share fact");
    assert_eq!(fact.context["aggregated_steps"], "1");
    assert_eq!(fact.context["model_calls"], "2");
    assert_eq!(fact.context["aggregated_step_share"], "0.500000");
}

#[test]
fn atif_refuses_unsupported_shapes_with_typed_diagnostics() {
    let scratch = tempfile::tempdir().expect("scratch");
    let base: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    let refuse = |mutate: &dyn Fn(&mut Value), expected: &str| {
        let mut value = base.clone();
        mutate(&mut value);
        let path = scratch.path().join("refused.json");
        fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let selection = request(path).acquire().expect("snapshot refused ATIF");
        let error =
            parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
                .unwrap_err()
                .to_string();
        assert!(
            error.contains(expected),
            "expected {expected:?} in refusal: {error}"
        );
    };
    refuse(
        &|value| value["steps"][0]["message"] = json!([{"type": "text", "text": "parts"}]),
        "ATIF multimodal message content is unsupported",
    );
    refuse(
        &|value| {
            value["steps"][2]["observation"]["results"][0]["content"] =
                json!([{"type": "image", "source": {"media_type": "image/png", "path": "x.png"}}])
        },
        "ATIF multimodal observation content is unsupported",
    );
    refuse(
        &|value| {
            value["subagent_trajectories"] = json!([{
                "schema_version": "ATIF-v1.8",
                "trajectory_id": "sub",
                "agent": {"name": "a", "version": "1"},
                "steps": [{"step_id": 1, "source": "user", "message": "x"}]
            }])
        },
        "ATIF embedded subagent trajectories are not imported",
    );
    refuse(
        &|value| {
            value.as_object_mut().unwrap().remove("schema_version");
        },
        "missing ATIF schema_version",
    );
    refuse(
        &|value| value["steps"][2]["step_id"] = json!(7),
        "ATIF step_id must be sequential from 1",
    );
    refuse(
        &|value| value["steps"][2]["llm_call_count"] = json!(1.5),
        "invalid ATIF llm_call_count",
    );
    refuse(
        &|value| {
            value["steps"][2]["observation"]["results"][0]["source_call_id"] = json!("call_unknown")
        },
        "ATIF observation references an unknown tool call",
    );
}

#[test]
fn atif_projects_recorded_tool_definitions_verbatim() {
    let scratch = tempfile::tempdir().expect("scratch");
    let mut value: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    // Real producers (OpenHands) forward their framework's tool array; the
    // importer projects the recorded array rather than reinterpreting it.
    value["agent"]["tool_definitions"] = json!([
        {"type": "function", "function": {"name": "lookup", "strict": true,
            "parameters": {"type": "object", "properties": {"key": {"type": "string"}}}}},
        {"custom_dialect": {"name": "opaque-tool"}}
    ]);
    let path = scratch.path().join("verbatim-tools.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().unwrap();
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("recorded definitions project verbatim");
    let wire = sessions[0]
        .atif
        .as_ref()
        .and_then(|fidelity| fidelity.tool_definitions.clone())
        .expect("recorded definitions");
    let projected: Value = serde_json::from_slice(&wire).expect("projected definitions");
    assert_eq!(projected, value["agent"]["tool_definitions"]);

    value["agent"]["tool_definitions"] = json!(["not-an-object"]);
    let path = scratch.path().join("non-object-tools.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().unwrap();
    assert!(
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .unwrap_err()
            .to_string()
            .contains("ATIF tool definition is not an object")
    );
}

#[test]
fn atif_directory_discovery_enumerates_trial_trajectory_members() {
    let scratch = tempfile::tempdir().expect("scratch");
    let job = scratch.path().join("job");
    for (trial, fixture_name) in [
        ("trial-a", "v1.8-tools.json"),
        ("trial-b", "v1.8-real-shapes.json"),
    ] {
        let agent = job.join(trial).join("agent");
        fs::create_dir_all(&agent).unwrap();
        fs::copy(fixture(fixture_name), agent.join("trajectory.json")).unwrap();
    }
    // Producers record sibling ATIF documents next to the main trajectory:
    // Terminus2 writes trajectory.summarization-N-*.json and trajectory.cont-N.json
    // into the same agent directory, and directory selection co-selects them.
    fs::copy(
        fixture("v1.8-context-boundary.json"),
        job.join("trial-a")
            .join("agent")
            .join("trajectory.summarization-1-summary.json"),
    )
    .unwrap();
    // Multi-step trials relocate agent logs under steps/<name>/agent/.
    let step_agent = job.join("trial-c").join("steps").join("fix").join("agent");
    fs::create_dir_all(&step_agent).unwrap();
    fs::copy(
        fixture("v1.8-aggregated.json"),
        step_agent.join("trajectory.json"),
    )
    .unwrap();
    // Decoys: a stray .json, an agent dir without a main trajectory (its
    // sibling-shaped file is never selected on its own), and non-matching
    // names beside a real trajectory are all ignored.
    fs::write(job.join("notes.json"), b"{}").unwrap();
    let orphan = job.join("trial-d").join("agent");
    fs::create_dir_all(&orphan).unwrap();
    fs::write(orphan.join("trajectory.cont-1.json"), b"{}").unwrap();
    fs::write(job.join("trial-a").join("agent").join("other.json"), b"{}").unwrap();
    fs::write(
        job.join("trial-a")
            .join("agent")
            .join("trajectory.json.bak"),
        b"{}",
    )
    .unwrap();

    let selection = request(job).acquire().expect("acquire job root");
    let read_set = selection.read_set();
    assert_eq!(read_set.files.len(), 4);
    let sessions =
        parse_imported_agent_sessions(read_set, AtifAggregatedStepPolicy::Refuse).unwrap_err();
    assert_eq!(
        sessions.aggregated_step(),
        Some((1, 3)),
        "the aggregated trial refuses whole while the other three parse"
    );
    let sessions = parse_imported_agent_sessions(read_set, AtifAggregatedStepPolicy::Reconstruct)
        .expect("all four documents import under the lossy opt-in");
    assert_eq!(sessions.len(), 4);
    let mut ids = sessions
        .iter()
        .map(|session| session.session_id.as_str())
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert_eq!(
        ids,
        [
            "atif-aggregated",
            "atif-context-boundary",
            "atif-real-shapes",
            "atif-tools-session"
        ]
    );

    let empty = scratch.path().join("empty-job");
    fs::create_dir_all(&empty).unwrap();
    let error = request(empty)
        .acquire()
        .err()
        .expect("empty job root refuses")
        .to_string();
    assert!(
        error.contains("no <trial>/agent/trajectory.json"),
        "{error}"
    );
}

#[cfg(unix)]
#[test]
fn atif_agent_dir_selection_co_selects_siblings_and_refuses_symlinked_documents() {
    use std::os::unix::fs::symlink;

    let scratch = tempfile::tempdir().expect("scratch");
    let agent = scratch.path().join("agent");
    fs::create_dir(&agent).unwrap();
    fs::copy(fixture("v1.8-tools.json"), agent.join("trajectory.json")).unwrap();
    // Selecting the agent directory directly co-selects sibling documents.
    fs::copy(
        fixture("v1.8-context-boundary.json"),
        agent.join("trajectory.cont-1.json"),
    )
    .unwrap();
    let selection = request(agent.clone()).acquire().expect("agent dir");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("main plus sibling import");
    assert_eq!(sessions.len(), 2);
    // A symlinked sibling refuses the whole selection.
    fs::remove_file(agent.join("trajectory.cont-1.json")).unwrap();
    symlink(
        fixture("v1.8-context-boundary.json"),
        agent.join("trajectory.cont-1.json"),
    )
    .unwrap();
    let error = request(agent.clone())
        .acquire()
        .err()
        .expect("symlinked sibling refuses")
        .to_string();
    assert!(error.contains("symlink"), "{error}");
    // A symlinked main document refuses too.
    fs::remove_file(agent.join("trajectory.cont-1.json")).unwrap();
    fs::remove_file(agent.join("trajectory.json")).unwrap();
    symlink(fixture("v1.8-tools.json"), agent.join("trajectory.json")).unwrap();
    let error = request(agent)
        .acquire()
        .err()
        .expect("symlinked main document refuses")
        .to_string();
    assert!(error.contains("symlink"), "{error}");
}

#[test]
fn atif_explicit_jsonl_and_auto_directory_are_not_atif() {
    let scratch = tempfile::tempdir().expect("scratch");
    let jsonl = scratch.path().join("session.jsonl");
    fs::write(
        &jsonl,
        b"{\"type\":\"session_meta\",\"payload\":{\"id\":\"s\"}}\n",
    )
    .unwrap();
    let error = request(jsonl)
        .acquire()
        .err()
        .expect("jsonl is not an ATIF source")
        .to_string();
    assert!(
        error.contains("selected ATIF source must be a .json file"),
        "{error}"
    );
}

#[test]
fn atif_continuation_segments_share_session_id_without_colliding() {
    // ATIF scopes session_id to the logical run; continuation segments of one
    // run share it. Terminus2 writes the segments as sibling documents in the
    // same agent directory (trajectory.json, trajectory.cont-1.json, ...), and
    // a directory selection holding both must still import.
    let scratch = tempfile::tempdir().expect("scratch");
    let job = scratch.path().join("job");
    let agent = job.join("run").join("agent");
    fs::create_dir_all(&agent).unwrap();
    let mut main: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    main["continued_trajectory_ref"] = json!("trajectory.cont-1.json");
    fs::write(
        agent.join("trajectory.json"),
        serde_json::to_vec(&main).unwrap(),
    )
    .unwrap();
    let mut cont = main.clone();
    cont["steps"] = json!([
        {"step_id": 1, "source": "user", "message": "Continue."},
        {"step_id": 2, "source": "agent", "message": "Continued.", "llm_call_count": 1}
    ]);
    cont.as_object_mut()
        .unwrap()
        .remove("continued_trajectory_ref");
    fs::write(
        agent.join("trajectory.cont-1.json"),
        serde_json::to_vec(&cont).unwrap(),
    )
    .unwrap();

    let selection = request(job).acquire().expect("acquire continuation job");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("shared session_id continuation segments import");
    assert_eq!(sessions.len(), 2);
    let mut ids = sessions
        .iter()
        .map(|session| session.session_id.clone())
        .collect::<Vec<_>>();
    ids.sort();
    assert!(ids[0].starts_with("atif-tools-session#"), "{ids:?}");
    assert!(ids[1].starts_with("atif-tools-session#"), "{ids:?}");
    assert_ne!(ids[0], ids[1], "suffixes disambiguate by content digest");
    let continued = sessions
        .iter()
        .filter(|session| {
            session
                .atif
                .as_ref()
                .is_some_and(|fidelity| fidelity.continued_trajectory_ref_present)
        })
        .count();
    assert_eq!(continued, 1, "exactly the main segment carries the ref");
}

#[test]
fn atif_step_refusals_name_the_step_index() {
    let scratch = tempfile::tempdir().expect("scratch");
    let base: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    let refuse = |mutate: &dyn Fn(&mut Value), expected: &str| {
        let mut value = base.clone();
        mutate(&mut value);
        let path = scratch.path().join("refused.json");
        fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let selection = request(path).acquire().expect("snapshot refused ATIF");
        let error =
            parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
                .unwrap_err()
                .to_string();
        assert!(
            error.contains(expected),
            "expected {expected:?} in refusal: {error}"
        );
    };
    // Duplicate tool-call identifiers across steps.
    refuse(
        &|value| {
            value["steps"][5]["tool_calls"] = json!([{
                "tool_call_id": "call_lookup_1", "function_name": "lookup",
                "arguments": {"key": "again"}
            }])
        },
        "duplicate ATIF tool call identifier",
    );
    // A correlated result that recorded no content refuses rather than
    // inventing a body.
    refuse(
        &|value| {
            value["steps"][2]["observation"]["results"][0]
                .as_object_mut()
                .unwrap()
                .remove("content");
        },
        "ATIF tool observation has no recorded content",
    );
    // An unsupported step source names its step index.
    refuse(
        &|value| value["steps"][4]["source"] = json!("environment"),
        "unsupported ATIF step source",
    );
    refuse(
        &|value| value["steps"][4]["source"] = json!("environment"),
        "(step index 4)",
    );
    // A non-string schema version is invalid, an absent one is missing.
    refuse(
        &|value| value["schema_version"] = json!(1.8),
        "invalid ATIF schema_version",
    );
    refuse(
        &|value| {
            value.as_object_mut().unwrap().remove("schema_version");
        },
        "missing ATIF schema_version",
    );
    // A trajectory without model calls is refused whole.
    refuse(
        &|value| {
            value["steps"] = json!([
                {"step_id": 1, "source": "user", "message": "only context"}
            ])
        },
        "ATIF trajectory contains no model calls",
    );
}

#[test]
fn atif_identity_prefers_document_unique_trajectory_id() {
    let scratch = tempfile::tempdir().expect("scratch");
    let mut value: Value =
        serde_json::from_slice(&fs::read(fixture("v1.8-tools.json")).unwrap()).unwrap();
    value["trajectory_id"] = json!("atif-doc-unique");
    let path = scratch.path().join("with-trajectory-id.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let selection = request(path).acquire().unwrap();
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("trajectory_id document imports");
    assert_eq!(sessions[0].session_id, "atif-doc-unique");
}

#[test]
fn atif_shell_actions_carry_commands_and_output_digests() {
    let selection = request(fixture("v1.8-shell-tools.json"))
        .acquire()
        .expect("snapshot ATIF");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("parse ATIF");
    let session = &sessions[0];
    assert_eq!(session.calls.len(), 3);

    let bash = &session.calls[0].actions[0];
    assert_eq!(bash.tool, "bash");
    assert_eq!(bash.call_id, "call_bash_1");
    assert_eq!(bash.command.as_deref(), Some("printf hello"));
    // ATIF observation content is an agent-rendered view (Harbor's terminus
    // producer wraps it in terminal decorations), never raw stdout, so no
    // output digest is retained and no divergence can be claimed.
    assert!(bash.output_blake3.is_none());
    // ATIF records no per-tool timing or exit facts; a matched observation
    // proves completion, never an exit code. The replacement timing model
    // labels the absent interval unknown rather than inventing it.
    assert!(bash.planned_at_ns.is_none());
    assert!(bash.completed_at_ns.is_none());
    assert!(bash.duration_ns.is_none());
    assert_eq!(
        bash.termination,
        Some(aiperf_workloads::graph::recorded_agent::ImportedToolTermination::Completed)
    );
    assert!(bash.exit_code.is_none());

    assert!(session.calls[1].actions.is_empty());
    let submit = &session.calls[2].actions[0];
    assert_eq!(submit.tool, "submit");
    assert_eq!(submit.call_id, "call_submit_1");
    assert!(submit.command.is_none());
    assert!(submit.output_blake3.is_none());
}

#[test]
fn atif_tools_on_lowering_maps_shell_dispositions() {
    let selection = request(fixture("v1.8-shell-tools.json"))
        .acquire()
        .expect("snapshot ATIF");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("parse ATIF");
    let resolver = BuiltinReplayRequestProfileResolver::new(true, 128, true, false, false, false)
        .expect("tools-on resolver");
    let bundle = lower_imported_agent_sessions(
        &sessions,
        &resolver,
        &TiktokenTokenizer::builtin(),
        &mut LayeredSegmentBuilder::new(),
    )
    .expect("lower ATIF tools-on");
    let program = &bundle.programs[0];
    let tool_nodes: Vec<_> = program
        .profiling
        .graph
        .nodes
        .values()
        .filter_map(|node| match node {
            ExecutableGraphNode::Tool(tool) => Some(tool),
            _ => None,
        })
        .collect();
    assert_eq!(tool_nodes.len(), 2);
    assert_eq!(tool_nodes[0].commands, ["printf hello"]);
    assert_eq!(
        tool_nodes[0].dispositions[0].disposition,
        aiperf_core::model::graph::model::ToolDisposition::Execute
    );
    assert_eq!(tool_nodes[0].dispositions[0].exit_code, None);
    assert!(tool_nodes[0].dispositions[0].output_blake3.is_none());
    assert_eq!(
        tool_nodes[1].dispositions[0].disposition,
        aiperf_core::model::graph::model::ToolDisposition::Submit
    );
}

#[test]
fn atif_confirmation_labelled_submit_never_completes_the_trace() {
    // The aiperf export labels the shell presets' double-confirm answer
    // (`extra.aiperf_termination = "confirmation_answered"`): that submit
    // never settled, so the replay must run on past it — both submits' turns
    // and the trailing command all lower, and only the settling submit
    // completes the trace.
    let selection = request(fixture("v1.8-shell-double-confirm.json"))
        .acquire()
        .expect("snapshot ATIF");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("parse ATIF");
    let session = &sessions[0];
    assert_eq!(session.calls.len(), 4);
    assert_eq!(
        session.calls[1].actions[0].termination,
        Some(
            aiperf_workloads::graph::recorded_agent::ImportedToolTermination::ConfirmationAnswered
        ),
        "the labelled observation is no completion"
    );
    assert_eq!(
        session.calls[3].actions[0].termination,
        Some(aiperf_workloads::graph::recorded_agent::ImportedToolTermination::Completed)
    );

    let resolver = BuiltinReplayRequestProfileResolver::new(true, 128, true, false, false, false)
        .expect("tools-on resolver");
    let bundle = lower_imported_agent_sessions(
        &sessions,
        &resolver,
        &TiktokenTokenizer::builtin(),
        &mut LayeredSegmentBuilder::new(),
    )
    .expect("lower ATIF tools-on");
    let program = &bundle.programs[0];
    let tool_nodes: Vec<_> = program
        .profiling
        .graph
        .nodes
        .values()
        .filter_map(|node| match node {
            ExecutableGraphNode::Tool(tool) => Some(tool),
            _ => None,
        })
        .collect();
    assert_eq!(
        tool_nodes.len(),
        4,
        "both submits' turns and the trailing command all lower"
    );
    let dispositions: Vec<_> = tool_nodes
        .iter()
        .map(|node| node.dispositions[0].disposition)
        .collect();
    assert_eq!(
        dispositions,
        [
            aiperf_core::model::graph::model::ToolDisposition::Execute,
            aiperf_core::model::graph::model::ToolDisposition::RecordedDenied,
            aiperf_core::model::graph::model::ToolDisposition::Execute,
            aiperf_core::model::graph::model::ToolDisposition::Submit,
        ],
    );
}

#[test]
fn atif_tools_on_lowering_refuses_unmapped_functions_by_name() {
    let selection = request(fixture("v1.8-tools.json"))
        .acquire()
        .expect("snapshot ATIF");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("parse ATIF");
    let resolver = BuiltinReplayRequestProfileResolver::new(true, 128, true, false, false, false)
        .expect("tools-on resolver");
    let error = match lower_imported_agent_sessions(
        &sessions,
        &resolver,
        &TiktokenTokenizer::builtin(),
        &mut LayeredSegmentBuilder::new(),
    ) {
        Ok(_) => panic!("the unmapped function must refuse tools-on lowering"),
        Err(error) => error,
    };
    let message = format!("{error}");
    assert!(
        message.contains("lookup") && message.contains("no registered implementation"),
        "{message}"
    );
}

/// Oracle verification against Harbor's own golden terminus-2 trajectories
/// (vendored unmodified from harbor-upstream `tests/golden/terminus_2/`).
/// The timeout golden shows the producer's observation content is a rendered
/// terminal view (`New Terminal Output:\n\nroot@...# <cmd>`), never raw
/// stdout — so no output digest is retained and no divergence is claimed,
/// and the session continues after the timed-out call exactly as recorded.
#[test]
fn harbor_golden_terminus2_timeout_imports_with_rendered_observation_semantics() {
    let selection = request(fixture("harbor-golden-terminus2-timeout.trajectory.json"))
        .acquire()
        .expect("snapshot Harbor golden");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("parse Harbor golden");
    assert_eq!(sessions.len(), 1);
    let session = &sessions[0];
    assert_eq!(session.calls.len(), 3);
    assert!(session.tool_results_complete);
    assert_eq!(session.completed_tool_count, 3);

    for (index, call_id) in ["call_0_1", "call_1_1", "call_2_1"].iter().enumerate() {
        let action = &session.calls[index].actions[0];
        assert_eq!(action.tool, "bash_command");
        assert_eq!(&action.call_id, call_id);
        // Terminus projects the command as `keystrokes`, not `command`: no
        // executable command is synthesized for an agent-family-specific
        // argument shape.
        assert!(action.command.is_none());
        // A matched observation proves completion; it records no exit code.
        assert_eq!(
            action.termination,
            Some(aiperf_workloads::graph::recorded_agent::ImportedToolTermination::Completed)
        );
        assert!(action.exit_code.is_none());
        // Rendered observation content never becomes a divergence digest.
        assert!(action.output_blake3.is_none());
    }
}

/// The summarization golden carries content-only results (no
/// `source_call_id`) and a subagent reference: both import as context, never
/// as fabricated tool evidence.
#[test]
fn harbor_golden_terminus2_summarization_imports_context_only_results() {
    let selection = request(fixture(
        "harbor-golden-terminus2-summarization.trajectory.json",
    ))
    .acquire()
    .expect("snapshot Harbor golden");
    let sessions =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect("parse Harbor golden");
    assert_eq!(sessions.len(), 1);
    let session = &sessions[0];
    assert!(session.calls.iter().all(|call| call.actions.is_empty()));
    assert_eq!(session.completed_tool_count, 0);
}
