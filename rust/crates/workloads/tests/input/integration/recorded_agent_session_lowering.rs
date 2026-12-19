// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lowering and adapter integration coverage for imported agent sessions.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use aiperf_core::config::model::dataset::{
    AtifAggregatedStepPolicy, RecordedAgentGraphConfig, RecordedAgentSourceFormat,
};
use aiperf_core::model::graph::input::validate_lowered_bundle;
use aiperf_core::model::graph::model::{
    ChannelType, ExecutableGraphNode, GraphRecord, LlmNode, ReducerName,
};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::PromptItem;
use aiperf_core::segment_store::segment::{ContentKind, ContentMetadata, SegmentStore};
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::graph::recorded_agent::{
    BuiltinReplayRequestProfileResolver, ImportedAgentSession, ImportedAgentSource,
    ImportedModelCall, ImportedSessionFamily, RawJsonMessage, discover_imported_agent_read_set,
    lower_imported_agent_sessions, parse_imported_agent_sessions,
    parse_imported_agent_sessions_with_preloaded,
};
use bytes::Bytes;
use serde_json::json;
use {
    aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::CacheBustTarget,
    aiperf_workloads::input::graph_input::GraphInputAdapter,
    aiperf_workloads::input::graph_input::GraphInputContext,
    aiperf_workloads::input::graph_input::RecordedAgentRunnerGraphInputAdapter,
    aiperf_workloads::input::graph_input::prepare_local_graph_inspection_input,
    aiperf_workloads::input::graph_input::selected_imported_agent_request,
};

fn fixture(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/input/fixtures/recorded_agent_session_import")
        .join(path)
}

/// A graph fixture carrying the wire-required declared defaults with the
/// test's authored members overlaid, so concise fixtures name only the fields
/// they vary.
fn graph_with(overrides: serde_json::Value) -> serde_json::Value {
    let mut graph = serde_json::to_value(RecordedAgentGraphConfig::default())
        .expect("the default recorded-agent graph encodes");
    graph
        .as_object_mut()
        .expect("graph object")
        .extend(overrides.as_object().expect("overrides object").clone());
    graph
}

fn edge_pairs(program: &aiperf_core::model::graph::model::GraphTraceProgram) -> Vec<(&str, &str)> {
    program
        .profiling
        .graph
        .edges
        .iter()
        .map(|edge| (edge.source.as_str(), edge.target.as_str()))
        .collect()
}

fn llm_nodes(
    program: &aiperf_core::model::graph::model::GraphTraceProgram,
) -> Vec<&aiperf_core::model::graph::model::LlmNode> {
    program
        .profiling
        .graph
        .nodes
        .values()
        .filter_map(|node| match node {
            ExecutableGraphNode::Llm(node) => Some(node),
            ExecutableGraphNode::Tool(_) | ExecutableGraphNode::NoRequest(_) => None,
        })
        .collect()
}

fn prompt_handles(
    store: &dyn SegmentStore,
    graph: &GraphRecord,
    node: &LlmNode,
) -> Vec<aiperf_core::model::exchange::endpoint::Handle> {
    let mut current = Some(node.program);
    let mut chain = Vec::new();
    while let Some(id) = current {
        chain.push(id);
        current = graph.programs.node(id).unwrap().prefix;
    }
    chain
        .into_iter()
        .rev()
        .flat_map(|id| {
            graph
                .programs
                .own_items(id)
                .unwrap()
                .iter()
                .map(|item| match item {
                    PromptItem::Seg(view) => store
                        .handles()
                        .find(|handle| {
                            let node = store.required_node(*handle).expect("enumerated node");
                            node.kind() == ContentKind::Message && node.bytes == Some(*view)
                        })
                        .expect("message view has complete typed metadata"),
                    _ => panic!("imported request must contain only static message views"),
                })
        })
        .collect()
}

fn lowered_message_wires(
    bundle: &aiperf_core::model::graph::input::GraphInputBundle,
) -> Vec<Vec<Bytes>> {
    llm_nodes(&bundle.programs[0])
        .into_iter()
        .map(|node| {
            prompt_handles(
                bundle.segments.as_ref(),
                &bundle.programs[0].profiling.graph,
                node,
            )
            .iter()
            .map(|seg| {
                let ContentMetadata::Message { .. } = bundle
                    .segments
                    .required_node(*seg)
                    .expect("lowered message")
                    .metadata
                else {
                    panic!("imported request item must be a message");
                };
                bundle
                    .segments
                    .shared(bundle.segments.view(*seg).expect("message view"))
                    .expect("sealed message wire")
            })
            .collect()
        })
        .collect()
}

fn builtin_tokenizer() -> TiktokenTokenizer {
    TiktokenTokenizer::builtin()
}

#[test]
fn imported_codex_sessions_lower_to_linear_recorded_replay_graphs() {
    let read_set = discover_imported_agent_read_set(
        &fixture("codex/linear.jsonl"),
        None,
        RecordedAgentSourceFormat::Codex,
        None,
    )
    .expect("discover Codex fixture");
    let sessions = parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse)
        .expect("parse Codex fixture");
    let mut pool = LayeredSegmentBuilder::new();
    let tokenizer = builtin_tokenizer();
    let resolver = BuiltinReplayRequestProfileResolver::new(true, 123, false, false, false, false)
        .expect("valid resolver");

    let bundle = lower_imported_agent_sessions(&sessions, &resolver, &tokenizer, &mut pool)
        .expect("lower imported Codex session");
    let program = &bundle.programs[0];
    let replay = program.replay.as_ref().expect("replay metadata");

    assert_eq!(program.profiling.trace.id, sessions[0].session_id);
    assert_eq!(
        edge_pairs(program),
        [("START", "llm_0"), ("llm_0", "llm_1"), ("llm_1", "END")]
    );
    assert!(
        program
            .profiling
            .graph
            .nodes
            .values()
            .all(|node| node.as_llm().is_some())
    );
    assert!(program.environment.is_none() && program.warmup.is_none());
    assert_eq!(program.driver.kind, "recorded_replay");
    assert_eq!(replay.target_output_tokens, vec![0, 0]);
    assert_eq!(bundle.metadata.format, "agent_recording");
    assert_eq!(replay.identity.adapter, "codex");
    assert_eq!(replay.identity.family, "session");
    assert_eq!(replay.expected_tool_node_count, 0);
    assert_eq!(replay.request_profile_identity, "recorded-agent:codex");
    assert_eq!(
        replay.comparability_annotations["request_wire_exact"],
        false
    );
    assert_eq!(
        replay.comparability_annotations["tool_results_complete"],
        true
    );

    let nodes = llm_nodes(program);
    assert_eq!(nodes.len(), 2);
    for node in nodes.iter() {
        let input_tokens = prompt_handles(bundle.segments.as_ref(), &program.profiling.graph, node)
            .iter()
            .map(|seg| {
                bundle
                    .segments
                    .required_node(*seg)
                    .expect("lowered message segment")
                    .token_count()
                    .expect("lowered message has token ids") as u64
            })
            .sum::<u64>();
        assert_eq!(
            program
                .profiling
                .graph
                .programs
                .node(node.program)
                .unwrap()
                .counts
                .tokens,
            input_tokens
        );
        assert_eq!(node.metadata["input_tokens"], input_tokens);
        let request = node.request.as_ref().expect("request policy");
        assert_eq!(node.max_tokens, Some(123));
        assert!(node.streaming);
        assert!(request.tools.is_none());
        assert!(request.additional_body.is_none());
        assert!(request.model.is_none());
        assert!(
            program
                .profiling
                .graph
                .programs
                .splice_keys(node.program)
                .unwrap()
                .next()
                .is_none()
        );
        let channel = program
            .profiling
            .graph
            .state
            .get(&node.output)
            .expect("node output channel");
        assert_eq!(channel.channel_type, ChannelType::Messages);
        assert_eq!(channel.reducer, ReducerName::AddMessages);
    }

    let first_handles =
        prompt_handles(bundle.segments.as_ref(), &program.profiling.graph, nodes[0]);
    let second_handles =
        prompt_handles(bundle.segments.as_ref(), &program.profiling.graph, nodes[1]);
    assert_eq!(first_handles, second_handles[..first_handles.len()]);
    let ContentMetadata::Message { .. } = bundle
        .segments
        .required_node(first_handles[0])
        .expect("first wire")
        .metadata
    else {
        panic!("imported request history must use message segments");
    };
    let wire = bundle
        .segments
        .bytes(
            bundle
                .segments
                .view(first_handles[0])
                .expect("message view"),
        )
        .expect("message bytes");
    assert_eq!(
        wire,
        "{\"role\":\"system\",\"content\":\"You are Codex…\"}".as_bytes()
    );
}

#[test]
fn imported_replay_cycle_is_refused_by_execution_finalization() {
    let read_set = discover_imported_agent_read_set(
        &fixture("codex/linear.jsonl"),
        None,
        RecordedAgentSourceFormat::Codex,
        None,
    )
    .expect("discover Codex fixture");
    let sessions = parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse)
        .expect("parse Codex fixture");
    let mut pool = LayeredSegmentBuilder::new();
    let mut bundle = lower_imported_agent_sessions(
        &sessions,
        &BuiltinReplayRequestProfileResolver::default(),
        &builtin_tokenizer(),
        &mut pool,
    )
    .expect("lower imported Codex session");
    bundle.programs[0]
        .profiling
        .graph
        .edges
        .push(aiperf_core::model::graph::model::StaticEdge {
            source: "llm_1".into(),
            target: "llm_0".into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });

    let Err(error) = validate_lowered_bundle(bundle) else {
        panic!("execution finalization must reject the replay cycle");
    };
    assert_eq!(error, "graph-cycle: \"llm_0\" -> \"llm_1\" -> \"llm_0\"");
}

#[test]
fn imported_tool_delay_applies_only_to_the_next_llm_edge() {
    let read_set = discover_imported_agent_read_set(
        &fixture("codex/with_tools.jsonl"),
        None,
        RecordedAgentSourceFormat::Codex,
        None,
    )
    .expect("discover Codex fixture");
    let sessions = parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse)
        .expect("parse Codex fixture");
    let mut pool = LayeredSegmentBuilder::new();
    let tokenizer = builtin_tokenizer();
    let resolver = BuiltinReplayRequestProfileResolver::default();
    let bundle = lower_imported_agent_sessions(&sessions, &resolver, &tokenizer, &mut pool)
        .expect("lower imported Codex session");
    let program = &bundle.programs[0];

    assert_eq!(
        edge_pairs(program),
        [
            ("START", "llm_0"),
            ("llm_0", "llm_1"),
            ("llm_1", "llm_2"),
            ("llm_2", "END"),
        ]
    );
    let delayed = program
        .profiling
        .graph
        .edges
        .iter()
        .filter(|edge| edge.delay_after_predecessor_us.is_some())
        .collect::<Vec<_>>();
    assert_eq!(delayed.len(), 1);
    assert_eq!(delayed[0].source, "llm_0");
    assert_eq!(delayed[0].target, "llm_1");
    assert_eq!(delayed[0].delay_after_predecessor_us, Some(250_000.0));
    assert_eq!(
        program
            .replay
            .as_ref()
            .expect("replay")
            .expected_tool_node_count,
        1
    );
}

#[test]
fn target_output_tokens_stays_zero_for_a_wireless_call_with_usage() {
    // The gate's discriminating pin: a provider-native call (no exact-wire
    // bundle) reports zero target output tokens even when the source recorded
    // completion usage. The exact-wire counterpart is pinned by the
    // importer's lowering test (`vec![11, 5]`).
    let session = ImportedAgentSession {
        session_id: "gated".into(),
        source: ImportedAgentSource::HarborAtif,
        source_path: fixture("codex/linear.jsonl"),
        source_digest: "digest".into(),
        model: None,
        atif: None,
        system_prompt: None,
        cwd_present: false,
        git_branch_present: false,
        parent: None,
        request_history: Default::default(),
        calls: vec![ImportedModelCall {
            source_id: "call".into(),
            request_messages: vec![RawJsonMessage {
                role: "user".into(),
                wire: Bytes::from_static(b"{\"role\":\"user\",\"content\":\"x\"}"),
            }],
            model: None,
            delay_after_previous_us: None,
            tool_schema_available: false,
            output_tokens: Some(5),
            aggregated_step: false,
            wire: None,
            actions: Vec::new(),
            started_at_ns: None,
            settled_at_ns: None,
        }],
        observed_tool_count: 0,
        completed_tool_count: 0,
        ignored_record_count: 0,
        omitted_reasoning_count: 0,
        tool_results_complete: true,
        stop_reason: None,
    };
    let bundle = lower_imported_agent_sessions(
        &[session],
        &BuiltinReplayRequestProfileResolver::default(),
        &builtin_tokenizer(),
        &mut LayeredSegmentBuilder::new(),
    )
    .expect("lower the wireless session");
    assert_eq!(
        bundle.programs[0]
            .replay
            .as_ref()
            .expect("replay")
            .target_output_tokens,
        vec![0],
        "a wire-less call keeps the landed zero fill even with recorded usage"
    );
}

#[test]
fn imported_request_history_per_call_messages_lower_and_preserve_completed_tool_count() {
    let session = ImportedAgentSession {
        session_id: "interrupted".into(),
        source: ImportedAgentSource::Codex,
        source_path: fixture("codex/linear.jsonl"),
        source_digest: "digest".into(),
        model: None,
        atif: None,
        system_prompt: None,
        cwd_present: false,
        git_branch_present: false,
        parent: None,
        request_history: Default::default(),
        calls: vec![ImportedModelCall {
            source_id: "call".into(),
            request_messages: vec![RawJsonMessage {
                role: "user".into(),
                wire: Bytes::from_static(b"{\"role\":\"user\",\"content\":\"x\"}"),
            }],
            model: None,
            delay_after_previous_us: None,
            tool_schema_available: false,
            output_tokens: None,
            aggregated_step: false,
            wire: None,
            actions: Vec::new(),
            started_at_ns: None,
            settled_at_ns: None,
        }],
        observed_tool_count: 1,
        completed_tool_count: 0,
        ignored_record_count: 0,
        omitted_reasoning_count: 0,
        tool_results_complete: false,
        stop_reason: None,
    };
    let bundle = lower_imported_agent_sessions(
        &[session],
        &BuiltinReplayRequestProfileResolver::default(),
        &builtin_tokenizer(),
        &mut LayeredSegmentBuilder::new(),
    )
    .expect("lower interrupted session");
    assert_eq!(
        bundle.programs[0]
            .profiling
            .graph
            .programs
            .node(llm_nodes(&bundle.programs[0])[0].program)
            .unwrap()
            .counts
            .messages,
        1,
        "per-call request_messages supply history when the shared archive is empty",
    );
    assert_eq!(
        bundle.programs[0]
            .replay
            .as_ref()
            .expect("replay")
            .expected_tool_node_count,
        0
    );
}

#[test]
fn imported_request_history_shared_and_per_call_lower_in_exact_wire_order() {
    let read_set = discover_imported_agent_read_set(
        &fixture("codex/linear.jsonl"),
        None,
        RecordedAgentSourceFormat::Codex,
        None,
    )
    .expect("discover Codex fixture");
    let shared = parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse)
        .expect("parse Codex fixture")[0]
        .clone();
    let expected_calls = vec![
        vec![
            RawJsonMessage {
                role: "system".into(),
                wire: Bytes::from_static(
                    "{\"role\":\"system\",\"content\":\"You are Codex…\"}".as_bytes(),
                ),
            },
            RawJsonMessage {
                role: "user".into(),
                wire: Bytes::from_static(
                    "{\"role\":\"user\",\"content\":\"Write fizzbuzz.\"}".as_bytes(),
                ),
            },
        ],
        vec![
            RawJsonMessage {
                role: "system".into(),
                wire: Bytes::from_static(
                    "{\"role\":\"system\",\"content\":\"You are Codex…\"}".as_bytes(),
                ),
            },
            RawJsonMessage {
                role: "user".into(),
                wire: Bytes::from_static(
                    "{\"role\":\"user\",\"content\":\"Write fizzbuzz.\"}".as_bytes(),
                ),
            },
            RawJsonMessage {
                role: "assistant".into(),
                wire: Bytes::from_static(
                    "{\"role\":\"assistant\",\"content\":\"Sure, here it is.\"}".as_bytes(),
                ),
            },
            RawJsonMessage {
                role: "user".into(),
                wire: Bytes::from_static(
                    "{\"role\":\"user\",\"content\":\"Now in Go.\"}".as_bytes(),
                ),
            },
        ],
    ];
    let expected_wires = expected_calls
        .iter()
        .map(|messages| {
            messages
                .iter()
                .map(|message| message.wire.clone())
                .collect()
        })
        .collect::<Vec<Vec<Bytes>>>();
    let mut per_call = shared.clone();
    assert_eq!(per_call.calls.len(), expected_calls.len());
    for (call, messages) in per_call.calls.iter_mut().zip(expected_calls) {
        call.request_messages = messages;
    }
    per_call.request_history = Default::default();

    let tokenizer = builtin_tokenizer();
    let resolver = BuiltinReplayRequestProfileResolver::default();
    let shared_bundle = lower_imported_agent_sessions(
        &[shared],
        &resolver,
        &tokenizer,
        &mut LayeredSegmentBuilder::new(),
    )
    .expect("lower shared request history");
    let per_call_bundle = lower_imported_agent_sessions(
        &[per_call],
        &resolver,
        &tokenizer,
        &mut LayeredSegmentBuilder::new(),
    )
    .expect("lower per-call request history");

    assert_eq!(lowered_message_wires(&shared_bundle), expected_wires);
    assert_eq!(lowered_message_wires(&per_call_bundle), expected_wires);
}

#[test]
fn imported_lowering_rejects_empty_or_mismatched_message_roles() {
    for (role, wire) in [
        ("", b"{\"role\":\"user\",\"content\":\"x\"}".as_slice()),
        (
            "assistant",
            b"{\"role\":\"user\",\"content\":\"x\"}".as_slice(),
        ),
    ] {
        let session = ImportedAgentSession {
            session_id: "roles".into(),
            source: ImportedAgentSource::Codex,
            source_path: fixture("codex/linear.jsonl"),
            source_digest: "digest".into(),
            model: None,
            atif: None,
            system_prompt: None,
            cwd_present: false,
            git_branch_present: false,
            parent: None,
            request_history: Default::default(),
            observed_tool_count: 0,
            completed_tool_count: 0,
            ignored_record_count: 0,
            omitted_reasoning_count: 0,
            tool_results_complete: true,
            stop_reason: None,
            calls: vec![ImportedModelCall {
                source_id: "call".into(),
                request_messages: vec![RawJsonMessage {
                    role: role.into(),
                    wire: Bytes::copy_from_slice(wire),
                }],
                model: None,
                delay_after_previous_us: None,
                tool_schema_available: false,
                output_tokens: None,
                aggregated_step: false,
                wire: None,
                actions: Vec::new(),
                started_at_ns: None,
                settled_at_ns: None,
            }],
        };
        assert!(
            lower_imported_agent_sessions(
                &[session],
                &BuiltinReplayRequestProfileResolver::default(),
                &builtin_tokenizer(),
                &mut LayeredSegmentBuilder::new(),
            )
            .is_err()
        );
    }
}

#[test]
fn imported_adapter_rejects_tools_sampling_and_standard_scenario() {
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    for (graph_extra, extra) in [
        (json!({"execute_tools": true}), json!({})),
        (json!({}), json!({"use_recorded_sampling": true})),
        (json!({}), json!({"standard_scenario": true})),
    ] {
        let mut input = json!({
            "type": "file", "format": "agent_recording", "path": fixture("codex/linear.jsonl"),
            "sampling": "sequential", "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "codex"},
        });
        input["graph"]
            .as_object_mut()
            .expect("graph")
            .extend(graph_extra.as_object().expect("object").clone());
        input
            .as_object_mut()
            .expect("object")
            .extend(extra.as_object().expect("object").clone());
        let raw = serde_json::value::to_raw_value(&input).expect("raw graph input");
        assert!(
            runtime
                .block_on(adapter.load(
                    &raw,
                    &GraphInputContext {
                        tokenizer: &tokenizer,
                        run_random_seed: Some(7),
                        load_timing: None,
                    },
                ))
                .is_err()
        );
    }
}

#[test]
fn imported_adapter_rejects_tool_and_pinch_images_without_tool_execution() {
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    for graph_extra in [
        json!({"tool_image": "registry.invalid/tool:latest"}),
        json!({"pinch_image": "registry.invalid/pinch:latest"}),
    ] {
        let mut input = json!({
            "type": "file", "format": "agent_recording", "path": fixture("codex/linear.jsonl"),
            "sampling": "sequential", "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "codex"},
        });
        input["graph"]
            .as_object_mut()
            .expect("graph")
            .extend(graph_extra.as_object().expect("object").clone());
        let raw = serde_json::value::to_raw_value(&input).expect("raw graph input");
        let error = runtime
            .block_on(adapter.load(
                &raw,
                &GraphInputContext {
                    tokenizer: &tokenizer,
                    run_random_seed: Some(7),
                    load_timing: None,
                },
            ))
            .expect_err("imported source must reject image authority");
        assert!(format!("{error:#}").contains("imported recorded-agent sessions reject"));
    }
}

#[test]
fn imported_lowering_emits_complete_metadata_without_adapter_warning() {
    let read_set = discover_imported_agent_read_set(
        &fixture("codex/linear.jsonl"),
        None,
        RecordedAgentSourceFormat::Codex,
        None,
    )
    .expect("discover Codex");
    let sessions = parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse)
        .expect("parse Codex");
    let mut pool = LayeredSegmentBuilder::new();
    let tokenizer = builtin_tokenizer();
    let bundle = lower_imported_agent_sessions(
        &sessions,
        &BuiltinReplayRequestProfileResolver::new(true, 321, false, true, false, false)
            .expect("resolver"),
        &tokenizer,
        &mut pool,
    )
    .expect("lower Codex");
    let replay = bundle.programs[0].replay.as_ref().expect("replay");
    assert_eq!(bundle.metadata.warning_facts.len(), 0);
    assert_eq!(
        bundle.programs[0].profiling.graph.nodes["llm_0"]
            .as_llm()
            .expect("llm")
            .request
            .as_ref()
            .expect("request")
            .model
            .as_deref(),
        sessions[0].model.as_deref()
    );
    for (key, value) in [
        ("source_format", json!("codex")),
        ("request_wire_exact", json!(false)),
        ("tool_schema_available", json!(false)),
        ("output_tokens_available", json!(false)),
        ("model_latency_available", json!(false)),
        ("reasoning_included", json!(false)),
        ("tool_results_complete", json!(true)),
        ("subagent_topology", json!("none")),
        ("ignored_record_count", json!(4)),
        ("omitted_reasoning_count", json!(1)),
        ("cwd_present", json!(true)),
        ("git_branch_present", json!(true)),
    ] {
        assert_eq!(replay.comparability_annotations[key], value);
    }
}

#[test]
fn recorded_agent_auto_directory_is_rejected() {
    let error = discover_imported_agent_read_set(
        &fixture("codex"),
        None,
        RecordedAgentSourceFormat::Auto,
        None,
    )
    .expect_err("auto directories require explicit source format");
    assert!(error.to_string().contains("explicit source_format"));
}

#[test]
fn recorded_agent_adapter_auto_directory_is_not_claimed_as_an_imported_session() {
    let source = tempfile::tempdir().expect("temporary strict recording directory");
    fs::write(
        source.path().join("recording.json"),
        serde_json::to_vec(&json!({
            "format": "mini-swe-agent-recording-1.0",
            "metadata": {"instance_id": "strict-auto-directory"},
            "events": [{
                "id": 1,
                "type": "model_call",
                "timestamp": 1.0,
                "duration_ns": 10,
                "provider_request": {"messages": [{"role": "user", "content": "one"}]},
                "response_message": {
                    "role": "assistant",
                    "content": "one",
                    "extra": {"response": {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}}
                }
            }]
        }))
        .expect("strict recording JSON"),
    )
    .expect("write strict recording");
    let dataset = json!({
        "type": "file", "format": "agent_recording", "path": source.path(),
        "sampling": "sequential", "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "auto"},
    });

    assert!(
        selected_imported_agent_request(&dataset)
            .expect("auto directory routing is configuration-only")
            .is_none(),
        "auto directories must reach strict recorded-source content detection"
    );

    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let raw = serde_json::value::to_raw_value(&dataset).expect("raw graph input");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let prepared = runtime
        .block_on(adapter.load(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(7),
                load_timing: None,
            },
        ))
        .expect("graph auto directory reaches strict recording discovery");
    assert_eq!(prepared.bundle.programs.len(), 1);
    assert_eq!(
        prepared.bundle.programs[0]
            .replay
            .as_ref()
            .expect("strict replay metadata")
            .identity
            .task_id,
        "strict-auto-directory"
    );
}

#[test]
fn imported_trajectory_endpoint_recheck_fires_at_engine_prepare() {
    // The engine-side chat re-check stands independent of config validation:
    // this drives the raw adapter (no Config v2 layer) with a non-chat
    // endpoint and the committed Full-mode trial directory.
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let input = json!({
        "type": "file", "format": "agent_recording",
        "path": fixture("aiperf_trajectory/trial-0"),
        "sampling": "sequential",
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "aiperf_trajectory"},
    });
    let raw = serde_json::value::to_raw_value(&input).expect("raw graph input");
    let error = runtime
        .block_on(adapter.load_for_endpoint(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(7),
                load_timing: None,
            },
            "messages",
        ))
        .expect_err("the engine prepare re-check refuses a non-chat endpoint");
    assert!(
        format!("{error:#}").contains("aiperf_trajectory replay requires endpoint type chat"),
        "the prepare-time refusal names the dialect rule: {error:#}"
    );
}

#[test]
fn trajectory_parse_reuses_preloaded_log_bytes_instead_of_reopening_the_file() {
    // The eval-run seal check reads a trial log once; the parser must decode
    // that same buffer rather than reopening the file. Preloading deliberately
    // different bytes proves the file is not reopened: the file-backed parse
    // succeeds, while the preloaded bytes are what the parser actually decodes.
    let trial = fixture("aiperf_trajectory/trial-0");
    let read_set = discover_imported_agent_read_set(
        &trial,
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("the trajectory trial discovers");
    let baseline = parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse)
        .expect("the file-backed parse succeeds");
    assert_eq!(baseline.len(), 1);
    let log = read_set
        .files
        .iter()
        .find(|file| file.family == ImportedSessionFamily::Session)
        .expect("the read set names one session log");

    let exact = fs::read(&log.path).expect("the log is readable");
    let reused = parse_imported_agent_sessions_with_preloaded(
        &read_set,
        AtifAggregatedStepPolicy::Refuse,
        &BTreeMap::from([(log.path.clone(), exact)]),
    )
    .expect("preloaded exact bytes parse identically");
    assert_eq!(reused.len(), baseline.len());
    assert_eq!(reused[0].session_id, baseline[0].session_id);
    assert_eq!(reused[0].calls.len(), baseline[0].calls.len());
    assert_eq!(
        reused[0].source_digest, baseline[0].source_digest,
        "the digest is still computed over the parsed bytes"
    );

    parse_imported_agent_sessions_with_preloaded(
        &read_set,
        AtifAggregatedStepPolicy::Refuse,
        &BTreeMap::from([(log.path.clone(), b"{\"seq\":0}\n".to_vec())]),
    )
    .expect_err("the preloaded bytes are what the parser decodes, not the file");
}

#[test]
fn auto_attempt_directory_refusal_names_the_trajectory_source() {
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let input = json!({
        "type": "file", "format": "agent_recording",
        "path": fixture("aiperf_trajectory/trial-0"),
        "sampling": "sequential",
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "auto"},
    });
    let raw = serde_json::value::to_raw_value(&input).expect("raw graph input");
    let error = runtime
        .block_on(adapter.load(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(7),
                load_timing: None,
            },
        ))
        .expect_err("an attempt directory under auto is refused with the route named");
    assert!(
        format!("{error:#}").contains("source_format: aiperf_trajectory"),
        "the refusal points at the explicit source: {error:#}"
    );
}

#[test]
fn recorded_agent_adapter_auto_selects_external_suite_without_source_defaults() {
    let source = tempfile::tempdir().expect("temporary suite root");
    let manifest_path = source.path().join("suite/manifest.json");
    fs::create_dir_all(manifest_path.parent().expect("suite directory")).expect("make suite");
    fs::write(
        source.path().join("recording.json"),
        serde_json::to_vec(&json!({
            "metadata": {"instance_id": "suite-trace"},
            "events": [{
                "id": 1,
                "type": "model_call",
                "timestamp": 1.0,
                "duration_ns": 10,
                "provider_request": {"messages": [{"role": "user", "content": "one"}]},
                "response_message": {"role": "assistant", "content": "one"}
            }]
        }))
        .expect("strict recording JSON"),
    )
    .expect("write strict recording");
    fs::write(
        &manifest_path,
        serde_json::to_vec(&json!({
            "mode": "replay", "recordings_root": "source-only",
            "defaults": {
                "fallback_max_output_tokens": 999,
                "extra_request_body": {"source_only": true}
            },
            "tasks": [{
                "adapter": "swebench", "family": "swe", "task_id": "suite-task",
                "recording": "recording.json"
            }]
        }))
        .expect("suite JSON"),
    )
    .expect("write suite");
    let dataset = json!({
        "type": "file", "format": "agent_recording", "path": "suite/manifest.json",
        "replay_root": source.path(), "sampling": "sequential", "fallback_max_tokens": 17,
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "auto"},
    });

    assert!(
        selected_imported_agent_request(&dataset)
            .expect("suite selection remains on the strict source route")
            .is_none()
    );
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let raw = serde_json::value::to_raw_value(&dataset).expect("raw graph input");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let prepared = runtime
        .block_on(adapter.load(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(7),
                load_timing: None,
            },
        ))
        .expect("auto source format lowers an accepted external suite");

    let program = &prepared.bundle.programs[0];
    assert_eq!(
        program
            .replay
            .as_ref()
            .expect("replay metadata")
            .identity
            .task_id,
        "suite-task"
    );
    assert_eq!(llm_nodes(program)[0].max_tokens, Some(17));
}

#[test]
fn recorded_agent_mini_swe_rejects_claude_only_subagent_selection_before_io() {
    let dataset = json!({
        "type": "file", "format": "agent_recording", "path": "/missing/recording.json",
        "sampling": "sequential",
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "mini_swe_agent", "include_subagents": false},
    });

    let error = match selected_imported_agent_request(&dataset) {
        Ok(_) => panic!("Mini-SWE replay accepted the Claude-only selector"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("include_subagents"), "{error:#}");
}

#[test]
fn recorded_agent_auto_directory_rejects_claude_only_subagent_selection_before_io() {
    let source = tempfile::tempdir().expect("temporary strict recording directory");
    let dataset = json!({
        "type": "file", "format": "agent_recording", "path": source.path(),
        "sampling": "sequential",
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "auto", "include_subagents": false},
    });

    let error = match selected_imported_agent_request(&dataset) {
        Ok(_) => panic!("strict auto directory accepted the Claude-only selector"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("include_subagents"), "{error:#}");
}

#[test]
fn recorded_agent_adapter_mini_swe_rejects_jsonl() {
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let raw = serde_json::value::to_raw_value(&json!({
        "type": "file", "format": "agent_recording", "path": fixture("codex/linear.jsonl"),
        "sampling": "sequential", "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "mini_swe_agent"},
    }))
    .expect("raw graph input");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let error = runtime
        .block_on(adapter.load(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(7),
                load_timing: None,
            },
        ))
        .expect_err("Mini-SWE must reject JSONL before strict discovery");
    assert!(error.to_string().contains("rejects JSONL"));
}

#[test]
fn recorded_agent_adapter_accepts_a_writer_version_when_the_event_contract_is_valid() {
    let temporary = tempfile::tempdir().expect("temporary recording source");
    let source = temporary.path().join("future.json");
    fs::write(
        &source,
        serde_json::to_vec(&json!({
            "format": "mini-swe-agent-recording-1.1",
            "metadata": {"instance_id": "future-version"},
            "events": [{
                "id": 1,
                "type": "model_call",
                "timestamp": 1.0,
                "duration_ns": 1,
                "provider_request": {"messages": [{"role": "user", "content": "hello"}]},
                "response_message": {"role": "assistant", "content": "world"}
            }],
        }))
        .expect("recording JSON"),
    )
    .expect("write recording");
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let raw = serde_json::value::to_raw_value(&json!({
        "type": "file", "format": "agent_recording", "path": source,
        "sampling": "sequential", "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "mini_swe_agent"},
    }))
    .expect("raw graph input");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    let prepared = runtime
        .block_on(adapter.load(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(7),
                load_timing: None,
            },
        ))
        .expect("writer provenance does not override valid structural recording admission");

    assert_eq!(prepared.bundle.metadata.format, "agent_recording");
    assert_eq!(prepared.bundle.programs.len(), 1);
}

#[test]
fn recorded_agent_adapter_auto_sniffs_codex_jsonl() {
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let raw = serde_json::value::to_raw_value(&json!({
        "type": "file", "format": "agent_recording", "path": fixture("codex/linear.jsonl"),
        "sampling": "sequential", "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "auto"},
    }))
    .expect("raw graph input");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let prepared = runtime
        .block_on(adapter.load(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(7),
                load_timing: None,
            },
        ))
        .expect("bounded auto Codex import");
    assert_eq!(prepared.bundle.metadata.format, "agent_recording");
    assert_eq!(
        prepared.bundle.programs[0]
            .replay
            .as_ref()
            .expect("replay")
            .identity
            .adapter,
        "codex"
    );
}

#[test]
fn recorded_agent_adapter_auto_rejects_ambiguous_jsonl() {
    let temporary = tempfile::tempdir().expect("temporary source root");
    let source = temporary.path().join("ambiguous.jsonl");
    fs::write(
        &source,
        r#"{"type":"session_meta","payload":{},"sessionId":"ambiguous","parentUuid":null}"#,
    )
    .expect("write ambiguous source");
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let raw = serde_json::value::to_raw_value(&json!({
        "type": "file", "format": "agent_recording", "path": source,
        "sampling": "sequential", "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "auto"},
    }))
    .expect("raw graph input");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let error = runtime
        .block_on(adapter.load(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(7),
                load_timing: None,
            },
        ))
        .expect_err("ambiguous Auto source must fail");
    assert!(format!("{error:#}").contains("ambiguous source markers"));
}

#[test]
fn recorded_agent_adapter_auto_uses_bounded_import_sniff_before_parser_tail_error() {
    let temporary = tempfile::tempdir().expect("temporary source root");
    let source = temporary.path().join("bounded.jsonl");
    let first_record = fs::read_to_string(fixture("codex/linear.jsonl"))
        .expect("read fixture")
        .lines()
        .next()
        .expect("first fixture record")
        .to_owned();
    let mut contents = std::iter::repeat_n(first_record.as_str(), 20)
        .collect::<Vec<_>>()
        .join("\n");
    contents.push_str("\n{malformed-secret-tail\n");
    fs::write(&source, contents).expect("write bounded source");
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let raw = serde_json::value::to_raw_value(&json!({
        "type": "file", "format": "agent_recording", "path": source,
        "sampling": "sequential", "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "auto"},
    }))
    .expect("raw graph input");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let error = runtime
        .block_on(adapter.load(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(7),
                load_timing: None,
            },
        ))
        .expect_err("parser must report the tail after bounded Auto sniffing");
    let message = format!("{error:#}");
    assert!(message.contains("parsing imported recorded-agent session input"));
    assert!(message.contains("invalid JSON"));
    assert!(!message.contains("decoding recorded-agent input"));
}

#[test]
fn recorded_agent_adapter_auto_sniffs_claude_before_endpoint_preflight() {
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let raw = serde_json::value::to_raw_value(&json!({
        "type": "file", "format": "agent_recording", "path": fixture("claude_code/linear.jsonl"),
        "sampling": "sequential", "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "auto"},
    }))
    .expect("raw graph input");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let chat = runtime.block_on(adapter.load_for_endpoint(
        &raw,
        &GraphInputContext {
            tokenizer: &tokenizer,
            run_random_seed: Some(7),
            load_timing: None,
        },
        "chat",
    ));
    assert!(
        chat.expect_err("Auto Claude rejects chat")
            .to_string()
            .contains("messages")
    );
    assert!(
        runtime
            .block_on(adapter.load_for_endpoint(
                &raw,
                &GraphInputContext {
                    tokenizer: &tokenizer,
                    run_random_seed: Some(7),
                    load_timing: None,
                },
                "messages",
            ))
            .is_ok()
    );
}

#[tokio::test]
async fn local_graph_inspection_forwards_selected_endpoint_identity() {
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let tokenizer = TiktokenTokenizer::builtin();
    let chat = prepare_local_graph_inspection_input(
        &resolver,
        &fixture("claude_code/linear.jsonl"),
        "agent_recording",
        &tokenizer,
        "chat",
        None,
        7,
    )
    .await;
    assert!(
        chat.expect_err("Claude chat preflight")
            .to_string()
            .contains("messages")
    );
    assert!(
        prepare_local_graph_inspection_input(
            &resolver,
            &fixture("claude_code/linear.jsonl"),
            "agent_recording",
            &tokenizer,
            "messages",
            None,
            7,
        )
        .await
        .is_ok()
    );
}

#[test]
fn imported_claude_subagent_metadata_retains_parent_identity() {
    let read_set = discover_imported_agent_read_set(
        &fixture("claude_code/with_subagent"),
        None,
        RecordedAgentSourceFormat::ClaudeCode,
        None,
    )
    .expect("discover Claude fixture");
    assert_eq!(read_set.source, ImportedAgentSource::ClaudeCode);
    assert!(
        read_set
            .files
            .iter()
            .any(|file| file.family == ImportedSessionFamily::Subagent)
    );
    let sessions = parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse)
        .expect("parse Claude fixture");
    let mut pool = LayeredSegmentBuilder::new();
    let tokenizer = builtin_tokenizer();
    let bundle = lower_imported_agent_sessions(
        &sessions,
        &BuiltinReplayRequestProfileResolver::default(),
        &tokenizer,
        &mut pool,
    )
    .expect("lower imported Claude sessions");
    let subagent = bundle
        .programs
        .iter()
        .find(|program| program.replay.as_ref().expect("replay").identity.family == "subagent")
        .expect("subagent program");
    let annotations = &subagent
        .replay
        .as_ref()
        .expect("replay")
        .comparability_annotations;
    assert_eq!(annotations["parent_session_id"], "sess-main");
    assert_eq!(annotations["parent_tool_use_id"], "toolu_task_01");
}

#[test]
fn imported_adapter_selects_sources_once_and_enforces_claude_messages_endpoint() {
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let raw = serde_json::value::to_raw_value(&json!({
        "type": "file",
        "format": "agent_recording",
        "path": fixture("claude_code/linear.jsonl"),
        "sampling": "sequential",
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "claude_code"}
    }))
    .expect("raw graph input");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let chat = runtime.block_on(adapter.load_for_endpoint(
        &raw,
        &GraphInputContext {
            tokenizer: &tokenizer,
            run_random_seed: Some(77),
            load_timing: None,
        },
        "chat",
    ));
    assert!(
        chat.expect_err("Claude requires messages endpoint")
            .to_string()
            .contains("messages")
    );
    let prepared = runtime
        .block_on(adapter.load_for_endpoint(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(77),
                load_timing: None,
            },
            "messages",
        ))
        .expect("Claude messages import");
    assert_eq!(prepared.random_seed, None);
    assert!(!prepared.allow_dataset_wrap);
    assert_eq!(prepared.default_output_tokens, 32_768);
    assert_eq!(prepared.cache_bust_target, CacheBustTarget::None);
}

#[test]
fn imported_sessions_attach_the_timing_warmup_tools_off_and_on() {
    // The measurement boundary is per replay trace, not per source family:
    // imported sessions run the fail-fast timing-only warmup before the
    // agent-run clock, exactly like strict corpora — with or without tool
    // execution, since the warmup warms the endpoint, not the sandbox. A
    // request-only replay keeps its exact recorded wire counts unless it asks
    // for the warmup through `dataset.graph.warmup_passes`.
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let load = |input: serde_json::Value, endpoint: &str| {
        let raw = serde_json::value::to_raw_value(&input).expect("raw graph input");
        runtime
            .block_on(adapter.load_for_endpoint(
                &raw,
                &GraphInputContext {
                    tokenizer: &tokenizer,
                    run_random_seed: Some(7),
                    load_timing: None,
                },
                endpoint,
            ))
            .expect("imported session prepares")
    };
    // A request-only profile replay never runs a warmup it did not ask for.
    let unwarmed = load(
        json!({
            "type": "file", "format": "agent_recording",
            "path": fixture("claude_code/linear.jsonl"),
            "sampling": "sequential",
            "graph": graph_with(json!({"source_format": "claude_code"})),
        }),
        "messages",
    );
    assert!(unwarmed.bundle.programs[0].warmup.is_none());
    // Claude Code sessions refuse tool execution: the endpoint warmup still
    // attaches on the request-only path once it is requested explicitly.
    let claude = load(
        json!({
            "type": "file", "format": "agent_recording",
            "path": fixture("claude_code/linear.jsonl"),
            "sampling": "sequential",
            "graph": graph_with(json!({"source_format": "claude_code", "warmup_passes": 1})),
        }),
        "messages",
    );
    // Trajectory imports execute their recorded shell tools: the warmup
    // attaches alongside the resolved environment.
    let trajectory = load(
        json!({
            "type": "file", "format": "agent_recording",
            "path": fixture("aiperf_trajectory/trial-0"),
            "sampling": "sequential",
            "graph": graph_with(json!({
                "source_format": "aiperf_trajectory",
                "execute_tools": true,
                "allow_host_tools": true,
            })),
        }),
        "chat",
    );
    for prepared in [&claude, &trajectory] {
        let program = &prepared.bundle.programs[0];
        let warmup = program.warmup.as_ref().expect("timing warmup attached");
        assert_eq!(
            warmup.trace.id,
            format!("{}::warmup", program.profiling.trace.id)
        );
        let node = warmup.graph.nodes["warmup_llm"]
            .as_llm()
            .expect("warmup node");
        assert_eq!(node.max_tokens, Some(1));
        assert_eq!(node.metadata["purpose"], json!("timing_only_warmup"));
        let edges: Vec<(&str, &str)> = warmup
            .graph
            .edges
            .iter()
            .map(|edge| (edge.source.as_str(), edge.target.as_str()))
            .collect();
        assert_eq!(edges, [("START", "warmup_llm"), ("warmup_llm", "END")]);
        // The compiled warmup view survives publication in the shipped arena.
        warmup
            .graph
            .programs
            .validate(prepared.bundle.segments.as_ref())
            .expect("warmup program validates against shipped segments");
        let items = warmup.graph.programs.own_items(node.program).unwrap();
        let [PromptItem::Seg(view)] = items else {
            panic!("warmup program contains exactly one message view");
        };
        let wire = prepared
            .bundle
            .segments
            .bytes(*view)
            .expect("warmup prompt view resolves in the shipped segments");
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(wire).unwrap(),
            json!({"role": "user", "content": "ping"})
        );
    }
    assert!(trajectory.bundle.programs[0].environment.is_some());
}

#[test]
fn warmup_passes_scales_the_timing_warmup_passes() {
    // dataset.graph.warmup_passes (`aiperf eval replay --warmup-passes`)
    // is the per-trace timing-warmup pass count: N passes chain N
    // timing-only requests before the measured trace.
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let raw = serde_json::value::to_raw_value(&json!({
        "type": "file", "format": "agent_recording",
        "path": fixture("codex/linear.jsonl"),
        "sampling": "sequential",
        "graph": graph_with(json!({"source_format": "codex", "warmup_passes": 3})),
    }))
    .expect("raw graph input");
    let prepared = runtime
        .block_on(adapter.load(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(7),
                load_timing: None,
            },
        ))
        .expect("codex import prepares");
    let warmup = prepared.bundle.programs[0]
        .warmup
        .as_ref()
        .expect("timing warmup attached");
    let edges: Vec<(&str, &str)> = warmup
        .graph
        .edges
        .iter()
        .map(|edge| (edge.source.as_str(), edge.target.as_str()))
        .collect();
    assert_eq!(
        edges,
        [
            ("START", "warmup_llm"),
            ("warmup_llm", "warmup_llm_1"),
            ("warmup_llm_1", "warmup_llm_2"),
            ("warmup_llm_2", "END"),
        ]
    );
    for id in ["warmup_llm", "warmup_llm_1", "warmup_llm_2"] {
        let node = warmup.graph.nodes[id].as_llm().expect("warmup pass node");
        assert_eq!(node.max_tokens, Some(1));
        assert_eq!(node.metadata["purpose"], json!("timing_only_warmup"));
    }
}

#[test]
fn warmup_passes_zero_is_refused() {
    // The measurement-boundary warmup cannot be disabled: an authored zero
    // is refused rather than silently weakening the measured wall.
    let adapter = RecordedAgentRunnerGraphInputAdapter;
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let raw = serde_json::value::to_raw_value(&json!({
        "type": "file", "format": "agent_recording",
        "path": fixture("codex/linear.jsonl"),
        "sampling": "sequential",
        "graph": graph_with(json!({"source_format": "codex", "warmup_passes": 0})),
    }))
    .expect("raw graph input");
    let error = runtime
        .block_on(adapter.load(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(7),
                load_timing: None,
            },
        ))
        .expect_err("warmup_passes=0 is refused");
    assert!(
        format!("{error:#}").contains("warmup_passes must be at least 1"),
        "the refusal names the boundary rule: {error:#}"
    );
}
