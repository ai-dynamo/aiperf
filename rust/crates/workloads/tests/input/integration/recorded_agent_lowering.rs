// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public behavior coverage for recorded-agent graph lowering.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::model::graph::driver::ReplayTaskIdentity;
use aiperf_core::model::graph::input::GraphInputWarning;
use aiperf_core::model::graph::model::{ExecutableGraphNode, GraphRecord};
use aiperf_core::model::metrics::Phase;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::PromptItem;
use aiperf_core::segment_store::segment::{ContentKind, ContentMetadata, SegmentStore};
use aiperf_workloads::graph::execution::LocalGraphTraceExecutionBackend;
use aiperf_workloads::graph::materialize::{MaterializedGraphRequest, SegmentItemsMaterializer};
use aiperf_workloads::graph::recorded_agent::{
    BuiltinReplayRequestProfileResolver, RecordedAgentLoweringError, RecordedAgentReplayManifest,
    ReplayRequestProfile, ReplayRequestProfileResolver, ValidatedRecordedAgentCorpus,
    discover_recorded_agent_recording_bytes, lower_recorded_agent_corpus,
};
use aiperf_workloads::graph::reducers::ChanVal;
use aiperf_workloads::graph::sink::{GraphDispatchContext, GraphReply, GraphSink, TraceSubphase};
use anyhow::Result;
use async_trait::async_trait;
use bytes::Bytes;
use serde_json::{Map, Value, json, value::RawValue};
use {
    aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputContext,
    aiperf_workloads::input::graph_input::PreparedRunnerGraphInput,
};

/// Prepare one `agent_recording` dataset through the stock graph-input adapter.
fn prepare_recorded_agent_input(dataset: &Value) -> Result<PreparedRunnerGraphInput> {
    let raw = serde_json::value::to_raw_value(dataset)?;
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(resolver.load(
            &raw,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: None,
                load_timing: None,
            },
        ))
}

struct FixtureProfileResolver {
    execute_tools: bool,
}

impl ReplayRequestProfileResolver for FixtureProfileResolver {
    fn resolve(
        &self,
        task: &ReplayTaskIdentity,
    ) -> Result<ReplayRequestProfile, RecordedAgentLoweringError> {
        let mut additional_body = Map::new();
        if task.adapter == "swebench" {
            additional_body.insert("temperature".into(), json!(0.7));
            additional_body.insert("top_p".into(), json!(0.8));
            additional_body.insert("top_k".into(), json!(20));
            additional_body.insert("min_p".into(), json!(0.0));
            additional_body.insert("parallel_tool_calls".into(), json!(true));
        }
        Ok(ReplayRequestProfile {
            identity: format!("fixture:{}", task.adapter),
            streaming: true,
            fallback_max_tokens: 99,
            execute_tools: self.execute_tools,
            use_recorded_model: true,
            use_recorded_sampling: true,
            is_standard_scenario: task.adapter == "swebench",
            additional_body,
            warning_facts: Vec::new(),
        })
    }
}

#[test]
fn lowerer_keeps_messages_tools_and_trailing_tool_node_in_order() {
    let mut pool = LayeredSegmentBuilder::new();
    let bundle = lower_recorded_agent_corpus(
        &fixture_corpus(),
        &FixtureProfileResolver {
            execute_tools: true,
        },
        &mut pool,
    )
    .expect("valid recording lowers");
    let program = &bundle.programs[0];

    assert_eq!(program.profiling.graph.llm_node_count(), 2);
    assert!(matches!(
        program.profiling.graph.nodes["tool_1"],
        ExecutableGraphNode::Tool(_)
    ));
    assert!(matches!(
        program.profiling.graph.nodes["tool_2"],
        ExecutableGraphNode::Tool(_)
    ));
    let ExecutableGraphNode::Tool(first_tool) = &program.profiling.graph.nodes["tool_1"] else {
        panic!("first tool node must lower as a tool node")
    };
    assert_eq!(first_tool.commands, vec!["pwd"]);
    assert_eq!(first_tool.tool_call_ids, vec!["call_pwd"]);
    let ExecutableGraphNode::Tool(second_tool) = &program.profiling.graph.nodes["tool_2"] else {
        panic!("second tool node must lower as a tool node")
    };
    assert_eq!(second_tool.commands, vec!["git status --short"]);
    assert_eq!(second_tool.tool_call_ids, vec!["call_status"]);
    assert_eq!(
        program
            .profiling
            .graph
            .edges
            .iter()
            .map(|edge| (edge.source.as_str(), edge.target.as_str()))
            .collect::<Vec<_>>(),
        vec![
            ("START", "llm_0"),
            ("llm_0", "tool_1"),
            ("tool_1", "llm_1"),
            ("llm_1", "tool_2"),
            ("tool_2", "END"),
        ]
    );
    // The replacement timing model retains the residual think/harness delay
    // on the tool -> next-model transition: the 9s tool-inclusive recorded
    // gap (call 0 settles at 10.0s, call 1 starts at 19.0s) minus the 100ns
    // recorded tool window inside it. Every other edge carries no pacing.
    for edge in &program.profiling.graph.edges {
        let delay = edge.delay_after_predecessor_us;
        if edge.source == "tool_1" && edge.target == "llm_1" {
            let residual = delay.expect("the tool transition retains its residual think delay");
            assert!(
                (residual - 8_999_999.9).abs() < 1.0,
                "residual think delay is the recorded gap minus the recorded tool window: {residual}"
            );
        } else {
            assert!(
                delay.is_none(),
                "edge {} -> {} carries no pacing delay",
                edge.source,
                edge.target
            );
        }
    }

    let llm0 = program.profiling.graph.nodes["llm_0"]
        .as_llm()
        .expect("first lowered node is an LLM");
    assert_eq!(llm0.max_tokens, Some(5));
    assert_eq!(
        llm0.request
            .as_ref()
            .and_then(|request| request.model.as_deref()),
        Some("recorded-model")
    );
    let seg = segment_handle(
        bundle.segments.as_ref(),
        &program.profiling.graph,
        &program.profiling.graph.nodes["llm_0"],
    )[0];
    let ContentMetadata::Message { .. } = bundle
        .segments
        .required_node(seg)
        .expect("message segment")
        .metadata
    else {
        panic!("recorded message must retain a pre-serialized message")
    };
    let wire_owner = bundle
        .segments
        .shared(bundle.segments.view(seg).expect("message view"))
        .expect("sealed message bytes");
    let wire = &wire_owner;
    assert_eq!(
        wire.as_ref(),
        br#"{ "z" : 0, "role" : "user", "content" : [{ "type" : "text", "text" : "one" }], "extra" : { "b" : 2, "a" : 1 } }"#
    );

    let tools = llm0
        .request
        .as_ref()
        .and_then(|request| request.tools)
        .expect("recorded tools are retained");
    let node = bundle
        .segments
        .required_node(tools)
        .expect("stored raw node");
    let ContentMetadata::Raw = node.metadata else {
        panic!("recorded tools must retain raw bytes")
    };
    let wire_owner = bundle
        .segments
        .shared(bundle.segments.view(tools).expect("raw view"))
        .expect("sealed raw bytes");
    let wire = &wire_owner;
    assert_eq!(
        wire.as_ref(),
        br#"[ { "type" : "function", "function" : { "name" : "bash", "parameters" : { "z" : 1, "a" : 2 } } } ]"#
    );

    let request_fields = llm0
        .request
        .as_ref()
        .and_then(|request| request.additional_body)
        .expect("SWE-Bench profile fields are retained");
    let node = bundle
        .segments
        .required_node(request_fields)
        .expect("stored raw node");
    let ContentMetadata::Raw = node.metadata else {
        panic!("profile fields must retain raw bytes")
    };
    let wire_owner = bundle
        .segments
        .shared(bundle.segments.view(request_fields).expect("raw view"))
        .expect("sealed raw bytes");
    let wire = &wire_owner;
    assert_eq!(
        serde_json::from_slice::<Value>(wire).expect("profile JSON"),
        json!({
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "parallel_tool_calls": true,
        })
    );
    assert_eq!(
        program.profiling.graph.nodes["llm_1"]
            .as_llm()
            .expect("second lowered node is an LLM")
            .max_tokens,
        Some(99),
        "zero recorded completion usage uses the resolved fallback cap"
    );
}

#[test]
fn lowerer_retains_exact_recorded_assistant_response_wire() {
    let response = br#"{ "role" : "assistant", "content" : "recorded", "extra" : { "response" : { "usage" : { "completion_tokens" : 5 } } } }"#;
    let mut corpus = fixture_corpus();
    corpus.traces[0].recording.events[0].response_message = Some(raw(std::str::from_utf8(
        response,
    )
    .expect("fixture response is UTF-8")));
    let mut pool = LayeredSegmentBuilder::new();
    let bundle = lower_recorded_agent_corpus(
        &corpus,
        &FixtureProfileResolver {
            execute_tools: true,
        },
        &mut pool,
    )
    .expect("valid recording lowers");

    let response_handle = bundle.programs[0].profiling.graph.nodes["llm_0"]
        .as_llm()
        .expect("LLM node")
        .recorded_assistant_response
        .expect("recorded assistant response handle");
    let node = bundle
        .segments
        .required_node(response_handle)
        .expect("stored raw node");
    let ContentMetadata::Raw = node.metadata else {
        panic!("recorded assistant response must retain raw bytes")
    };
    let wire_owner = bundle
        .segments
        .shared(bundle.segments.view(response_handle).expect("raw view"))
        .expect("sealed raw bytes");
    let wire = &wire_owner;
    assert_eq!(wire.as_ref(), response);
}

struct ReplayAuthoritySink {
    requests: RefCell<Vec<(String, Bytes)>>,
    commands: RefCell<Vec<String>>,
}

#[async_trait(?Send)]
impl GraphSink<OpenAiChatMessage> for ReplayAuthoritySink {
    async fn dispatch(
        &self,
        _node_id: &str,
        _prompt: aiperf_workloads::graph::materialize::GraphPrompt,
        _max_tokens: Option<usize>,
        _on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        anyhow::bail!("typed recorded requests must use dispatch_request")
    }

    async fn dispatch_request(
        &self,
        node_id: &str,
        request: MaterializedGraphRequest,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        self.requests
            .borrow_mut()
            .push((node_id.to_owned(), request.prompt.message_array()?));
        on_first_token();
        Ok(GraphReply::from_text(format!(
            "live response for {node_id} must be discarded"
        )))
    }

    async fn dispatch_tool_node(
        &self,
        _node_id: &str,
        node: &aiperf_core::model::graph::model::ToolNode,
        _context: &GraphDispatchContext,
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        self.commands.borrow_mut().extend(node.commands.clone());
        Ok(GraphReply::from_text(
            "fresh tool observation must not reach the next request".into(),
        ))
    }
}

#[test]
fn recorded_replay_discards_live_payload_and_keeps_next_request_authored() {
    let mut corpus = fixture_corpus();
    corpus.traces[0].recording.events[0].response_message = Some(raw(
        r#"{"content":"recorded first response","extra":{"response":{"usage":{"completion_tokens":5}}}}"#,
    ));
    let mut pool = LayeredSegmentBuilder::new();
    let bundle = lower_recorded_agent_corpus(
        &corpus,
        &FixtureProfileResolver {
            execute_tools: true,
        },
        &mut pool,
    )
    .expect("recording lowers");
    let plan = bundle.programs[0].profiling.clone();
    let materializer = Rc::new(SegmentItemsMaterializer::new(bundle.segments));
    let sink = Rc::new(ReplayAuthoritySink {
        requests: RefCell::new(Vec::new()),
        commands: RefCell::new(Vec::new()),
    });
    let clock = Rc::new(SimClock::new());
    let backend = LocalGraphTraceExecutionBackend::new(clock.clone(), materializer, sink.clone());

    // The lowered plan retains residual think-time pacing on its tool
    // transitions: only the sim clock's idle pump resolves those virtual
    // sleeps — a bare LocalSet parks forever on the first gated edge.
    let result = RefCell::new(None);
    let outcome = clock.drive(Box::pin(async {
        *result.borrow_mut() = Some(
            backend
                .execute_static_trace_result(plan, Phase::Profiling, TraceSubphase::Profiling, None)
                .await,
        );
    }));
    assert!(
        !outcome.deadlocked,
        "residual think-time pacing must resolve under the sim pump"
    );
    let result = result
        .borrow_mut()
        .take()
        .expect("the driven body ran to completion")
        .expect("recorded graph executes");

    let requests = sink.requests.borrow();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].0, "llm_0");
    assert_eq!(requests[1].0, "llm_1");
    assert_eq!(
        requests[1].1,
        Bytes::from_static(br#"[{"role":"user","content":"two"}]"#),
        "the next request remains the recorded provider request"
    );
    assert!(
        requests.iter().map(|(_, messages)| messages).all(|wire| {
            !wire
                .as_ref()
                .windows(b"live response".len())
                .any(|window| window == b"live response")
                && !wire
                    .as_ref()
                    .windows(b"fresh tool observation".len())
                    .any(|window| window == b"fresh tool observation")
        }),
        "live response and fresh tool evidence cannot contaminate recorded provider requests"
    );
    assert_eq!(
        sink.commands.borrow().as_slice(),
        ["pwd", "git status --short"]
    );
    let ChanVal::EncodedMessages { value, .. } = &result.channels["llm_output_1"] else {
        panic!("recorded successor must publish as a messages channel")
    };
    let values = value.as_array().expect("messages channel JSON array");
    assert_eq!(values[0]["role"], "assistant");
    assert_eq!(values[0]["content"], "recorded first response");
    assert_ne!(
        values[0]["content"],
        "live response for llm_0 must be discarded"
    );
}

#[test]
fn lowerer_uses_relative_model_gap_when_tools_are_disabled() {
    let mut pool = LayeredSegmentBuilder::new();
    let bundle = lower_recorded_agent_corpus(
        &fixture_corpus(),
        &FixtureProfileResolver {
            execute_tools: false,
        },
        &mut pool,
    )
    .expect("valid recording lowers");
    let graph = &bundle.programs[0].profiling.graph;

    assert_eq!(graph.total_node_count(), 2);
    let edge = graph
        .edges
        .iter()
        .find(|edge| edge.source == "llm_0" && edge.target == "llm_1")
        .expect("LLM dependency edge");
    assert_eq!(edge.delay_after_predecessor_us, Some(9_000_000.0));
}

#[test]
fn lowerer_materializes_manifest_extra_body_without_reserializing() {
    let expected = br#"{ "z" : { "second" : 2, "first" : 1 }, "alpha" : [ 3, 2, 1 ] }"#;
    let mut corpus = fixture_corpus();
    corpus.traces[0].identity = Some(ReplayTaskIdentity {
        adapter: "pinchbench".into(),
        family: "fixture".into(),
        task_id: "fixture-task".into(),
        primary_role: None,
    });
    corpus.manifest = Some(manifest_with_extra(
        std::str::from_utf8(expected).expect("fixture is UTF-8"),
    ));
    let resolver = BuiltinReplayRequestProfileResolver::new(true, 99, false, false, false, false)
        .expect("positive fallback cap");
    let mut pool = LayeredSegmentBuilder::new();

    let bundle = lower_recorded_agent_corpus(&corpus, &resolver, &mut pool)
        .expect("manifest recording lowers");
    let additional_body = bundle.programs[0].profiling.graph.nodes["llm_0"]
        .as_llm()
        .and_then(|node| node.request.as_ref())
        .and_then(|request| request.additional_body)
        .expect("manifest body is retained");
    let node = bundle
        .segments
        .required_node(additional_body)
        .expect("stored raw node");
    let ContentMetadata::Raw = node.metadata else {
        panic!("additional body must retain raw JSON")
    };
    let wire_owner = bundle
        .segments
        .shared(bundle.segments.view(additional_body).expect("raw view"))
        .expect("sealed raw bytes");
    let wire = &wire_owner;

    assert_eq!(wire.as_ref(), expected);
}

#[test]
fn lowerer_merges_profile_fields_without_normalizing_manifest_extra_body() {
    let extra = br#"{ "top_p" : 0.42, "custom" : { "second" : 2, "first" : 1 } }"#;
    let expected = br#"{"temperature":0.7,"top_k":20,"min_p":0,"repeat_penalty":1.05,"parallel_tool_calls":true, "top_p" : 0.42, "custom" : { "second" : 2, "first" : 1 } }"#;
    let mut corpus = fixture_corpus();
    corpus.manifest = Some(manifest_with_extra(
        std::str::from_utf8(extra).expect("fixture is UTF-8"),
    ));
    let resolver = BuiltinReplayRequestProfileResolver::new(true, 99, false, false, false, true)
        .expect("positive fallback cap");
    let mut pool = LayeredSegmentBuilder::new();

    let bundle = lower_recorded_agent_corpus(&corpus, &resolver, &mut pool)
        .expect("manifest recording lowers");
    let additional_body = bundle.programs[0].profiling.graph.nodes["llm_0"]
        .as_llm()
        .and_then(|node| node.request.as_ref())
        .and_then(|request| request.additional_body)
        .expect("merged body is retained");
    let node = bundle
        .segments
        .required_node(additional_body)
        .expect("stored raw node");
    let ContentMetadata::Raw = node.metadata else {
        panic!("additional body must retain raw JSON")
    };
    let wire_owner = bundle
        .segments
        .shared(bundle.segments.view(additional_body).expect("raw view"))
        .expect("sealed raw bytes");
    let wire = &wire_owner;

    assert_eq!(wire.as_ref(), expected);
}

#[test]
fn lowerer_reuses_a_shared_message_prefix_handle() {
    let mut corpus = fixture_corpus();
    corpus.traces[0].recording.events[0]
        .provider_request
        .as_mut()
        .expect("first model request")
        .messages = Some(vec![
        raw(r#"{ "role" : "system", "content" : "shared" }"#),
        raw(r#"{"role":"user","content":"first"}"#),
    ]);
    corpus.traces[0].recording.events[2]
        .provider_request
        .as_mut()
        .expect("second model request")
        .messages = Some(vec![
        raw(r#"{ "role" : "system", "content" : "shared" }"#),
        raw(r#"{"role":"user","content":"second"}"#),
    ]);
    let mut pool = LayeredSegmentBuilder::new();
    let bundle = lower_recorded_agent_corpus(
        &corpus,
        &FixtureProfileResolver {
            execute_tools: false,
        },
        &mut pool,
    )
    .expect("valid recording lowers");
    let first = segment_handle(
        bundle.segments.as_ref(),
        &bundle.programs[0].profiling.graph,
        &bundle.programs[0].profiling.graph.nodes["llm_0"],
    );
    let second = segment_handle(
        bundle.segments.as_ref(),
        &bundle.programs[0].profiling.graph,
        &bundle.programs[0].profiling.graph.nodes["llm_1"],
    );

    assert_eq!(first[0], second[0]);
    let graph = &bundle.programs[0].profiling.graph;
    let first_program = graph.nodes["llm_0"].as_llm().unwrap().program;
    let second_program = graph.nodes["llm_1"].as_llm().unwrap().program;
    let prefix = graph
        .programs
        .node(first_program)
        .unwrap()
        .prefix
        .expect("shared system prefix");
    assert_eq!(
        graph.programs.node(second_program).unwrap().prefix,
        Some(prefix)
    );
    assert_eq!(
        graph.programs.own_items(prefix).unwrap(),
        &[PromptItem::Seg(bundle.segments.view(first[0]).unwrap())]
    );
    for (handles, expected) in [
        (&first, br#"{"role":"user","content":"first"}"#.as_slice()),
        (&second, br#"{"role":"user","content":"second"}"#.as_slice()),
    ] {
        assert_eq!(
            bundle
                .segments
                .bytes(bundle.segments.view(handles[0]).unwrap())
                .unwrap(),
            br#"{ "role" : "system", "content" : "shared" }"#
        );
        assert_eq!(
            bundle
                .segments
                .bytes(bundle.segments.view(handles[1]).unwrap())
                .unwrap(),
            expected
        );
    }
}

#[test]
fn pinchbench_has_no_inferred_profile_body() {
    let mut corpus = fixture_corpus();
    corpus.traces[0].identity = Some(ReplayTaskIdentity {
        adapter: "pinchbench".into(),
        family: "fixture".into(),
        task_id: "fixture-task".into(),
        primary_role: None,
    });
    let resolver = BuiltinReplayRequestProfileResolver::new(true, 99, false, false, false, false)
        .expect("positive fallback cap");
    let mut pool = LayeredSegmentBuilder::new();

    let bundle = lower_recorded_agent_corpus(&corpus, &resolver, &mut pool)
        .expect("PinchBench recording lowers");

    assert!(
        bundle.programs[0].profiling.graph.nodes["llm_0"]
            .as_llm()
            .and_then(|node| node.request.as_ref())
            .is_some_and(|request| request.additional_body.is_none())
    );
}

#[test]
fn lowerer_returns_one_deterministic_unknown_adapter_warning_fact() {
    let mut corpus = fixture_corpus();
    let unknown = ReplayTaskIdentity {
        adapter: "unrecognized-adapter".into(),
        family: "fixture".into(),
        task_id: "first-task".into(),
        primary_role: None,
    };
    corpus.traces[0].identity = Some(unknown.clone());
    let mut second = corpus.traces[0].clone();
    second.trace_id = "second-trace".into();
    second.identity = Some(ReplayTaskIdentity {
        task_id: "second-task".into(),
        ..unknown
    });
    corpus.traces.push(second);
    let resolver = BuiltinReplayRequestProfileResolver::new(true, 99, false, false, false, false)
        .expect("positive fallback cap");
    let mut pool = LayeredSegmentBuilder::new();

    let bundle = lower_recorded_agent_corpus(&corpus, &resolver, &mut pool)
        .expect("unknown-family recordings still lower");

    assert_eq!(
        bundle.metadata.warning_facts,
        vec![GraphInputWarning::new(
            "agent_recording_unknown_adapter",
            BTreeMap::from([("adapter".into(), "unrecognized-adapter".into())]),
        )]
    );
}

#[test]
fn builtin_profile_applies_runner_sampling_and_optional_recorded_overrides() {
    let mut pool = LayeredSegmentBuilder::new();
    let resolver = BuiltinReplayRequestProfileResolver::new(true, 99, false, true, true, false)
        .expect("positive fallback cap");
    let bundle = lower_recorded_agent_corpus(&fixture_corpus(), &resolver, &mut pool)
        .expect("valid recording lowers");
    let llm = bundle.programs[0].profiling.graph.nodes["llm_0"]
        .as_llm()
        .expect("LLM node");
    let request = llm.request.as_ref().expect("typed request fields");
    let fields = request.additional_body.expect("SWE-Bench profile fields");
    let node = bundle
        .segments
        .required_node(fields)
        .expect("stored raw node");
    let ContentMetadata::Raw = node.metadata else {
        panic!("request fields must remain raw bytes")
    };
    let wire_owner = bundle
        .segments
        .shared(bundle.segments.view(fields).expect("raw view"))
        .expect("sealed raw bytes");
    let wire = &wire_owner;
    assert_eq!(
        serde_json::from_slice::<Value>(wire).expect("profile JSON"),
        json!({
            "temperature": 0.1,
            "top_p": 0.2,
            "top_k": 20,
            "min_p": 0,
            "repeat_penalty": 1.05,
            "parallel_tool_calls": true,
        })
    );
    assert_eq!(request.model.as_deref(), Some("recorded-model"));

    let standard = BuiltinReplayRequestProfileResolver::new(true, 99, false, true, true, true)
        .expect("positive fallback cap");
    let standard_bundle = lower_recorded_agent_corpus(&fixture_corpus(), &standard, &mut pool)
        .expect("valid standard scenario lowers");
    let standard_llm = standard_bundle.programs[0].profiling.graph.nodes["llm_0"]
        .as_llm()
        .expect("LLM node");
    let standard_fields = standard_llm
        .request
        .as_ref()
        .and_then(|request| request.additional_body)
        .expect("SWE-Bench profile fields");
    let node = standard_bundle
        .segments
        .required_node(standard_fields)
        .expect("stored raw node");
    let ContentMetadata::Raw = node.metadata else {
        panic!("request fields must remain raw bytes")
    };
    let wire_owner = standard_bundle
        .segments
        .shared(
            standard_bundle
                .segments
                .view(standard_fields)
                .expect("raw view"),
        )
        .expect("sealed raw bytes");
    let wire = &wire_owner;
    assert_eq!(
        serde_json::from_slice::<Value>(wire).expect("profile JSON"),
        json!({
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0,
            "repeat_penalty": 1.05,
            "parallel_tool_calls": true,
        })
    );
}

fn fixture_corpus() -> ValidatedRecordedAgentCorpus {
    let identity = ReplayTaskIdentity {
        adapter: "swebench".into(),
        family: "fixture".into(),
        task_id: "fixture-task".into(),
        primary_role: None,
    };
    let source = br#"{
        "format":"mini-swe-agent-recording-1.0",
        "metadata":{"instance_id":"fixture-trace"},
        "events":[
            {
                "id":1,"type":"model_call","timestamp":10.0,"duration_ns":2000000000,
                "provider_request":{
                    "messages":[{ "z" : 0, "role" : "user", "content" : [{ "type" : "text", "text" : "one" }], "extra" : { "b" : 2, "a" : 1 } }],
                    "tools":[ { "type" : "function", "function" : { "name" : "bash", "parameters" : { "z" : 1, "a" : 2 } } } ],
                    "model":"recorded-model","temperature":0.1,"top_p":0.2,"max_tokens":123
                },
                "response_message":{
                    "role":"assistant","content":"fixture",
                    "tool_calls":[{"id":"call_pwd","type":"function","function":{"name":"bash","arguments":"{\"command\":\"pwd\"}"}}],
                    "extra":{"actions":[{"command":"pwd","tool_call_id":"call_pwd"}],"response":{"usage":{"completion_tokens":5}}}
                }
            },
            {
                "id":2,"type":"tool_call","timestamp":11.0,"duration_ns":100,
                "action":{"command":"pwd","tool_call_id":"call_pwd"}
            },
            {
                "id":3,"type":"model_call","timestamp":20.0,"duration_ns":1000000000,
                "provider_request":{
                    "messages":[{"role":"user","content":"two"}],
                    "model":"recorded-model","temperature":0.1,"top_p":0.2,"max_tokens":123
                },
                "response_message":{
                    "role":"assistant","content":"fixture",
                    "tool_calls":[{"id":"call_status","type":"function","function":{"name":"bash","arguments":"{\"command\":\"git status --short\"}"}}],
                    "extra":{"actions":[{"command":"git status --short","tool_call_id":"call_status"}],"response":{"usage":{"completion_tokens":0}}}
                }
            },
            {
                "id":4,"type":"tool_call","timestamp":21.0,"duration_ns":100,
                "action":{"command":"git status --short","tool_call_id":"call_status"}
            }
        ]
    }"#;
    let mut corpus =
        discover_recorded_agent_recording_bytes(PathBuf::from("fixture.json"), source.to_vec())
            .expect("fixture recording validates through the public discovery boundary");
    corpus.traces[0].identity = Some(identity);
    corpus
}

fn segment_handle(
    store: &dyn SegmentStore,
    graph: &GraphRecord,
    node: &ExecutableGraphNode,
) -> Vec<Handle> {
    let mut current = Some(node.as_llm().expect("LLM node").program);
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
                    _ => panic!("recorded message must be a direct segment"),
                })
        })
        .collect()
}

fn manifest_with_extra(extra_request_body: &str) -> RecordedAgentReplayManifest {
    serde_json::from_str(&format!(
        r#"{{
            "name":"fixture", "mode":"replay",
            "defaults":{{
                "config":"mixed", "step_limit":1, "cost_limit":0.0,
                "environment_class":"mixed", "docker_network":"none", "per_inference_timeout":1.0,
                "fallback_max_output_tokens":99, "temperature":0.7, "top_p":0.8, "top_k":20,
                "min_p":0.0, "stream_for_timing":true, "raw_openai_stream_for_replay_timing":true,
                "replay_max_tokens_from_recording":true, "replay_max_tokens_margin":0,
                "extra_request_body":{extra_request_body}, "cross_run_cache_isolation":true,
                "warmup":true, "measurement_scope":"agent_run_only"
            }},
            "aggregate":{{
                "total_isl":0, "isl_delta":0, "peak_isl":0, "total_osl":0,
                "model_calls":0, "tool_calls":0, "tool_duration_ms":0.0,
                "max_tool_call_duration_ms":0.0, "timed_out_tool_calls":0
            }},
            "tasks":[], "attribution":{{}}
        }}"#
    ))
    .expect("valid manifest fixture")
}

fn raw(value: &str) -> Box<RawValue> {
    serde_json::from_str(value).expect("fixture JSON")
}

#[test]
fn hermes_lowers_to_request_only_graph_traces_without_tool_controls() {
    let temporary = tempfile::tempdir().expect("temporary Hermès source root");
    let source = temporary.path().join("trace.json");
    std::fs::write(
        &source,
        serde_json::to_vec(&hermes_trace()).expect("Hermès fixture serializes"),
    )
    .expect("Hermès fixture writes");
    let dataset = json!({
        "type": "file",
        "format": "agent_recording",
        "path": source,
        "sampling": "sequential",
        "options": {},
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "hermes"}
    });

    let prepared = prepare_recorded_agent_input(&dataset).expect("Hermès input lowers to graph");
    let bundle = &prepared.bundle;
    assert!(bundle.is_request_replay());
    assert!(
        bundle
            .programs
            .iter()
            .all(|program| program.environment.is_none())
    );
    let program = bundle
        .programs
        .first()
        .expect("one request-only trace per call");
    let Some(ExecutableGraphNode::Llm(node)) = program.profiling.graph.nodes.get("llm_0") else {
        panic!("request-only trace lacks its model call");
    };
    // Recorded tool schemas stay provenance only; nothing selects or sends them.
    assert!(
        !node.metadata[aiperf_core::model::graph::input::REQUEST_REPLAY_NODE_METADATA]["source"]["source"]
            ["tools"]
            .as_array()
            .expect("recorded tools are provenance")
            .is_empty()
    );
    let request = node.request.as_ref().expect("request-only node request");
    assert!(request.tools.is_none());
    assert!(request.additional_body.is_none());
    assert_eq!(
        node.metadata[aiperf_core::model::graph::input::REQUEST_REPLAY_NODE_METADATA]["messages"],
        json!([
            {"role": "system", "content": "sanitized system"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_recorded",
                    "type": "function",
                    "function": {"name": "unused", "arguments": "{}"}
                }]
            },
            {
                "role": "tool",
                "tool_call_id": "call_recorded",
                "content": "recorded observation"
            }
        ])
    );
}

#[test]
fn request_only_sources_reject_graph_and_import_options_before_source_access() {
    for source_format in ["hermes", "exo_hermes_sanity_checks"] {
        for (field, value) in [
            ("execute_tools", json!(true)),
            ("tool_image", json!("tool:latest")),
            ("pinch_image", json!("pinch:latest")),
            ("command_timeout_seconds", json!(5.0)),
            ("container_stop_timeout_seconds", json!(6.0)),
            ("session_close_grace_seconds", json!(2.0)),
            ("include_subagents", json!(true)),
        ] {
            let dataset = json!({
                "type": "file",
                "format": "agent_recording",
                "path": "/source/must/not/be/opened.json",
                "sampling": "sequential",
                "options": {},
                "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": source_format, field: value}
            });
            let error = format!(
                "{:#}",
                prepare_recorded_agent_input(&dataset)
                    .expect_err("request-only option must be rejected")
            );
            assert!(
                error.contains(field),
                "unexpected error for {field}: {error}"
            );
        }
        for (field, value) in [
            ("execute_tools", json!(true)),
            ("standard_scenario", json!(true)),
        ] {
            let dataset = json!({
                "type": "file",
                "format": "agent_recording",
                "path": "/source/must/not/be/opened.json",
                "sampling": "sequential",
                "options": {},
                "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": source_format},
                field: value
            });
            let error = format!(
                "{:#}",
                prepare_recorded_agent_input(&dataset)
                    .expect_err("top-level request-only option must be rejected")
            );
            assert!(
                error.contains(field),
                "unexpected error for {field}: {error}"
            );
        }
    }
}

#[test]
fn exo_selection_succeeds_and_explicit_formats_reject_mismatched_sources() {
    let temporary = tempfile::tempdir().expect("temporary EXO source root");
    let recording = temporary.path().join("recording.json");
    let manifest = temporary.path().join("manifest.json");
    std::fs::write(
        &recording,
        serde_json::to_vec(&exo_recording()).expect("EXO recording serializes"),
    )
    .expect("EXO recording writes");
    std::fs::write(
        &manifest,
        serde_json::to_vec(&exo_manifest("recording.json")).expect("EXO manifest serializes"),
    )
    .expect("EXO manifest writes");

    let exo_dataset = rooted_request_only_dataset(
        temporary.path(),
        "manifest.json",
        "exo_hermes_sanity_checks",
    );
    let prepared = prepare_recorded_agent_input(&exo_dataset).expect("EXO manifest lowers");
    assert!(prepared.bundle.is_request_replay());
    assert_eq!(prepared.bundle.programs.len(), 1);
    let Some(ExecutableGraphNode::Llm(node)) = prepared.bundle.programs[0]
        .profiling
        .graph
        .nodes
        .get("llm_0")
    else {
        panic!("EXO request-only trace lacks its model call");
    };
    assert!(
        node.metadata[aiperf_core::model::graph::input::REQUEST_REPLAY_NODE_METADATA]["source"]["corpus"]
            ["exo_manifest_digest"]
            .is_string()
    );

    let hermes_error = format!(
        "{:#}",
        prepare_recorded_agent_input(&rooted_request_only_dataset(
            temporary.path(),
            "manifest.json",
            "hermes",
        ))
        .expect_err("Hermès selection must reject an EXO manifest")
    );
    assert!(hermes_error.contains("rejects EXO"), "{hermes_error}");

    let direct = temporary.path().join("trace.json");
    std::fs::write(
        &direct,
        serde_json::to_vec(&hermes_trace()).expect("Hermès fixture serializes"),
    )
    .expect("Hermès fixture writes");
    let exo_error = format!(
        "{:#}",
        prepare_recorded_agent_input(&request_only_dataset(&direct, "exo_hermes_sanity_checks"))
            .expect_err("EXO selection must reject a direct Hermès trace")
    );
    assert!(exo_error.contains("requires an EXO"), "{exo_error}");
}

fn request_only_dataset(path: &std::path::Path, source_format: &str) -> Value {
    json!({
        "type": "file",
        "format": "agent_recording",
        "path": path,
        "sampling": "sequential",
        "options": {},
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": source_format}
    })
}

fn rooted_request_only_dataset(
    replay_root: &std::path::Path,
    path: &str,
    source_format: &str,
) -> Value {
    json!({
        "type": "file",
        "format": "agent_recording",
        "path": path,
        "sampling": "sequential",
        "options": {},
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0,
            "source_format": source_format,
            "replay_root": replay_root
        }
    })
}

fn hermes_trace() -> Value {
    json!({
        "config": "sanitized-config",
        "model": "sanitized-model",
        "hardware": "sanitized-hardware",
        "engine": "sanitized-engine",
        "harness": "sanitized-harness",
        "task_id": "sanitized-task",
        "trial": 1,
        "tools": [{"type": "function", "function": {"name": "unused"}}],
        "turns": [{
            "prompt_tokens": 3,
            "uncached_prompt_tokens": 3,
            "completion_tokens": 4,
            "input_messages": [
                {"role": "system", "content": "sanitized system"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_recorded",
                        "type": "function",
                        "function": {"name": "unused", "arguments": "{}"}
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_recorded",
                    "content": "recorded observation"
                }
            ],
            "output_message": {"role": "assistant", "content": "continuation"},
            "prefill_s": 0.125,
            "decode_s": 0.25
        }],
        "totals": {
            "prompt_tokens_peak": 3,
            "uncached_prompt_tokens": 3,
            "completion_tokens": 4,
            "prefill_s": 0.125,
            "decode_s": 0.25,
            "total_s": 0.375
        }
    })
}

fn exo_recording() -> Value {
    let tools = json!([{"type": "function", "function": {"name": "unused"}}]);
    let request_messages = json!([{"role": "system", "content": "sanitized system"}]);
    json!({
        "format": "mini-swe-agent-recording-1.0",
        "mini_version": "sanitized-version",
        "task": "sanitized task",
        "metadata": {
            "instance_id": "sanitized-harness:sanitized-task:trial-1",
            "model_name": "sanitized-model",
            "benchmark": "EXO-hermes-sanity-checks",
            "source": {
                "project": "EXO",
                "format": "hermes-v2026.5.16-trace",
                "path": "source.json",
                "config": "sanitized-config",
                "hardware": "sanitized-hardware",
                "engine": "sanitized-engine",
                "speculative": null,
                "harness": "sanitized-harness",
                "task_id": "sanitized-task",
                "trial": 1,
                "score": null,
                "totals": {
                    "prompt_tokens_peak": 3,
                    "uncached_prompt_tokens": 3,
                    "completion_tokens": 4,
                    "prefill_s": 0.125,
                    "decode_s": 0.25,
                    "total_s": 0.375
                }
            },
            "conversion": {
                "suite": "EXO Hermes Sanity Checks",
                "mode": "inference_only",
                "history_reconstruction": "concatenated Hermes input_messages deltas",
                "recorded_tools_in_provider_request": true,
                "tool_execution_events": 0,
                "absolute_timestamps_available": false,
                "sampling_parameters_available": false
            },
            "tools": tools
        },
        "summary": {
            "started_at": 0.0,
            "finished_at": 0.375,
            "total_duration_ns": 375000000,
            "total_duration_ms": 375.0,
            "model_calls": 1,
            "tool_calls": 0,
            "model_duration_ns": 375000000,
            "model_duration_ms": 375.0,
            "tool_duration_ns": 0,
            "tool_duration_ms": 0.0,
            "model_time_fraction": 1.0,
            "tool_time_fraction": 0.0
        },
        "events": [{
            "id": 0,
            "type": "model_call",
            "timestamp": 0.0,
            "step": 0,
            "duration_ns": 375000000,
            "duration_ms": 375.0,
            "request_messages": request_messages,
            "provider_request": {
                "model": "sanitized-model",
                "messages": request_messages,
                "stream": true,
                "tools": tools,
                "tool_choice": "auto"
            },
            "response_message": {
                "role": "assistant",
                "content": "sanitized response",
                "extra": {
                    "actions": [],
                    "cost": 0.0,
                    "response": {"usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7
                    }},
                    "timing": {
                        "source": "EXO-hermes-sanity-checks",
                        "ttft_duration_ms": 125.0,
                        "generation_duration_ms": 250.0,
                        "stream_total_duration_ms": 375.0,
                        "recorded_prompt_tokens": 3,
                        "recorded_uncached_prompt_tokens": 3,
                        "recorded_completion_tokens": 4,
                        "streamed": true
                    }
                }
            },
            "actions": [],
            "cost": 0.0
        }],
        "trajectory": {"messages": [
            {"role": "system", "content": "sanitized system"},
            {"role": "assistant", "content": "sanitized response"}
        ]}
    })
}

fn exo_manifest(recording: &str) -> Value {
    json!({
        "format": "EXO-hermes-sanity-checks-conversion-1.0",
        "source": "sanitized-source",
        "output_compression": "none",
        "scanned": 1,
        "converted": 1,
        "filters": {
            "config": null,
            "harness": null,
            "task_id": null,
            "trial": null,
            "limit": null
        },
        "recordings": [{
            "recording": recording,
            "source": "source.json",
            "config": "sanitized-config",
            "hardware": "sanitized-hardware",
            "engine": "sanitized-engine",
            "speculative": null,
            "harness": "sanitized-harness",
            "task_id": "sanitized-task",
            "trial": 1,
            "score": null,
            "model_calls": 1,
            "prompt_tokens_peak": 3,
            "completion_tokens": 4,
            "recorded_total_s": 0.375
        }]
    })
}
