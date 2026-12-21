// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration-owned native graph report fixtures and authored worker defaults.

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::model::graph::model::{
    ChannelSpec, ExecutableGraphNode, GraphRecord, GraphTracePlan, GraphTraceProgram, LlmNode,
    StaticEdge, TraceRecord,
};
use aiperf_core::model::metrics::{MetricsConfig, Phase};
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::{
    LayeredSegmentBuilder, SegmentStore,
    program::{ProgramBuilder, PromptItem},
};
use aiperf_engine::graph::execution::integration_support::GraphWorkerProbeParts;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::graph::materialize::SegmentItemsMaterializer;
use aiperf_workloads::graph::replay::ReplayRunIdentity;
use aiperf_workloads::graph::tools::StaticGraphTraceProgramDriverFactory;
use anyhow::Result;
use axum::{Router, http::header, response::IntoResponse, routing::post};
use bytes::Bytes;
use {
    aiperf_engine::graph::execution::GraphEndpointRuntime,
    aiperf_workloads::graph::events::GraphExecutionEvent,
    aiperf_workloads::graph::events::GraphExecutionEventSink,
};

/// Original empty-worker fixture values paired with the supplied native owners.
pub(super) fn worker_parts(
    clock: Rc<dyn Clock>,
    endpoint_runtime: Rc<dyn GraphEndpointRuntime>,
    segments: Arc<dyn SegmentStore>,
    origin: i64,
    events: Arc<dyn GraphExecutionEventSink>,
) -> GraphWorkerProbeParts {
    let observer = Rc::new(NativeMetricsObserver::new(
        clock.clone(),
        origin,
        MetricsConfig::default(),
    ));
    GraphWorkerProbeParts {
        clock,
        endpoint_runtime,
        materializer: Rc::new(SegmentItemsMaterializer::new(segments.clone())),
        segments,
        replay_run_identity: Some(ReplayRunIdentity::mint(RngRoot::new(Some(1)), "test-run")),
        observer: observer.clone(),
        request_observer: observer,
        idle_observer: None,
        phase: Phase::Profiling,
        worker_id: 7,
        model: "test-model".into(),
        default_max_tokens: 1,
        // The hand-built worker probe is never the public authored route, so it
        // leaves default output-token binding off.
        bind_default_output_tokens: false,
        run_origin_ns: origin,
        raw_enabled: false,
        events,
        node_policy: None,
        on_failure: OnFailure::Abort,
        cache_bust: None,
        ignore_trace_delays: false,
        absolute_start_offsets: false,
        recorded_schedule: aiperf_workloads::graph::executor::RecordedSchedule::Off,
        phase_replay_timers: None,
        trace_idle_gap_cap_seconds: None,
        trace_driver: Arc::new(StaticGraphTraceProgramDriverFactory),
        prefill_slots: None,
        playback_output: None,
        context_overflow_substrings: Arc::from(Vec::<String>::new()),
    }
}

pub(super) struct DiscardGraphExecutionEvents;

impl GraphExecutionEventSink for DiscardGraphExecutionEvents {
    fn emit(&self, _event: GraphExecutionEvent) -> Result<(), TraceError> {
        Ok(())
    }
}

pub(super) struct HeldGraphReportCounts {
    pub(super) released: Mutex<bool>,
    pub(super) changed: std::sync::Condvar,
    pub(super) entered: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}

pub(super) struct ReleaseGraphReportCounts(pub(super) Arc<HeldGraphReportCounts>);

impl Drop for ReleaseGraphReportCounts {
    fn drop(&mut self) {
        *self.0.released.lock().unwrap() = true;
        self.0.changed.notify_all();
    }
}

impl aiperf_core::model::exchange::TextTokenizer for HeldGraphReportCounts {
    fn name(&self) -> &str {
        "held-graph-report-counts"
    }

    fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
        if text == "ab" {
            if let Some(entered) = self.entered.lock().unwrap().take() {
                let _ = entered.send(());
            }
            let mut released = self.released.lock().unwrap();
            while !*released {
                released = self.changed.wait(released).unwrap();
            }
        }
        Ok(text.bytes().map(u32::from).collect())
    }
    fn decode(&self, ids: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
        Ok(ids.iter().filter_map(|id| char::from_u32(*id)).collect())
    }
    fn bos_token_id(&self) -> Option<u32> {
        None
    }
    fn eos_token_id(&self) -> Option<u32> {
        None
    }
}

pub(super) fn empty_node() -> LlmNode {
    LlmNode {
        output: "out".into(),
        streaming: true,
        inputs: Vec::new(),
        min_start_delay_us: None,
        max_tokens: None,
        program: Default::default(),
        request: None,
        recorded_assistant_response: None,
        current_turn_messages: None,
        metadata: BTreeMap::new(),
    }
}

pub(super) fn two_node_program(
    trace_id: &str,
    required_trial: bool,
) -> (GraphTraceProgram, Arc<dyn SegmentStore>) {
    let mut pool = LayeredSegmentBuilder::new();
    let user = pool
        .intern_raw(Bytes::from_static(
            br#"{"role":"user","content":"boundary"}"#,
        ))
        .unwrap();
    let mut programs = ProgramBuilder::new();
    let prompt = programs
        .node(
            None,
            &[PromptItem::Seg(pool.view(user).unwrap())],
            1,
            0,
            &pool,
        )
        .unwrap();
    let mut first = empty_node();
    first.output = "first-output".into();
    first.program = prompt;
    let mut second = empty_node();
    second.output = "second-output".into();
    second.program = prompt;
    let mut graph = GraphRecord {
        nodes: BTreeMap::from([
            ("first".into(), ExecutableGraphNode::Llm(first)),
            ("second".into(), ExecutableGraphNode::Llm(second)),
        ])
        .into(),
        state: BTreeMap::from([
            ("first-output".into(), ChannelSpec::default()),
            ("second-output".into(), ChannelSpec::default()),
        ])
        .into(),
        programs: programs.finish(),
        ..GraphRecord::default()
    };
    for (source, target) in [("START", "first"), ("first", "second"), ("second", "END")] {
        graph.edges.push(StaticEdge {
            source: source.into(),
            target: target.into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });
    }
    let mut program = GraphTraceProgram::static_graph(GraphTracePlan {
        graph,
        trace: TraceRecord {
            id: trace_id.into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    });
    if required_trial {
        program.driver = aiperf_core::model::graph::driver::TraceDriverSpec::recorded_replay();
    }
    (program, Arc::new(pool.freeze().unwrap()))
}

/// Streams a realistic chat-completions response: a role-only opening chunk,
/// two content chunks (`a`, `b`), a finish-only chunk, authoritative usage,
/// then `[DONE]`. Only the two content chunks should be timed as output tokens.
async fn chat_handler() -> impl IntoResponse {
    let body = concat!(
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"b\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\n",
        "data: [DONE]\n\n",
    );
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

/// Spawn the mock server on an ephemeral port and return its base URL.
pub(super) async fn spawn_mock() -> String {
    let app = Router::new().route("/v1/chat/completions", post(chat_handler));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}
