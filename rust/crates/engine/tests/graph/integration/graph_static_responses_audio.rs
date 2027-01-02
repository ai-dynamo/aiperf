// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A static Responses graph reports the duration of the audio it retained.
//!
//! The audio lives in the node's own static program rather than in a current
//! turn, so the only authority that can measure it is the compiled input the
//! endpoint builds for that program. This drives the real `execute_trace` entry
//! point and reads the emitted record, so the assertion cannot be satisfied by
//! test-side preparation.

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use aiperf_core::clock::{RealClock, timeout};
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::graph::model::{
    ChannelSpec, END_NODE_ID, ExecutableGraphNode, GraphRecord, GraphTracePlan, GraphTraceProgram,
    LlmNode, LlmRequestSpec, START_NODE_ID, StaticEdge, TraceRecord,
};
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::token_accounting::{
    AuthoredInputTokenCounter, RecordTokenAccounting,
};
use aiperf_core::segment_store::{
    LayeredSegmentBuilder, SegmentStore,
    program::{ProgramBuilder, PromptItem},
};
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_engine::graph::execution::integration_support::GraphWorkerProbe;
use aiperf_engine::graph::execution::{
    GraphCaptureSwitches, GraphEndpointRuntimeFactory, PreparedRunnerGraphEndpointRuntimeFactory,
};
use aiperf_engine::request::http_execution::HttpNativeExecution;
use aiperf_engine::request::turn_execution::HttpExecutionFactory;
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::graph::events::{GraphExecutionEvent, GraphExecutionEventSink};
use axum::{Router, http::header, response::IntoResponse, routing::post};
use base64::Engine;
use bytes::Bytes;

use crate::graph_integration::graph_report_fixtures::worker_parts;

/// Real mono PCM at 8 kHz: 80 samples is exactly 0.01 s, so the duration comes
/// from the samples rather than from any authored metadata field.
fn audio_wav_fixture(samples: u32) -> Vec<u8> {
    let data_bytes = samples * 2;
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&8_000_u32.to_le_bytes());
    wav.extend_from_slice(&16_000_u32.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    wav.resize(44 + data_bytes as usize, 0);
    wav
}

/// One Responses stream that reaches a genuine provider terminal.
async fn responses_handler() -> impl IntoResponse {
    let body = concat!(
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"ok\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
    );
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

async fn spawn_responses_mock() -> String {
    let app = Router::new().route("/v1/responses", post(responses_handler));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

/// Keeps every record the worker publishes at its real terminal boundary.
#[derive(Default)]
struct RecordCapture(Mutex<Vec<CapturedRecord>>);

impl GraphExecutionEventSink for RecordCapture {
    fn emit(&self, event: GraphExecutionEvent) -> Result<(), TraceError> {
        if let GraphExecutionEvent::Record { record, .. } = event {
            self.0.lock().unwrap().push(*record);
        }
        Ok(())
    }
}

/// A static graph holding one Responses node whose own program carries audio.
fn static_responses_audio_program(trace_id: &str) -> (GraphTraceProgram, Arc<dyn SegmentStore>) {
    let encoded = base64::engine::general_purpose::STANDARD.encode(audio_wav_fixture(80));
    let message = serde_json::json!({"role": "user", "content": [
        {"type": "text", "text": "describe the audio"},
        {"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}}
    ]});

    let mut pool = LayeredSegmentBuilder::new();
    let user = pool
        .intern_raw(Bytes::from(serde_json::to_vec(&message).unwrap()))
        .unwrap();
    let mut programs = ProgramBuilder::new();
    let prompt = programs
        .node(
            None,
            &[PromptItem::Seg(pool.view(user).unwrap())],
            0,
            0,
            &pool,
        )
        .unwrap();

    let node = LlmNode {
        output: "out".into(),
        streaming: true,
        inputs: Vec::new(),
        min_start_delay_us: None,
        max_tokens: Some(4),
        program: prompt,
        request: Some(LlmRequestSpec::raw_messages(None, None, None)),
        recorded_assistant_response: None,
        current_turn_messages: None,
        metadata: BTreeMap::new(),
    };

    let mut graph = GraphRecord {
        programs: programs.finish(),
        // The node publishes `out`, so the graph state must declare the channel.
        state: BTreeMap::from([("out".into(), ChannelSpec::default())]).into(),
        ..GraphRecord::default()
    };
    Arc::make_mut(&mut graph.nodes).insert("audio-turn".into(), ExecutableGraphNode::Llm(node));
    for (source, target) in [(START_NODE_ID, "audio-turn"), ("audio-turn", END_NODE_ID)] {
        graph.edges.push(StaticEdge {
            source: source.into(),
            target: target.into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });
    }
    // The frozen store owns the chunks the program's views point into, so it
    // travels with the program.
    let store: Arc<dyn SegmentStore> = Arc::new(pool.freeze().unwrap());
    let program = GraphTraceProgram::static_graph(GraphTracePlan {
        graph,
        trace: TraceRecord {
            id: trace_id.into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    });
    (program, store)
}

/// Liveness bound for each awaited worker phase: the real-clock driver never
/// reports a deadlock, so a stalled stream must fail here instead of hanging.
const PHASE_TIMEOUT_NS: i64 = 10_000_000_000;

#[test]
fn static_responses_graph_reports_its_measured_audio_duration() {
    let clock = RealClock::new();
    let driven = clock.clone();
    driven.drive(Box::pin(async move {
        let clock: Rc<dyn Clock> = clock;
        let url = spawn_responses_mock().await;
        let origin = clock.now_ns();
        let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
            EndpointRegistry::builtin().unwrap(),
            Arc::new(vec![ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("responses").unwrap(),
                config: RawEndpointConfig {
                    urls: vec![url],
                    streaming: true,
                    use_server_token_count: false,
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            }]),
            Some(RecordTokenAccounting::new(
                Arc::new(TiktokenTokenizer::builtin()),
                Arc::new(AuthoredInputTokenCounter),
            )),
            Arc::new(HttpNativeExecution::new(Arc::new(HttpExecutionFactory))),
            None,
            GraphCaptureSwitches::default(),
        )
        .unwrap();
        let endpoint_runtime = factory.prepare_worker(clock.clone(), origin, "m").unwrap();
        let (program, segments) = static_responses_audio_program("static-responses-audio");
        let records = Arc::new(RecordCapture::default());
        let parts = worker_parts(
            clock.clone(),
            endpoint_runtime,
            segments,
            origin,
            records.clone(),
        );
        let worker = GraphWorkerProbe::new(parts);
        let execution = timeout(
            &clock,
            PHASE_TIMEOUT_NS,
            worker.execute_trace(program, None),
        )
        .await
        .expect("static trace dispatch completes");
        assert!(execution.is_ok(), "{execution:?}");
        // The record is published by the worker's report task, so the trace's
        // report finalization has to complete before the capture is complete.
        let finalized = timeout(
            &clock,
            PHASE_TIMEOUT_NS,
            worker.finish_trace_reports("static-responses-audio", execution),
        )
        .await
        .expect("trace report finalization completes");
        assert!(finalized.reporting.is_ok(), "{:?}", finalized.reporting);
        let captured = records.0.lock().unwrap().clone();
        assert_eq!(captured.len(), 1, "exactly one dispatched record");
        assert_eq!(
            captured[0].ingest.audio_duration_s,
            Some(0.01),
            "a static Responses node reports the audio its retained program carries"
        );
    }));
}
