// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual scheduled continuation and reactor IO while ordinary output is paused.

use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::metrics::{MetricsConfig, Phase};
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
};
use aiperf_workloads::timing::{NoopPhaseObserver, PhaseConfig, PhaseKind, StopConfig};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::runtime_integration::ordinary_output_fixtures::request;
use aiperf_engine::capture::execute::capture::CapturePhaseProcessor;
use aiperf_engine::capture::execute::capture_service::CaptureService;
use aiperf_engine::capture::output_probes::{
    finish_record_lane, record_lane_is_configured, selected_output_is_configured,
};
use aiperf_engine::kernel::output_worker::OutputWorker;
use aiperf_workloads::scheduling::phase_identity::PhaseIdentity;
use aiperf_workloads::scheduling::request_rate::{RequestRateConfig, RequestRateWorkload};
use aiperf_workloads::scheduling::scheduled::ScheduledAncillaryPolicies;
use {
    aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases,
};

const REPLY: &str = "first assistant reply";

fn has_content(message: &Value, text: &str) -> bool {
    let content = &message["content"];
    content == text
        || content.as_array().is_some_and(|parts| {
            parts
                .iter()
                .any(|part| part["type"] == "text" && part["text"] == text)
        })
}

async fn conversation() -> (
    Box<dyn ConversationSource>,
    Rc<aiperf_core::endpoints::PreparedEndpointTable>,
) {
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
    use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(json!([{
                "session_id": "ordinary-output-continuation",
                "turns": [
                    {"text": "first user", "output_length": 4},
                    {"text": "second user", "output_length": 4},
                ],
            }]))),
            &ComposeConfig::new("model", aiperf_core::rng::RngRoot::new(Some(7))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let endpoint_id = aiperf_core::registry::EndpointId::new("chat").unwrap();
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(&endpoint_id, Default::default())
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let table = Rc::new(table);
    let resolver = Rc::new(
        PreparedEndpointTableResolver::single(
            table.clone(),
            aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let dataset = aiperf_workloads::multiturn::prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
        aiperf_workloads::dataset::ResidentDatasetView::full(dataset),
        "model",
        4,
        resolver,
    )
    .unwrap()
    .with_response_tokenizer(Arc::new(
        aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
    ));
    (Box::new(source), table)
}

async fn reactor_socket_sentinel() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = async {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut bytes = [0; 4];
        stream.read_exact(&mut bytes).await.unwrap();
        assert_eq!(&bytes, b"ping");
        stream.write_all(b"pong").await.unwrap();
    };
    let client = async {
        let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
        stream.write_all(b"ping").await.unwrap();
        let mut bytes = [0; 4];
        stream.read_exact(&mut bytes).await.unwrap();
        assert_eq!(&bytes, b"pong");
    };
    tokio::join!(server, client);
}

#[tokio::test(flavor = "current_thread")]
async fn actual_scheduled_http_continuation_and_socket_io_progress_while_native_writer_is_paused() {
    tokio::task::LocalSet::new().run_until(async {
        let (requests_tx, mut requests) = tokio::sync::mpsc::unbounded_channel::<Value>();
        let app = axum::Router::new().route("/v1/chat/completions", axum::routing::post(
            move |axum::Json(body): axum::Json<Value>| {
                let requests_tx = requests_tx.clone();
                async move {
                    requests_tx.send(body).unwrap();
                    axum::Json(json!({
                        "id": "fixture", "object": "chat.completion", "created": 0, "model": "model",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": REPLY}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11},
                    }))
                }
            },
        ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::task::spawn_local(async move { axum::serve(listener, app).await.unwrap(); });
        let (source, table) = conversation().await;
        let clock: Rc<dyn Clock> = RealClock::new();
        let origin_ns = clock.now_ns();
        let metrics = MetricsConfig { use_server_token_count: true, ..Default::default() };
        let sink = aiperf_engine::transports::http::sink::TransportSink::new_multi_configured(
            clock.clone(), origin_ns, &[base], "model", Default::default(),
        ).unwrap().with_prepared_endpoints(table);
        let backend = aiperf_engine::request::turn_execution::build_colocated_for_probe(sink, None, clock.clone());
        backend.set_run_origin(origin_ns).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let output = OutputWorker::start().unwrap();
        let handle = output.handle();
        let mut request = request(dir.path(), Some(handle.clone()));
        request.clock = clock.clone();
        request.origin_ns = origin_ns;
        request.model = "model".into();
        request.metrics_config = metrics;
        request.policy.is_raw_enabled = true;
        request.execution_backend = backend.clone();
        let prepared = CaptureService::build(request).unwrap().into_probe_parts();
        assert!(record_lane_is_configured(prepared.capture.as_ref()));
        assert!(!selected_output_is_configured(prepared.capture.as_ref()), "the default native lane is the acceptance case");
        let processor = Rc::new(CapturePhaseProcessor {
            capture: prepared.capture.clone(),
            phase: Phase::Profiling,
            identity: PhaseIdentity {
                phase_index: 0, authored_phase_index: Some(0), phase_name: "profiling".into(),
                phase_kind: PhaseKind::Profiling, profiling_index: Some(0),
            },
            has_credit_timestamp: true,
            fanout: None,
        });
        let workload = Rc::new(RequestRateWorkload::new(RequestRateConfig {
            arrival_pattern: aiperf_core::protocol::protocol_dto::ArrivalPattern::Constant,
            request_rate: Some(1000.0), arrival_smoothness: None, session_concurrency: Some(1),
            prefill_concurrency: None, seed: 7,
        }, source).unwrap());
        let plan = ScheduledPhasePlan::new(
            PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig {
                total_expected_requests: Some(2), ..Default::default()
            }),
            workload,
            ScheduledAncillaryPolicies::default(),
        ).with_start_ns(origin_ns)
            .with_record_processors(vec![processor])
            .with_performance_record_capture(false)
            .with_native_metric_record_dimensions(false)
            .with_discarded_local_measurement(true);
        let (writer_thread, release) = handle.gate_for_test().await.unwrap();
        assert_ne!(writer_thread, std::thread::current().id());
        let scheduled = run_scheduled_phases(vec![plan], clock.clone(), prepared.dispatcher, Rc::new(NoopPhaseObserver),
                aiperf_results::metrics::native_report_observer_factory(),);
        let provider = async {
            let first = requests.recv().await.unwrap();
            let second = requests.recv().await.unwrap();
            assert!(first["messages"].as_array().unwrap().iter().any(|row| has_content(row, "first user")));
            assert!(second["messages"].as_array().unwrap().iter().any(|row| row["role"] == "assistant" && has_content(row, REPLY)),
                "the dependent second request must carry the first real provider reply");
            assert!(second["messages"].as_array().unwrap().iter().any(|row| has_content(row, "second user")));
        };
        // These all complete while release is still held by this task. This is
        // actual transport/successor and reactor IO progress, not direct folding.
        let (phased, (), ()) = tokio::time::timeout(std::time::Duration::from_secs(30), async {
            tokio::join!(scheduled, provider, reactor_socket_sentinel())
        }).await.expect("scheduled continuation or reactor IO stalled behind ordinary output");
        let phased = phased.unwrap();
        assert_eq!(phased.phases[0].requests_completed, 2);
        assert_eq!(phased.phases[0].request_errors, 0);
        assert_eq!(handle.backlog().pending_records, 2);
        assert!(handle.backlog().retained_payload_bytes > 0);
        prepared.reports.seal_reports().await.unwrap();
        backend.shutdown().await.unwrap();
        let mut finish = Box::pin(finish_record_lane(prepared.capture.as_ref()));
        assert!(futures::poll!(finish.as_mut()).is_pending());
        release.send(false).unwrap();
        let receipt = finish.await.unwrap().unwrap();
        assert_eq!(receipt.accepted_records, 2);
        assert_eq!(receipt.processed_records, 2);
        assert_eq!(receipt.native_rows.records, 2);
        assert_eq!(receipt.native_rows.raw, 2);
        assert_eq!(receipt.native_rows.outputs, 2);
        assert!(receipt.is_flushed);
        assert_eq!(output.shutdown().await.unwrap().pending_records, 0);
        let records = std::fs::read_to_string(dir.path().join("records.jsonl")).unwrap()
            .lines().map(|row| serde_json::from_str::<Value>(row).unwrap()).collect::<Vec<_>>();
        let raw = std::fs::read_to_string(dir.path().join("raw.jsonl")).unwrap()
            .lines().map(|row| serde_json::from_str::<Value>(row).unwrap()).collect::<Vec<_>>();
        assert_eq!(records.len(), 2);
        assert_eq!(raw.len(), 2);
        assert_eq!(records[0]["metadata"]["turn_index"], 0);
        assert_eq!(records[1]["metadata"]["turn_index"], 1);
        let native: Value = serde_json::from_slice(&std::fs::read(dir.path().join("outputs.json")).unwrap()).unwrap();
        assert_eq!(native["data"].as_array().unwrap().len(), 2);
        assert!(native["data"].as_array().unwrap().iter().all(|row| row["response_text"] == REPLY));
        server.abort();
        assert!(server.await.unwrap_err().is_cancelled());
    }).await;
}
