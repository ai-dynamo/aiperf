// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nonzero recorded-context credits cross the real worker HTTP boundary.

use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::dispatch::turn::{CacheBustBinding, TurnBuildOptions};
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::cache_bust::CacheBustMarker;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::cache_bust::build_cache_bust_marker;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::credit::{CreditCancellation, CreditResponses, RoutedCredit};
use aiperf_core::request_execution::dispatch::{
    CreditReportKind, IngestDemand, IngestReceipt, MeasuredContext, OperationControlPolicy,
    PayloadReceipt, PreparedTurn, ReportDemand,
};
use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig, ResidentDatasetView};
use serde_json::{Value, json};

use aiperf_engine::phase::centralized::NativeMaterializerBindingProbe;
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, WorkerMaterializationRecipe,
};
use {
    aiperf_core::endpoints::PreparedEndpointTableFactory,
    aiperf_engine::request::turn_execution::ExecutionBackendConfig,
    aiperf_engine::request::turn_execution::ExecutionTransportPolicy,
    aiperf_engine::request::turn_execution::HttpExecutionFactory,
    aiperf_engine::request::turn_execution::RequestExecutorFactory,
};

const MODEL: &str = "resume-fixture";

struct ResumeEndpoints {
    url: String,
}

impl PreparedEndpointTableFactory for ResumeEndpoints {
    fn prepare_worker(&self) -> anyhow::Result<PreparedEndpointTable> {
        let endpoint = EndpointRegistry::builtin()?.prepare(
            &EndpointId::new("kserve_chat")?,
            RawEndpointConfig {
                urls: vec![self.url.clone()],
                streaming: false,
                use_server_token_count: true,
                ..Default::default()
            },
        )?;
        let mut table = PreparedEndpointTable::new();
        table.push(endpoint)?;
        Ok(table)
    }
}

#[test]
fn recorded_nonzero_marker_credits_reach_real_worker_http_bodies() {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(tokio::task::LocalSet::new().run_until(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let (bodies_tx, mut bodies_rx) = tokio::sync::mpsc::channel::<Value>(2);
            let app = axum::Router::new().route(
                "/openai/v1/chat/completions",
                axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                    let bodies = bodies_tx.clone();
                    async move {
                        bodies.send(body).await.unwrap();
                        axum::Json(json!({
                            "id": "resume-response", "object": "chat.completion", "model": MODEL,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "reply"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9}
                        }))
                    }
                }),
            );
            let (stop_tx, stop_rx) = tokio::sync::oneshot::channel();
            let server = tokio::spawn(async move {
                axum::serve(listener, app)
                    .with_graceful_shutdown(async { let _ = stop_rx.await; })
                    .await
                    .unwrap();
            });
            let endpoints = Arc::new(ResumeEndpoints { url: url.clone() });
            let table = Arc::new(endpoints.prepare_worker().unwrap());
            let binding = NativeMaterializerBindingProbe::new(
                table,
                PreparedEndpointReference {
                    key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                    endpoint_id: EndpointId::new("kserve_chat").unwrap(),
                },
            );
            let resolver = binding.resolver().unwrap();
            let system = json!({"role": "system", "content": [{"type": "text", "text": "Recorded system.", "cache_control": {"type": "ephemeral"}}]});
            let user = json!({"role": "user", "content": [{"type": "text", "text": "root", "cache_control": {"type": "ephemeral"}}]});
            let windows = [
                json!([system, user]),
                json!([system, user, {"role": "assistant", "content": "recorded one"}, {"role": "user", "content": "middle"}]),
                json!([system, user, {"role": "assistant", "content": "recorded one"}, {"role": "user", "content": "middle"}, {"role": "assistant", "content": "recorded two"}, {"role": "user", "content": "last"}]),
            ];
            let rows = windows.iter().enumerate().map(|(index, messages)| json!({
                "session_id": "recorded-resume", "timestamp": index, "output_length": 2, "messages": messages
            })).collect::<Vec<_>>();
            let compose = ComposeConfig::new(MODEL, RngRoot::new(Some(42)));
            let tokenizer = Arc::new(TiktokenTokenizer::builtin());
            let dataset = LoaderRegistry::with_core_formats().unwrap()
                .build_dataset(Some("mooncake_trace"), &LoadConfig::new(DatasetSource::Inline(json!(rows))), &compose, tokenizer.as_ref())
                .await.unwrap();
            let resident = aiperf_workloads::multiturn::prepare_resident_dataset(
                dataset, resolver.as_ref(), MODEL, &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
            ).unwrap();
            let view = ResidentDatasetView::full(resident);
            let mut source = NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver(
                view.clone(), MODEL, 2, resolver.clone(), None,
            ).unwrap();
            let session = source.next_at_position(0, Some("resumed-session".into()), 0).unwrap();
            let mut eager_source = NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver(
                view.clone(), MODEL, 2, resolver.clone(), None,
            ).unwrap();
            let eager = eager_source.next_at_position(0, Some("eager-control".into()), 0).unwrap();
            let mut reference_source = NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver(
                view.clone(), MODEL, 2, resolver.clone(), None,
            ).unwrap();
            let mut restarted_source = NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver(
                view.clone(), MODEL, 2, resolver.clone(), None,
            ).unwrap();
            let mut restarted_control = NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver(
                view.clone(), MODEL, 2, resolver, None,
            ).unwrap();
            let first_turn = |source: &mut NativeDatasetConversationSource, generation| {
                source
                    .next_at_position(0, Some("restart-control".into()), generation)
                    .unwrap()
                    .build_first_turn(None, TurnBuildOptions {
                        phase: CreditPhase::Profiling,
                        ..Default::default()
                    })
                    .unwrap()
            };
            let reference = first_turn(&mut reference_source, 0);
            let restarted = first_turn(&mut restarted_source, 1);
            let repeated = first_turn(&mut restarted_control, 1);
            assert_ne!(reference.uuid, restarted.uuid);
            assert_eq!(restarted.uuid, repeated.uuid);
            let target = CacheBustTarget::FirstTurnPrefix;
            let marker = CacheBustMarker {
                target,
                text: build_cache_bust_marker("resume-proof", 0, 0, &session.conversation_id, target).unwrap().into(),
            };
            let factory = binding.factory(WorkerMaterializationRecipe::from_resident_view(
                    view, MODEL, Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer), tokenizer, 2,
                ));
            let anchor = RealClockAnchor::now();
            let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
            let backend = HttpExecutionFactory.build(ExecutionBackendConfig {
                workers: 2, coordinator_clock: clock.clone(), real_clock_anchor: anchor,
                base_urls: vec![url], model: MODEL.into(), transport: ExecutionTransportPolicy { raw_capture: true, ..Default::default() },
                prepared_endpoints: Some(endpoints), credit_materializer: Some(factory),
                virtual_worker_width: None, worker_labels: None, token_accounting: None, content_server_base: None,
            }).unwrap();
            let origin = clock.now_ns();
            backend.set_run_origin(origin).unwrap();
            let (reports_tx, mut reports_rx) = tokio::sync::mpsc::unbounded_channel();
            backend.configure_measurement(MetricsConfig::default(), origin, reports_tx).unwrap();
            let transport = backend.clone().credit_transport().unwrap();
            let mut observed = Vec::new();
            for index in [1, 2] {
                let options = TurnBuildOptions { phase: CreditPhase::Profiling, cache_bust: CacheBustBinding::Resolved(Some(&marker)), ..Default::default() };
                let turn = session.build_deferred_turn(index, None, options).unwrap();
                assert!(turn.deferred_body && turn.request_body.is_none());
                assert_eq!(turn.turn_index, index);
                assert_eq!(turn.num_turns, 3);
                assert_eq!(turn.cache_bust, Some(marker.clone()));
                let eager_body = eager.build_turn_at(index, None, options).unwrap().request_body.unwrap().to_wire().unwrap();
                let uuid = turn.uuid;
                transport.send_credit(RoutedCredit {
                    turn: PreparedTurn::from_turn(turn, MODEL),
                    context: MeasuredContext {
                        credit_phase: CreditPhase::Profiling, arrival_ns: clock.now_ns(), input_length: 8, requested_output_length: 2,
                        metadata: RequestMetricMetadata { turn_index: index as u32, conversation_id: Some("recorded-resume".into()), correlation_id: Some("resumed-session".into()), ..Default::default() },
                        report: ReportDemand { ingest: IngestDemand::Snapshot, raw_exchange: true, response_capture: false },
                        control_policy: OperationControlPolicy {
                            context_overflow_substrings: Arc::from([]),
                            classify_context_overflow: aiperf_workloads::agentx::scenario::is_context_overflow_response,
                        },
                    },
                    cancellation: CreditCancellation::none(), responses: CreditResponses::none(),
                }).unwrap();
                let (returned, report) = tokio::time::timeout(std::time::Duration::from_secs(20), async {
                    tokio::join!(
                        async {
                            loop {
                                let credit = transport.next_credit_report().await.unwrap();
                                assert_eq!(credit.uuid, uuid);
                                match credit.kind {
                                    CreditReportKind::CreditReturn(returned) => break returned,
                                    CreditReportKind::ExecutionDeliveryFailed(error) => panic!("execution delivery failed: {error}"),
                                    CreditReportKind::FirstToken(_) => {}
                                }
                            }
                        },
                        async {
                            let delivery = reports_rx.recv().await.unwrap();
                            assert_eq!(delivery.uuid, uuid);
                            let report = delivery.result.unwrap();
                            assert_eq!(report.uuid, uuid);
                            assert_eq!(report.receipt.uuid, uuid);
                            assert_eq!(report.receipt.ingest, IngestReceipt::Snapshotted);
                            assert_eq!(report.receipt.raw_exchange, PayloadReceipt::Captured);
                            assert_eq!(report.receipt.response_capture, PayloadReceipt::NotRequested);
                            delivery.accepted.send(Ok(report.receipt)).unwrap();
                            report
                        }
                    )
                }).await.unwrap();
                assert_eq!(returned.uuid, uuid);
                returned.result.unwrap();
                assert_eq!(returned.settlement, report.settlement);
                assert_eq!(returned.control, report.control);
                assert_eq!(report.settlement.terminal, aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed);
                let record = report.ingest.unwrap();
                assert!(!record.errored && !record.canceled);
                assert_eq!(record.turn_index, index as u32);
                let result = report.exchange.unwrap();
                let server_body = bodies_rx.recv().await.unwrap();
                println!("NATIVE_MARKER_RESUME_TRANSPORT {}", json!({"turn_index": index, "status": result.record.status, "request_payload": String::from_utf8_lossy(&result.request_payload), "server_body": server_body}));
                assert_eq!(result.record.status, Some(200));
                assert!(result.record.error.is_none());
                assert!(!result.request_payload.is_empty(), "raw capture retains the actual worker payload");
                let payload: Value = serde_json::from_slice(&result.request_payload).unwrap();
                let eager_payload: Value = serde_json::from_slice(&eager_body).unwrap();
                assert_eq!(payload, eager_payload);
                assert_eq!(payload, server_body);
                let mut expected = windows[index].clone();
                expected[1]["content"].as_array_mut().unwrap().insert(0, json!({"type": "text", "text": marker.text.trim()}));
                assert_eq!(payload["messages"], expected);
                assert_eq!(payload.to_string().matches("[rid:").count(), 1);
                observed.push(index);
                println!("NATIVE_MARKER_RESUME_WITNESS {}", json!({"benchmark_id": "resume-proof", "g": 0, "conversation_id": session.conversation_id, "correlation": "resumed-session", "turn_index": index, "marker": marker, "payload": payload, "eager_payload": eager_payload, "server_body": server_body, "expected_messages": expected}));
            }
            assert_eq!(observed, [1, 2]);
            assert!(bodies_rx.try_recv().is_err());
            assert!(!json!(windows).to_string().contains("[rid:"));
            transport.close_session("resumed-session");
            backend.seal_reports().await.unwrap();
            assert!(reports_rx.try_recv().is_err());
            backend.shutdown().await.unwrap();
            stop_tx.send(()).unwrap();
            server.await.unwrap();
        }));
}
