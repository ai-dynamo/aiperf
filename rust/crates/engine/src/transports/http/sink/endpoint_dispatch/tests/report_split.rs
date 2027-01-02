// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Producer/report ordering controls over actual HTTP and recorded exchanges.

use super::*;
use aiperf_core::request_execution::dispatch::Dispatcher;

#[derive(Default)]
struct FinalReasoningFrame {
    received: tokio::sync::Notify,
}

impl TurnResponseObserver for FinalReasoningFrame {
    fn poll_ready(&self, _: &mut Context<'_>) -> Poll<Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&self, response: ParsedResponse) -> Result<()> {
        if matches!(
            response.data,
            Some(aiperf_core::model::exchange::endpoint_models::ResponseData::Reasoning { reasoning, .. })
                if reasoning == "reason"
        ) {
            self.received.notify_one();
        }
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn interrupted_http_stages_original_usage_and_token_frames_without_raw_artifacts() {
    tokio::task::LocalSet::new()
        .run_until(interrupted_http_native_facts_body())
        .await;
}

async fn interrupted_http_native_facts_body() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    for raw_enabled in [false, true] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let (head_end, length) = loop {
                if let Some(end) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                    let head_end = end + 4;
                    let length = String::from_utf8_lossy(&request[..head_end])
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    break (head_end, length);
                }
                let mut bytes = [0_u8; 4096];
                let count = socket.read(&mut bytes).await.unwrap();
                assert!(count > 0);
                request.extend_from_slice(&bytes[..count]);
                assert!(request.len() <= 8192);
            };
            while request.len() < head_end + length {
                let mut bytes = [0_u8; 4096];
                let count = socket.read(&mut bytes).await.unwrap();
                assert!(count > 0);
                request.extend_from_slice(&bytes[..count]);
                assert!(request.len() <= 8192);
            }
            socket.write_all(concat!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":8,\"total_tokens\":11,\"completion_tokens_details\":{\"reasoning_tokens\":3}}}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"visible\"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"reason\"}}]}\n\n",
            ).as_bytes()).await.unwrap();
            let mut closed = [0_u8; 1];
            assert_eq!(socket.read(&mut closed).await.unwrap(), 0);
        });
        let (mut sink, reference) = chat_sink_and_reference(&base);
        sink.capture_request_payload = raw_enabled;
        sink.set_retain_raw_responses(raw_enabled);
        let turn = chat_capture_turn(reference, "partial-native", true, ResponseCapture::TextOnly);
        let uuid = turn.request.uuid;
        let observer = NativeMetricsObserver::new(
            sink.clock.clone(),
            sink.start_ns.get(),
            MetricsConfig::default(),
        );
        observer.on_arrival(
            uuid,
            0,
            turn.request.input_length,
            turn.request.max_output_tokens,
        );
        observer.on_server_token_count(uuid);
        let mut report = PendingRequestReport::new(
            uuid,
            ReportDemand {
                ingest: IngestDemand::Snapshot,
                raw_exchange: raw_enabled,
                response_capture: true,
            },
            test_control_policy(),
        );
        let frames = FinalReasoningFrame::default();
        {
            let operation = sink.dispatch_collect_streaming(
                turn,
                &observer,
                &|_| {},
                Some(&frames),
                &mut report,
            );
            tokio::pin!(operation);
            tokio::select! {
                result = &mut operation => panic!("stream completed before EOF: {result:?}"),
                () = frames.received.notified() => {}
            }
        }
        let settlement = OperationSettlement {
            terminal: ReplayTerminalStatus::Canceled,
            at_ns: sink.relative_ns(sink.clock.now_ns()),
        };
        Dispatcher::finalize_dispatch_report(&sink, &mut report, settlement).unwrap();
        let scalars = aiperf_core::request_execution::measure::freeze_request_report(
            &observer,
            &mut report,
            settlement,
        )
        .unwrap()
        .unwrap();
        assert_eq!(scalars.token_frame_count, 2);
        assert_eq!(scalars.usage.reasoning_tokens, Some(3));
        assert_eq!(scalars.usage.total_tokens, Some(11));
        let ready = aiperf_core::request_execution::measure::complete_request_report(
            &observer,
            &mut report,
        )
        .await
        .unwrap();
        let ingest = ready.ingest.unwrap();
        assert_eq!(ingest.tokens.output, Some(5));
        assert_eq!(ingest.tokens.reasoning, Some(3));
        assert_eq!(ready.exchange.is_some(), raw_enabled);
        let response = ready.response.unwrap();
        assert_eq!(response.model_response.content.as_deref(), Some("visible"));
        assert_eq!(response.model_response.reasoning.as_deref(), Some("reason"));
        assert_eq!(response.flat_response_text, "visiblereason");
        assert!(report.report_error().is_none());
        server.await.unwrap();
    }
}

#[tokio::test(flavor = "current_thread")]
async fn typed_capture_rejection_preserves_arrived_frame_within_raw_budget() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let app = Router::new().route(
                "/v1/chat/completions",
                post(|| async {
                    (
                        [(header::CONTENT_TYPE, "text/event-stream")],
                        "event: rejected\ndata: arrived\n\n",
                    )
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let sink = collect_sink(&base);
            let endpoint = prepared_streaming("chat");
            let result = sink
                .collect_test_report(
                    capture_request(1, 4096, 4096),
                    endpoint.clone(),
                    "m",
                    EndpointDispatchHooks::new(
                        &SilentObserver,
                        &|_| {},
                        None,
                        TurnDataPolicy::ordinary(),
                    ),
                )
                .await
                .unwrap();
            assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
            assert!(
                result
                    .outcome
                    .chat_capture
                    .as_ref()
                    .unwrap()
                    .failure
                    .is_some()
            );
            let [Response::Sse(message)] = result.record().responses.as_slice() else {
                panic!("rejected arrived frame missing from native wire evidence");
            };
            assert_eq!(message.data().as_deref(), Some("arrived"));
            server.abort();
        })
        .await;
}

#[derive(Clone, Default)]
struct CapturedDiagnostics(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for CapturedDiagnostics {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn rejected_optional_metrics_and_rich_trace_redact_original_secret_inventory() {
    let canary = "opaque-metrics-and-reason-canary";
    for raw_enabled in [false, true] {
        let captured = CapturedDiagnostics::default();
        let output = captured.0.clone();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_max_level(tracing::Level::DEBUG)
            .with_writer(move || captured.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            drive_sim_body(clock.clone(), async {
                let mut sink =
                    TransportSink::new(clock.clone(), 100, "http://unused.invalid", "m", false);
                sink.trace_export = true;
                sink.set_retain_raw_responses(raw_enabled);
                let endpoint = prepared_streaming("chat");
                let reference = PreparedEndpointReference {
                    key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                    endpoint_id: EndpointId::new("chat").unwrap(),
                };
                let uuid = uuid::Uuid::new_v4();
                let observer = NativeMetricsObserver::new(clock, 100, MetricsConfig::default());
                observer.on_arrival(uuid, 0, 2, 2);
                let mut record = RequestRecord::started(110);
                record.end_ns = Some(140);
                record.status = Some(200);
                record.secret_values =
                    aiperf_core::model::exchange::redact::SecretValues::new([canary.into()]);
                record.trace = Some(aiperf_core::model::exchange::measure::TraceData {
                    response_reason: Some(canary.into()),
                    ..Default::default()
                });
                record.error = Some(ErrorDetails::other(canary));
                record.response_headers.insert(
                    ORCA_LOAD_HEADER.into(),
                    format!(r#"JSON {{"cpuUtilization":"{canary}"}}"#),
                );
                record.responses.push(Response::Sse(SseMessage::parse(
                    &format!(
                        "data: {}",
                        serde_json::json!({
                            "choices":[{"index":0,"delta":{"content":"visible"}}],
                            "metrics":{"speculative_decoding":{
                                "mean_acceptance_length":canary,
                                "draft_acceptance_rate":0.5,
                                "acceptance_histogram":[1],
                                "num_accepted_draft_tokens":1,
                                "num_draft_tokens":2,
                                "num_spec_steps":1
                            }}
                        })
                    ),
                    120,
                )));
                let mut report = test_report(uuid);
                report.demand.raw_exchange = raw_enabled;
                sink.replay_collected_record(
                    RecordReplayRequest {
                        uuid,
                        endpoint: &reference,
                        model: "m",
                        request_body: None,
                        request_path: "/fixture",
                        record,
                    },
                    endpoint.clone(),
                    140,
                    &observer,
                    2,
                    &mut report,
                )
                .await
                .unwrap();
                let trace = report
                    .native_response
                    .as_ref()
                    .unwrap()
                    .trace_data
                    .as_ref()
                    .unwrap();
                assert!(
                    !trace
                        .trace
                        .response_reason
                        .as_ref()
                        .unwrap()
                        .contains(canary)
                );
                let ready = aiperf_core::request_execution::measure::complete_request_report(
                    &observer,
                    &mut report,
                )
                .await
                .unwrap();
                assert_eq!(ready.exchange.is_some(), raw_enabled);
            });
        });
        let diagnostic = String::from_utf8(output.lock().unwrap().clone()).unwrap();
        assert!(diagnostic.contains("ignoring malformed endpoint-load-metrics"));
        assert!(diagnostic.contains("ignoring malformed speculative-decoding"));
        assert!(
            !diagnostic.contains(canary),
            "secret escaped diagnostic boundary"
        );
    }
}

#[derive(Default)]
struct OperationWitness {
    settled: RefCell<Vec<(uuid::Uuid, ReplayTerminalStatus, i64, i64)>>,
    ready: tokio::sync::Notify,
    terminals: Cell<usize>,
}

impl RequestObserver for OperationWitness {
    fn on_arrival(&self, _: uuid::Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: uuid::Uuid, _: i64, _: usize) {}
    fn on_token(&self, _: uuid::Uuid, _: i64) {}
    fn on_terminal(&self, _: uuid::Uuid, _: ReplayTerminalStatus) {
        self.terminals.set(self.terminals.get() + 1);
    }
    fn on_operation_settled(
        &self,
        uuid: uuid::Uuid,
        terminal: ReplayTerminalStatus,
        start: i64,
        end: i64,
    ) {
        self.settled.borrow_mut().push((uuid, terminal, start, end));
        self.ready.notify_one();
    }
}

#[tokio::test(flavor = "current_thread")]
async fn failed_live_reduction_preserves_one_original_operation_witness() {
    tokio::task::LocalSet::new()
        .run_until(failed_live_reduction_witness_body())
        .await;
}

async fn failed_live_reduction_witness_body() {
    let app = Router::new().route(
        "/generate",
        post(|| async {
            (
                [(header::CONTENT_TYPE, "text/event-stream")],
                concat!(
                    "data: {\"output_ids\":[7]}\n\n",
                    "data: {\"output_ids\":[8]}\n\n",
                    "data: [DONE]\n\n",
                ),
            )
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let sink = collect_sink(&base);
    let endpoint = prepared_streaming("sglang_generate");
    let request = collect_request(
        Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
            Bytes::from_static(br#"{"input_ids":[1,2],"stream":true}"#),
        )),
        None,
    );
    let uuid = request.uuid;
    let observer = OperationWitness::default();
    let mut report = test_report(uuid);
    let conflict = OperationSettlement {
        terminal: ReplayTerminalStatus::Completed,
        at_ns: -1,
    };
    report.freeze_settlement(conflict).unwrap();
    let error = sink
        .dispatch_prepared_endpoint_collect_record_with_hooks_for_session(
            request,
            endpoint.clone(),
            "m",
            EndpointDispatchHooks::new(&observer, &|_| {}, None, TurnDataPolicy::ordinary()),
            &mut report,
        )
        .await
        .unwrap_err();
    assert!(error.to_string().contains("previous prefix"));
    let ReportPayload::Captured(exchange) = report.exchange() else {
        panic!("original exchange missing");
    };
    assert_eq!(
        observer.settled.borrow().as_slice(),
        &[(
            uuid,
            ReplayTerminalStatus::Failed,
            sink.relative_ns(exchange.record.start_ns),
            sink.relative_ns(exchange.record.end_ns.unwrap()),
        )]
    );
    let _ = Dispatcher::finalize_dispatch_report(&sink, &mut report, conflict);
    assert_eq!(observer.settled.borrow().len(), 1);
    assert_eq!(observer.terminals.get(), 0);
    server.abort();
}

#[tokio::test(flavor = "current_thread")]
async fn failed_replay_reduction_preserves_original_span_and_cancellation() {
    let sink = collect_sink("http://unused.invalid");
    let endpoint = prepared_streaming("sglang_generate");
    let reference = PreparedEndpointReference {
        key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
        endpoint_id: EndpointId::new("sglang_generate").unwrap(),
    };
    for canceled in [false, true] {
        let uuid = uuid::Uuid::new_v4();
        let observer = OperationWitness::default();
        let mut record = RequestRecord::started(sink.start_ns.get() + 10);
        record.end_ns = Some(sink.start_ns.get() + 40);
        record.status = Some(200);
        record.trailing_wire_only_responses = 1;
        if canceled {
            record.error = Some(ErrorDetails::cancelled("original cancellation"));
        }
        let mut report = test_report(uuid);
        let conflict = OperationSettlement {
            terminal: ReplayTerminalStatus::Completed,
            at_ns: -1,
        };
        report.freeze_settlement(conflict).unwrap();
        assert!(
            sink.replay_collected_record(
                RecordReplayRequest {
                    uuid,
                    endpoint: &reference,
                    model: "m",
                    request_body: None,
                    request_path: "/generate",
                    record,
                },
                endpoint.clone(),
                sink.start_ns.get() + 40,
                &observer,
                999,
                &mut report,
            )
            .await
            .is_err()
        );
        // A recorded cancellation is an error record at this boundary, so both
        // arms settle Failed with the original span; only task/phase aborts
        // settle as Canceled (see observe_failed_reduction).
        assert_eq!(
            observer.settled.borrow().as_slice(),
            &[(uuid, ReplayTerminalStatus::Failed, 10, 40)]
        );
        let _ = Dispatcher::finalize_dispatch_report(&sink, &mut report, conflict);
        assert_eq!(observer.settled.borrow().len(), 1);
        assert_eq!(observer.terminals.get(), 0);
    }
    let observer = OperationWitness::default();
    assert!(
        sink.observe_failed_reduction(
            &observer,
            uuid::Uuid::new_v4(),
            &RequestRecord::started(sink.start_ns.get() + 10),
        )
        .is_none()
    );
    assert!(observer.settled.borrow().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn original_http_settlement_precedes_causal_and_text_only_privacy_counts() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for restricted in [false, true] {
                let base = crate::kernel::test_util::spawn_mock().await;
                let (accounting, started, release) =
                    crate::kernel::test_util::gated_input_accounting();
                let sink = collect_sink(&base).with_optional_token_accounting(Some(accounting));
                let endpoint = prepared_streaming("chat");
                let observer = OperationWitness::default();
                let mut request = collect_request(None, None);
                request.is_final_turn = false;
                request.response_capture = if restricted {
                    ResponseCapture::TextOnly
                } else {
                    ResponseCapture::Auto
                };
                let uuid = request.uuid;
                let mut report = PendingRequestReport::new(
                    uuid,
                    ReportDemand {
                        ingest: IngestDemand::None,
                        raw_exchange: !restricted,
                        response_capture: !restricted,
                    },
                    test_control_policy(),
                );
                // A report conflict must not suppress original successful facts.
                report
                    .freeze_settlement(OperationSettlement {
                        terminal: ReplayTerminalStatus::Failed,
                        at_ns: -1,
                    })
                    .unwrap();
                let policy = if restricted {
                    TurnDataPolicy::restricted_transient()
                } else {
                    TurnDataPolicy::ordinary()
                };
                let operation = sink
                    .dispatch_prepared_endpoint_collect_record_with_hooks_for_session(
                        request,
                        endpoint.clone(),
                        "m",
                        EndpointDispatchHooks::new(&observer, &|_| {}, None, policy),
                        &mut report,
                    );
                tokio::pin!(operation);
                let completed = tokio::select! {
                    biased;
                    () = observer.ready.notified() => None,
                    result = &mut operation => Some(result.unwrap()),
                };
                assert_eq!(observer.terminals.get(), 0);
                assert_eq!(observer.settled.borrow().len(), 1);
                assert_eq!(
                    observer.settled.borrow()[0].1,
                    ReplayTerminalStatus::Completed
                );
                let operation = if restricted {
                    assert!(completed.is_none(), "transient input work was bypassed");
                    assert!(
                        std::future::poll_fn(|cx| Poll::Ready(operation.as_mut().poll(cx)))
                            .await
                            .is_pending()
                    );
                    started.recv_timeout(Duration::from_secs(30)).unwrap();
                    release.send(()).unwrap();
                    operation.await.unwrap()
                } else {
                    let operation = match completed {
                        Some(operation) => operation,
                        None => operation.await.unwrap(),
                    };
                    assert!(matches!(
                        started.try_recv(),
                        Err(std::sync::mpsc::TryRecvError::Empty)
                    ));
                    assert!(
                        operation
                            .outcome
                            .model_response
                            .client_output_tokens
                            .is_some()
                    );
                    operation
                };
                assert_eq!(operation.outcome.terminal, ReplayTerminalStatus::Completed);
                assert_eq!(
                    observer.settled.borrow().as_slice(),
                    &[(
                        uuid,
                        ReplayTerminalStatus::Completed,
                        sink.relative_ns(operation.outcome.start_ns),
                        sink.relative_ns(operation.outcome.end_ns)
                    )]
                );
                assert_eq!(observer.terminals.get(), 0);
            }
        })
        .await;
}

#[test]
fn token_native_usage_uses_original_sent_ids_and_preserves_provider_zero_and_unknown() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(clock.clone(), async {
        let endpoint = prepared_streaming("sglang_generate");
        let sink = TransportSink::new(clock.clone(), 100, "http://unused.invalid", "m", false);
        for (sent, provider, expected) in [
            (None, None, None),
            (Some(br#"{"input_ids":[4,5]}"#.as_slice()), None, Some(2)),
            (Some(br#"{"input_ids":[]}"#.as_slice()), None, None),
            (Some(br#"{"input_ids":[4,5]}"#.as_slice()), Some(0), Some(0)),
            (None, Some(usize::MAX as u64), Some(usize::MAX as u64)),
        ] {
            let uuid = uuid::Uuid::new_v4();
            let observer = NativeMetricsObserver::new(clock.clone(), 100, MetricsConfig::default());
            observer.on_arrival(uuid, 0, 999, 1);
            let mut record = RequestRecord::started(110);
            record.status = Some(200);
            record.end_ns = Some(140);
            let mut frame =
                serde_json::json!({"output_ids":[7],"meta_info":{"completion_tokens":1}});
            if let Some(provider) = provider {
                frame["meta_info"]["prompt_tokens"] = provider.into();
            }
            record.responses.push(Response::Sse(SseMessage::parse(
                &format!("data: {frame}"),
                120,
            )));
            let reference = PreparedEndpointReference {
                key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: EndpointId::new("sglang_generate").unwrap(),
            };
            let mut report = PendingRequestReport::new(
                uuid,
                ReportDemand {
                    ingest: IngestDemand::Snapshot,
                    raw_exchange: true,
                    response_capture: false,
                },
                test_control_policy(),
            );
            let operation = sink
                .replay_collected_record(
                    RecordReplayRequest {
                        uuid,
                        endpoint: &reference,
                        model: "m",
                        request_body: sent,
                        request_path: "/fixture",
                        record,
                    },
                    endpoint.clone(),
                    140,
                    &observer,
                    999,
                    &mut report,
                )
                .await
                .unwrap();
            assert_eq!(
                operation.outcome.prompt_tokens, expected,
                "authored sizing must never fill missing original sent IDs"
            );
            assert_eq!(operation.outcome.completion_tokens, Some(1));
            let ready = aiperf_core::request_execution::measure::complete_request_report(
                &observer,
                &mut report,
            )
            .await
            .unwrap();
            let usage = ready.ingest.unwrap().usage;
            assert_eq!(usage.prompt_tokens, expected);
            assert_eq!(
                usage.total_tokens,
                expected.and_then(|prompt| prompt.checked_add(1))
            );
        }
    });
}

#[test]
fn interrupted_http_finalization_preserves_cumulative_ids_and_sparse_messages_usage() {
    for endpoint_name in ["sglang_generate", "messages"] {
        let mut endpoints = PreparedEndpointTable::new();
        let key = endpoints.push(prepared_streaming(endpoint_name)).unwrap();
        let sink =
            collect_sink("http://unused.invalid").with_prepared_endpoints(Rc::new(endpoints));
        let mut report = PendingRequestReport::new(
            uuid::Uuid::new_v4(),
            ReportDemand {
                ingest: IngestDemand::None,
                raw_exchange: true,
                response_capture: true,
            },
            test_control_policy(),
        );
        report.data_policy = Some(TurnDataPolicy::ordinary());
        report.prepared_endpoint = Some(PreparedEndpointReference {
            key,
            endpoint_id: EndpointId::new(endpoint_name).unwrap(),
        });
        report.begin_response_capture().unwrap();
        let frames = if endpoint_name == "sglang_generate" {
            vec![
                serde_json::json!({"output_ids":[7]}),
                serde_json::json!({"output_ids":[7,8]}),
            ]
        } else {
            vec![
                serde_json::json!({"type":"message_start","message":{"usage":{"input_tokens":5}}}),
                serde_json::json!({"type":"message_delta","usage":{"output_tokens":2}}),
            ]
        };
        let mut record = RequestRecord::started(sink.start_ns.get() + 10);
        record.status = Some(200);
        record.responses = frames
            .into_iter()
            .map(|frame| {
                Response::Sse(SseMessage::parse(
                    &format!("data: {frame}"),
                    sink.start_ns.get() + 15,
                ))
            })
            .collect();
        report
            .capture_exchange(RawRequestExchange {
                request_payload: Bytes::new(),
                record,
            })
            .unwrap();
        sink.finalize_http_report(
            &mut report,
            OperationSettlement {
                terminal: ReplayTerminalStatus::Canceled,
                at_ns: 20,
            },
        )
        .unwrap();
        assert!(report.report_error().is_none());
        let ReportPayload::Captured(response) = report.response() else {
            panic!("partial producer response lost");
        };
        if endpoint_name == "sglang_generate" {
            assert_eq!(
                response.model_response.output_token_ids.as_deref(),
                Some([7, 8].as_slice())
            );
        } else {
            let native = report.native_response.as_ref().unwrap();
            assert_eq!(native.prompt_tokens, Some(5));
            assert_eq!(native.completion_tokens, Some(2));
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn input_count_failure_is_report_only_unless_transient_causal_dependency() {
    struct FailingInput;
    impl aiperf_core::request_execution::token_accounting::InputTokenCounter for FailingInput {
        fn count_sent_input_tokens(
            &self,
            _: uuid::Uuid,
            _: &dyn aiperf_core::request_execution::token_accounting::SentRequestInputs,
            _: usize,
        ) -> Option<usize> {
            panic!("injected input count failure");
        }
    }
    tokio::task::LocalSet::new()
        .run_until(async {
            for (restricted, dependent_reply) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let base = crate::kernel::test_util::spawn_mock().await;
                let accounting =
                    aiperf_core::request_execution::token_accounting::RecordTokenAccounting::new(
                        Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
                        Arc::new(FailingInput),
                    );
                let sink = collect_sink(&base).with_optional_token_accounting(Some(accounting));
                let endpoint = prepared_streaming("chat");
                let observer = NativeMetricsObserver::new(
                    sink.clock.clone(),
                    sink.start_ns.get(),
                    MetricsConfig::default(),
                );
                let mut request = collect_request(None, None);
                request.is_final_turn = false;
                request.response_capture = if dependent_reply {
                    ResponseCapture::Auto
                } else {
                    ResponseCapture::TextOnly
                };
                let uuid = request.uuid;
                observer.on_arrival(uuid, 0, request.input_length, request.max_output_tokens);
                let mut report = PendingRequestReport::new(
                    uuid,
                    ReportDemand {
                        ingest: IngestDemand::None,
                        raw_exchange: !restricted,
                        response_capture: !restricted,
                    },
                    test_control_policy(),
                );
                let result = sink
                    .dispatch_prepared_endpoint_collect_record_with_hooks_for_session(
                        request,
                        endpoint.clone(),
                        "m",
                        EndpointDispatchHooks::new(
                            &observer,
                            &|_| {},
                            None,
                            if restricted {
                                TurnDataPolicy::restricted_transient()
                            } else {
                                TurnDataPolicy::ordinary()
                            },
                        ),
                        &mut report,
                    )
                    .await;
                assert_eq!(
                    report.settlement.unwrap().terminal,
                    ReplayTerminalStatus::Completed
                );
                if !restricted {
                    assert!(report.report_error().is_none());
                    assert!(matches!(report.counts, RequestTokenCounts::Pending(_)));
                }
                if restricted && dependent_reply {
                    assert!(
                        result.is_err(),
                        "a true continuation cannot receive missing required counts"
                    );
                } else {
                    assert_eq!(
                        result.unwrap().outcome.terminal,
                        ReplayTerminalStatus::Completed
                    );
                }
                let completion = aiperf_core::request_execution::measure::complete_request_report(
                    &observer,
                    &mut report,
                )
                .await;
                assert!(matches!(
                    completion,
                    Err(aiperf_core::request_execution::dispatch::RequestReportError::TokenCounts(
                        aiperf_core::request_execution::token_accounting::TokenCountProcessingError::Panicked
                    ))
                ));
                if restricted {
                    assert!(matches!(
                        report.report_error(),
                        Some(aiperf_core::request_execution::dispatch::RequestReportError::TokenCounts(_))
                    ));
                } else {
                    assert!(report.report_error().is_none());
                }
                assert_eq!(
                    report.settlement.unwrap().terminal,
                    ReplayTerminalStatus::Completed
                );
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn failed_http_preparation_keeps_resolved_secret_inventory_on_original_report() {
    let canary = "resolved-preparation-secret-canary";
    let mut config = aiperf_core::endpoints::RawEndpointConfig::default();
    config.merge_restored_secret_values(&aiperf_core::model::exchange::redact::SecretValues::new(
        [canary.to_owned()],
    ));
    let endpoint: Arc<dyn PreparedEndpoint> = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
            config,
        )
        .unwrap()
        .into();
    let sink = collect_sink("http://127.0.0.1:1");
    let mut request = collect_request(None, None);
    request.body = Some(aiperf_core::segment_store::body_plan::RequestBody::Wire(
        Bytes::from(format!(
            "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"{canary}\"}}]}}"
        )),
    ));
    request
        .headers
        .insert("invalid\nname".into(), canary.into());
    let mut report = test_report(request.uuid);
    let observer = OperationWitness::default();
    assert!(
        sink.dispatch_prepared_endpoint_collect_record_with_hooks_for_session(
            request,
            endpoint.clone(),
            "m",
            EndpointDispatchHooks::new(&observer, &|_| {}, None, TurnDataPolicy::ordinary()),
            &mut report,
        )
        .await
        .is_err()
    );
    let ReportPayload::Captured(exchange) = report.exchange() else {
        panic!("original attempted exchange lost");
    };
    assert!(exchange.record.secret_values.contains_text(canary));
    assert!(String::from_utf8_lossy(&exchange.request_payload).contains(canary));
    assert!(
        !String::from_utf8_lossy(
            &exchange
                .record
                .secret_values
                .redact_bytes(&exchange.request_payload)
        )
        .contains(canary)
    );
    assert!(
        observer.settled.borrow().is_empty(),
        "prewire failure must not fabricate an operation span"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn preparation_diagnostics_redact_resolved_secrets_with_artifact_raw_off_and_on() {
    let canary = "opaque-invalid-endpoint-target-canary";
    for raw_enabled in [false, true] {
        let mut config = aiperf_core::endpoints::RawEndpointConfig::default();
        config.merge_restored_secret_values(
            &aiperf_core::model::exchange::redact::SecretValues::new([canary.to_owned()]),
        );
        let endpoint: Arc<dyn PreparedEndpoint> =
            aiperf_core::endpoints::EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
                    config,
                )
                .unwrap()
                .into();
        let mut endpoints = PreparedEndpointTable::new();
        let key = endpoints.push(endpoint).unwrap();
        let mut sink =
            collect_sink("http://127.0.0.1:1").with_prepared_endpoints(Rc::new(endpoints));
        sink.capture_request_payload = raw_enabled;
        sink.set_retain_raw_responses(raw_enabled);
        let reference = PreparedEndpointReference {
            key,
            endpoint_id: EndpointId::new("chat").unwrap(),
        };
        let mut turn = chat_capture_turn(
            reference,
            "failed-preparation",
            true,
            ResponseCapture::TextOnly,
        );
        turn.request.endpoint_path = Some(canary.to_owned());
        let uuid = turn.request.uuid;
        let observer = NativeMetricsObserver::new(
            sink.clock.clone(),
            sink.start_ns.get(),
            MetricsConfig::default(),
        );
        observer.on_arrival(
            uuid,
            0,
            turn.request.input_length,
            turn.request.max_output_tokens,
        );
        let mut report = PendingRequestReport::new(
            uuid,
            ReportDemand {
                ingest: IngestDemand::None,
                raw_exchange: raw_enabled,
                response_capture: false,
            },
            test_control_policy(),
        );
        let error = sink
            .dispatch_collect(turn, &observer, &|_| {}, &mut report)
            .await
            .unwrap_err();
        assert!(!format!("{error:#}").contains(canary));
        assert!(
            !report
                .error_details
                .as_ref()
                .unwrap()
                .message
                .contains(canary)
        );
        let settlement = report.settlement.unwrap();
        Dispatcher::finalize_dispatch_report(&sink, &mut report, settlement).unwrap();
        assert!(
            !report
                .error_details
                .as_ref()
                .unwrap()
                .message
                .contains(canary)
        );
        let ready = aiperf_core::request_execution::measure::complete_request_report(
            &observer,
            &mut report,
        )
        .await
        .unwrap();
        assert_eq!(ready.settlement.terminal, ReplayTerminalStatus::Failed);
    }
}

#[test]
fn internal_read_timeout_reduces_retained_text_before_report_fast_path() {
    internal_timeout_text_body(true);
}

#[test]
fn internal_total_timeout_reduces_retained_text_before_report_fast_path() {
    internal_timeout_text_body(false);
}

fn internal_timeout_text_body(read_idle: bool) {
    for raw_enabled in [false, true] {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        drive_sim_body(clock.clone(), async {
            let sink = TransportSink::new_multi_configured_with_connections(
            clock.clone(),
            clock.now_ns(),
            &["http://duplex.invalid".to_owned()],
            "m",
            crate::transports::http::sink::TransportSinkConfig {
                client: aiperf_core::transport_http_wire::config::ClientConfig {
                    read_idle_timeout_ns: read_idle.then_some(500_000_000),
                    total_timeout_ns: (!read_idle).then_some(500_000_000),
                    ..Default::default()
                },
                capture_raw: raw_enabled,
                ..Default::default()
            },
            Rc::new(ScriptedHttpConnectionManager {
                clock: clock.clone(),
                content_type: "application/json",
                chunks: vec![(0, Bytes::from_static(br#"{"object":"chat.completion","choices":[{"message":{"content":"retained"}}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#))],
                hold_open: true,
            }),
        )
        .unwrap();
            sink.set_retain_raw_responses(raw_enabled);
            let endpoint: Arc<dyn PreparedEndpoint> =
                aiperf_core::endpoints::EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
                        aiperf_core::endpoints::RawEndpointConfig::default(),
                    )
                    .unwrap()
                    .into();
            let mut request = collect_request(None, None);
            request.streaming = false;
            request.response_capture = ResponseCapture::TextOnly;
            let uuid = request.uuid;
            let observer = NativeMetricsObserver::new(
                sink.clock.clone(),
                sink.start_ns.get(),
                MetricsConfig::default(),
            );
            observer.on_arrival(uuid, 0, 2, 2);
            let mut report = test_report(uuid);
            report.demand.raw_exchange = raw_enabled;
            report.demand.ingest = IngestDemand::Snapshot;
            report.demand.response_capture = true;
            let result = sink
                .dispatch_prepared_endpoint_collect_record_with_hooks_for_session(
                    request,
                    endpoint.clone(),
                    "m",
                    EndpointDispatchHooks::new(
                        &observer,
                        &|_| {},
                        None,
                        TurnDataPolicy::ordinary(),
                    ),
                    &mut report,
                )
                .await
                .unwrap();
            assert_eq!(result.outcome.response_text, "retained");
            assert_eq!(result.outcome.completion_tokens, Some(2));
            assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
            assert_eq!(
                report.error_details.as_ref().unwrap().kind,
                ErrorKind::Timeout
            );
            let settlement = report.settlement.unwrap();
            Dispatcher::finalize_dispatch_report(&sink, &mut report, settlement).unwrap();
            let ready = aiperf_core::request_execution::measure::complete_request_report(
                &observer,
                &mut report,
            )
            .await
            .unwrap();
            assert_eq!(ready.ingest.unwrap().usage.total_tokens, Some(5));
            if let Some(exchange) = ready.exchange {
                let [Response::Text(response)] = exchange.record.responses.as_slice() else {
                    panic!("retained native response missing");
                };
                assert!(!response.text.is_empty());
                assert_eq!(response.text.as_bytes(), response.body.as_ref());
            } else {
                assert!(!raw_enabled);
            }
            assert_eq!(clock.now_ns(), 500_000_000);
        });
    }
}

#[test]
fn interrupted_request_only_raw_error_preserves_native_and_transport_diagnostics() {
    for case in [
        "request_only",
        "ended",
        "headers",
        "frame",
        "transport_error",
        "diagnostic",
        "empty_payload",
    ] {
        let sink = collect_sink("http://unused.invalid");
        let mut report = test_report(uuid::Uuid::new_v4());
        report.data_policy = Some(TurnDataPolicy::ordinary());
        report.begin_response_capture().unwrap();
        let mut record = RequestRecord::started(sink.start_ns.get() + 10);
        match case {
            "ended" => record.end_ns = Some(sink.start_ns.get() + 15),
            "headers" => record.status = Some(200),
            "frame" => record.responses.push(Response::Sse(SseMessage::parse(
                "data: partial",
                sink.start_ns.get() + 15,
            ))),
            "transport_error" => {
                record.error = Some(ErrorDetails::cancelled("producer cancellation"));
            }
            "diagnostic" => {
                report.error_details = Some(ErrorDetails::cancelled("producer cancellation"));
            }
            _ => {}
        }
        report
            .capture_exchange(RawRequestExchange {
                request_payload: if case == "empty_payload" {
                    Bytes::new()
                } else {
                    Bytes::from_static(b"{}")
                },
                record,
            })
            .unwrap();
        sink.finalize_http_report(
            &mut report,
            OperationSettlement {
                terminal: ReplayTerminalStatus::Canceled,
                at_ns: 20,
            },
        )
        .unwrap();
        let native_message = if matches!(case, "transport_error" | "diagnostic") {
            "producer cancellation"
        } else {
            "HTTP operation cancelled"
        };
        assert_eq!(
            report.error_details.as_ref().unwrap().message,
            native_message,
            "native diagnostic: {case}"
        );
        let ReportPayload::Captured(exchange) = report.exchange() else {
            panic!("retained exchange missing: {case}");
        };
        let expected = (case != "request_only").then(|| ErrorDetails::cancelled(native_message));
        assert_eq!(exchange.record.error, expected, "raw diagnostic: {case}");
        let end_ns = sink.start_ns.get() + 20;
        assert_eq!(
            exchange.record.end_ns,
            (case != "request_only").then_some(end_ns),
            "raw completion: {case}"
        );
        assert_eq!(
            report.native_response.as_ref().unwrap().end_ns,
            Some(end_ns)
        );
        if case == "request_only" {
            assert_eq!(exchange.record.cancellation_ns, Some(end_ns));
        }
    }
}

#[test]
fn interrupted_non_success_text_export_keeps_original_partial_bytes() {
    let sink = collect_sink("http://unused.invalid");
    let mut report = test_report(uuid::Uuid::new_v4());
    report.data_policy = Some(TurnDataPolicy::ordinary());
    report.begin_response_capture().unwrap();
    let mut record = RequestRecord::started(sink.start_ns.get() + 10);
    record.status = Some(500);
    record.responses.push(Response::Text(
        aiperf_core::model::exchange::measure::TextResponse {
            perf_ns: sink.start_ns.get() + 15,
            content_type: Some("text/plain".to_owned()),
            body: Bytes::from_static(b"partial upstream failure"),
            text: String::new(),
        },
    ));
    report
        .capture_exchange(RawRequestExchange {
            request_payload: Bytes::new(),
            record,
        })
        .unwrap();
    sink.finalize_http_report(
        &mut report,
        OperationSettlement {
            terminal: ReplayTerminalStatus::Canceled,
            at_ns: 20,
        },
    )
    .unwrap();
    let ReportPayload::Captured(exchange) = report.exchange() else {
        panic!("original exchange missing");
    };
    let [Response::Text(response)] = exchange.record.responses.as_slice() else {
        panic!("original response missing");
    };
    assert_eq!(response.text.as_bytes(), response.body.as_ref());
    assert_eq!(response.text, "partial upstream failure");
}

#[tokio::test(flavor = "current_thread")]
async fn held_input_report_does_not_hold_captured_reply_or_next_http_operation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let base = crate::kernel::test_util::spawn_mock().await;
            let (accounting, started_rx, release_tx) =
                crate::kernel::test_util::gated_input_accounting();
            let sink = collect_sink(&base).with_optional_token_accounting(Some(accounting));
            let endpoint = prepared_streaming("chat");
            let observer = NativeMetricsObserver::new(
                sink.clock.clone(),
                sink.start_ns.get(),
                MetricsConfig::default(),
            );
            let mut request = collect_request(None, None);
            request.response_capture = ResponseCapture::Auto;
            request.is_final_turn = false;
            let uuid = request.uuid;
            observer.on_arrival(uuid, 0, request.input_length, request.max_output_tokens);
            let mut report = PendingRequestReport::new(
                uuid,
                ReportDemand {
                    ingest: IngestDemand::Snapshot,
                    raw_exchange: true,
                    response_capture: true,
                },
                test_control_policy(),
            );
            let operation = sink
                .dispatch_prepared_endpoint_collect_record_with_hooks_for_session(
                    request,
                    endpoint.clone(),
                    "m",
                    EndpointDispatchHooks::new(
                        &observer,
                        &|_| {},
                        None,
                        TurnDataPolicy::ordinary(),
                    ),
                    &mut report,
                )
                .await
                .unwrap();
            assert_eq!(operation.outcome.terminal, ReplayTerminalStatus::Completed);
            assert!(
                operation
                    .outcome
                    .model_response
                    .client_output_tokens
                    .is_some()
            );
            let original = report.settlement.unwrap();
            assert_eq!(original.at_ns, sink.relative_ns(operation.outcome.end_ns));
            assert!(observer.is_response_settled(uuid));
            assert!(matches!(report.counts, RequestTokenCounts::Pending(_)));
            assert!(matches!(
                started_rx.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Empty)
            ));
            let mut tail = Box::pin(
                aiperf_core::request_execution::measure::complete_request_report(
                    &observer,
                    &mut report,
                ),
            );
            assert!(
                std::future::poll_fn(|cx| Poll::Ready(tail.as_mut().poll(cx)))
                    .await
                    .is_pending()
            );
            started_rx
                .recv_timeout(Duration::from_secs(30))
                .expect("ordinary report is held in actual input accounting");

            let next = collect_request(None, None);
            let next_uuid = next.uuid;
            observer.on_arrival(next_uuid, 0, next.input_length, next.max_output_tokens);
            let mut next_report = test_report(next_uuid);
            let next_operation = sink
                .dispatch_prepared_endpoint_collect_record_with_hooks_for_session(
                    next,
                    endpoint.clone(),
                    "m",
                    EndpointDispatchHooks::new(
                        &observer,
                        &|_| {},
                        None,
                        TurnDataPolicy::ordinary(),
                    ),
                    &mut next_report,
                )
                .await
                .unwrap();
            assert_eq!(
                next_operation.outcome.terminal,
                ReplayTerminalStatus::Completed
            );
            assert!(next_operation.outcome.end_ns >= operation.outcome.end_ns);

            release_tx.send(()).unwrap();
            let ready = tail.await.unwrap();
            assert_eq!(ready.settlement, original);
            assert_eq!(ready.ingest.as_ref().unwrap().end_ns, original.at_ns);
            assert_eq!(
                ready.exchange.as_ref().unwrap().record.end_ns,
                Some(operation.outcome.end_ns)
            );
            assert!(!ready.exchange.as_ref().unwrap().request_payload.is_empty());
            assert_eq!(
                ready.response.as_ref().unwrap().flat_response_text,
                operation.outcome.response_text
            );
            release_tx.send(()).unwrap();
            aiperf_core::request_execution::measure::complete_request_report(
                &observer,
                &mut next_report,
            )
            .await
            .unwrap();
        })
        .await;
}

struct NoPreSendTokenizerProbe {
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl aiperf_core::model::exchange::TextTokenizer for NoPreSendTokenizerProbe {
    fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(text.chars().map(u32::from).collect())
    }

    fn decode(&self, _: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(String::new())
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        "no-pre-send-tokenizer-probe"
    }

    fn has_dynamic_chat_template(&self) -> bool {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        true
    }

    fn apply_chat_template(
        &self,
        _: &[serde_json::Value],
        _: bool,
    ) -> aiperf_core::model::exchange::TokenizerResult<Option<Vec<u32>>> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.encode("fixture").map(Some)
    }
}

#[tokio::test(flavor = "current_thread")]
async fn raw_disabled_input_counts_survive_success_cancel_and_failed_preparation() {
    tokio::task::LocalSet::new()
        .run_until(raw_disabled_input_counts_body(false))
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn no_tokenizer_work_before_send_or_failure_report() {
    tokio::task::LocalSet::new()
        .run_until(raw_disabled_input_counts_body(true))
        .await;
}

async fn raw_disabled_input_counts_body(tripwire: bool) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut inputs = Vec::new();
    for scenario in ["success", "cancel", "prepare-error"] {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let received_calls = Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
        let server_calls = calls.clone();
        let server_received_calls = received_calls.clone();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let completes = scenario == "success";
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 8192];
            let _ = socket.read(&mut request).await.unwrap();
            server_received_calls.store(
                server_calls.load(std::sync::atomic::Ordering::SeqCst),
                std::sync::atomic::Ordering::SeqCst,
            );
            socket.write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n").await.unwrap();
            if completes {
                socket.write_all(b"data: [DONE]\n\n").await.unwrap();
            } else {
                let mut closed = [0_u8; 1];
                assert_eq!(
                    socket.read(&mut closed).await.unwrap(),
                    0,
                    "dropping the HTTP future closes its dirty lease"
                );
            }
        });
        let (mut sink, reference) = chat_sink_and_reference(&base);
        sink.capture_request_payload = false;
        sink.set_retain_raw_responses(false);
        let tokenizer: Arc<dyn aiperf_core::model::exchange::TextTokenizer> = if tripwire {
            Arc::new(NoPreSendTokenizerProbe {
                calls: calls.clone(),
            })
        } else {
            Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer)
        };
        let sink = sink.with_optional_token_accounting(Some(
            aiperf_core::request_execution::token_accounting::RecordTokenAccounting::endpoint(
                tokenizer, tripwire,
            ),
        ));
        // Capability discovery belongs to setup, before a credit is issued.
        calls.store(0, std::sync::atomic::Ordering::SeqCst);
        let mut turn = chat_capture_turn(reference, "raw-off", true, ResponseCapture::Auto);
        if scenario == "prepare-error" {
            turn.request
                .headers
                .insert("bad\nname".into(), "value".into());
        }
        let uuid = turn.request.uuid;
        let observer = NativeMetricsObserver::new(
            sink.clock.clone(),
            sink.start_ns.get(),
            MetricsConfig::default(),
        );
        observer.on_arrival(
            uuid,
            0,
            turn.request.input_length,
            turn.request.max_output_tokens,
        );
        let mut report = PendingRequestReport::new(
            uuid,
            ReportDemand {
                ingest: IngestDemand::Snapshot,
                raw_exchange: false,
                response_capture: false,
            },
            test_control_policy(),
        );
        let first = tokio::sync::Notify::new();
        if scenario == "cancel" {
            {
                let callback = |_| first.notify_one();
                let operation = sink.dispatch_collect(turn, &observer, &callback, &mut report);
                tokio::pin!(operation);
                tokio::select! {
                    result = &mut operation => panic!("partial operation completed before cancellation: {result:?}"),
                    () = first.notified() => {}
                }
            }
            assert!(
                matches!(report.counts, RequestTokenCounts::Pending(_)),
                "canonical input work outlived the dropped wire future"
            );
            assert!(
                report.exchange_mut().unwrap().request_payload.is_empty(),
                "no raw payload supplied the missing count inputs"
            );
            let settlement = OperationSettlement {
                terminal: ReplayTerminalStatus::Canceled,
                at_ns: sink.relative_ns(sink.clock.now_ns()),
            };
            Dispatcher::finalize_dispatch_report(&sink, &mut report, settlement).unwrap();
        } else {
            let operation = sink
                .dispatch_collect(turn, &observer, &|_| {}, &mut report)
                .await;
            if scenario == "success" {
                assert_eq!(
                    operation.unwrap().outcome.terminal,
                    ReplayTerminalStatus::Completed
                );
            } else {
                assert!(operation.is_err());
            }
            let settlement = report.settlement.unwrap();
            Dispatcher::finalize_dispatch_report(&sink, &mut report, settlement).unwrap();
        }
        if tripwire {
            assert_eq!(
                calls.load(std::sync::atomic::Ordering::SeqCst),
                0,
                "tokenizer callbacks ran before report-only resolution: {scenario}"
            );
            if scenario != "prepare-error" {
                assert_eq!(
                    received_calls.load(std::sync::atomic::Ordering::SeqCst),
                    0,
                    "tokenizer callbacks ran before the server received the request"
                );
            }
        }
        let original = report.settlement.unwrap();
        aiperf_core::request_execution::measure::freeze_request_report(
            &observer,
            &mut report,
            original,
        )
        .unwrap();
        let ready = aiperf_core::request_execution::measure::complete_request_report(
            &observer,
            &mut report,
        )
        .await
        .unwrap();
        assert_eq!(ready.settlement, original);
        assert!(ready.exchange.is_none());
        let ingest = ready.ingest.unwrap();
        assert!(ingest.tokens.input.is_some_and(|count| count > 0));
        if tripwire {
            assert!(
                calls.load(std::sync::atomic::Ordering::SeqCst) > 0,
                "the tripwire must observe actual post-transport accounting"
            );
        }
        inputs.push(ingest.tokens.input);
        if scenario != "prepare-error" {
            assert_eq!(
                ingest.tokens.output,
                Some(7),
                "the same job counts actual original partial content"
            );
            server.await.unwrap();
        } else {
            // No response frames were received: output is not measured (absent),
            // not a measured zero, and no tokenizer result exists to replace it.
            assert_eq!(ingest.token_frame_count, 0);
            assert_eq!(ingest.tokens.output, None);
            server.abort();
        }
    }
    assert!(
        inputs.windows(2).all(|pair| pair[0] == pair[1]),
        "success, interruption and preparation failure count the same canonical input"
    );
}

#[test]
fn virtual_replay_preserves_full_width_usage_original_time_and_owned_count_inputs() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(clock.clone(), async {
        let endpoint = prepared_streaming("chat");
        let sink = TransportSink::new(clock.clone(), 100, "http://unused.invalid", "m", false)
            .with_optional_token_accounting(Some(
                aiperf_core::request_execution::token_accounting::RecordTokenAccounting::endpoint(
                    Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
                    false,
                ),
            ));
        let observer = NativeMetricsObserver::new(clock, 100, MetricsConfig::default());
        let uuid = uuid::Uuid::new_v4();
        observer.on_arrival(uuid, 0, 3, 2);
        let usage = u64::from(u32::MAX) + 17;
        let mut record = RequestRecord::started(110);
        record.end_ns = Some(140);
        record.status = Some(200);
        record.responses.push(Response::Sse(SseMessage::parse(
            &format!(
                "data: {}",
                serde_json::json!({
                    "object":"chat.completion.chunk",
                    "choices":[{"delta":{"content":"credential"}}],
                    "usage":{"prompt_tokens":usage,"completion_tokens":usage}
                })
            ),
            120,
        )));
        record.secret_values =
            aiperf_core::model::exchange::redact::SecretValues::new(["credential".into()]);
        let reference = PreparedEndpointReference {
            key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
            endpoint_id: EndpointId::new("chat").unwrap(),
        };
        let mut report = PendingRequestReport::new(
            uuid,
            ReportDemand {
                ingest: IngestDemand::Snapshot,
                raw_exchange: true,
                response_capture: true,
            },
            test_control_policy(),
        );
        let operation = sink
            .replay_collected_record(
                RecordReplayRequest {
                    uuid,
                    endpoint: &reference,
                    model: "m",
                    request_body: None,
                    request_path: "/fixture",
                    record,
                },
                endpoint.clone(),
                140,
                &observer,
                3,
                &mut report,
            )
            .await
            .unwrap();
        assert_eq!(operation.outcome.prompt_tokens, Some(usage));
        assert_eq!(operation.outcome.completion_tokens, Some(usage));
        assert_eq!(
            (operation.outcome.start_ns, operation.outcome.end_ns),
            (110, 140)
        );
        assert!(!operation.outcome.response_text.contains("credential"));
        assert_eq!(operation.outcome.model_response.client_output_tokens, None);
        assert!(matches!(report.counts, RequestTokenCounts::Pending(_)));
        let ready = aiperf_core::request_execution::measure::complete_request_report(
            &observer,
            &mut report,
        )
        .await
        .unwrap();
        assert_eq!(ready.settlement.at_ns, 40);
        let ingest = ready.ingest.unwrap();
        assert_eq!(ingest.end_ns, 40);
        assert_eq!(ingest.usage.completion_tokens, Some(usage));
        assert_eq!(
            ingest.tokens.output,
            Some(10),
            "client count used original provider text"
        );
        assert_eq!(
            ready.response.unwrap().model_response.client_output_tokens,
            None
        );
    });
}
