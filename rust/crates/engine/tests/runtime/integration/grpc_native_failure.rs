// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native failed gRPC connection input accounting.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::RealClock;
use aiperf_core::endpoints::{
    EndpointRegistry, PreparedEndpointTable, PreparedRequest, RawCapturePolicy, RawEndpointConfig,
    models::{Media, Turn},
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::dispatch::{
    Dispatcher, IngestDemand, OperationControlPolicy, PendingRequestReport, PreparedGrpcDispatch,
    PreparedTurn, ReportDemand, Request, RequestTokenCounts,
};
use aiperf_core::request_execution::token_accounting::RecordTokenAccounting;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use bytes::Bytes;
use uuid::Uuid;
use {
    aiperf_engine::transports::grpc::sink::GrpcTransportSink,
    aiperf_engine::transports::grpc::sink::GrpcTransportSinkConfig,
};

#[tokio::test]
async fn riva_asr_wire_failure_emits_no_client_input_callback() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let held = tokio::net::TcpSocket::new_v4().unwrap();
            held.bind("127.0.0.1:0".parse().unwrap()).unwrap();
            let url = format!("grpc://{}", held.local_addr().unwrap());
            for (name, expected_callbacks) in [("riva_asr", 0), ("kserve_v2_infer", 1)] {
                let id = EndpointId::new(name).unwrap();
                let endpoint = EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(&id, RawEndpointConfig::default())
                    .unwrap();
                let mut table = PreparedEndpointTable::new();
                let key = table.push(endpoint).unwrap();
                let table = Rc::new(table);
                let config = GrpcTransportSinkConfig::default();
                let capture_raw = config.capture_raw;
                let sink = GrpcTransportSink::new(
                    RealClock::new(),
                    0,
                    std::slice::from_ref(&url),
                    "model",
                    config,
                )
                .unwrap()
                .with_prepared_endpoints(table.clone())
                .unwrap()
                .with_optional_token_accounting(Some(
                    RecordTokenAccounting::endpoint(
                        std::sync::Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
                        false,
                    ),
                ));
                let mut turn = slow_turn(key, id);
                turn.request.streaming = false;
                turn.request.input_length = 999;
                let observer = TokenRecordingObserver::default();
                let mut report = pending_report(turn.request.uuid, capture_raw);
                let result = sink
                    .dispatch_prepared_grpc_collect(
                        prepared_dispatch(
                            table.as_ref(),
                            key,
                            turn,
                            RawCapturePolicy::from(capture_raw),
                        ),
                        &observer,
                        &|_| {},
                        &mut report,
                    )
                    .await
                    .unwrap();
                finish_test_report(&observer, &mut report).await;
                assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
                assert_eq!(observer.admits.get(), 1);
                assert_eq!(observer.input_callbacks.get(), expected_callbacks, "{name}");
            }
        })
        .await;
}

fn pending_report(uuid: Uuid, capture_raw: bool) -> PendingRequestReport {
    let mut report = PendingRequestReport::new(
        uuid,
        ReportDemand {
            ingest: IngestDemand::None,
            raw_exchange: capture_raw,
            response_capture: true,
        },
        OperationControlPolicy {
            context_overflow_substrings: Arc::from([]),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        },
    );
    report.data_policy = Some(aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary());
    report
}

async fn finish_test_report(observer: &dyn RequestObserver, report: &mut PendingRequestReport) {
    let pending = std::mem::replace(&mut report.counts, RequestTokenCounts::NotRequested);
    let counts = match pending {
        RequestTokenCounts::Pending(counts) => Some(counts.resolve().await.unwrap()),
        RequestTokenCounts::Ready(counts) => Some(counts),
        RequestTokenCounts::NotRequested => None,
    };
    if let Some(counts) = counts {
        if let Some(visible) = counts.visible {
            observer.on_visible_output_tokens(report.uuid, visible.output, visible.reasoning);
        }
        if let Some(input) = counts.input {
            observer.on_input_tokens(report.uuid, input);
        }
        report.counts = RequestTokenCounts::Ready(counts);
    }
    if let Some(settlement) = report.settlement {
        observer.on_terminal_at(report.uuid, settlement.terminal, settlement.at_ns);
    }
}

#[derive(Default)]
struct TokenRecordingObserver {
    output_tokens: Cell<u64>,
    admits: Cell<usize>,
    input_callbacks: Cell<usize>,
}

impl RequestObserver for TokenRecordingObserver {
    fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: Uuid, _: i64, _: usize) {
        self.admits.set(self.admits.get() + 1);
    }
    fn on_input_tokens(&self, _: Uuid, _: Option<usize>) {
        self.input_callbacks.set(self.input_callbacks.get() + 1);
    }
    fn on_token(&self, _: Uuid, _: i64) {}
    fn on_output_tokens(&self, _: Uuid, _: i64, tokens: u64) {
        self.output_tokens
            .set(self.output_tokens.get().saturating_add(tokens));
    }
    fn on_terminal(
        &self,
        _: Uuid,
        _: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
    ) {
    }
}

/// Materialize the endpoint-owned bytes and response decoder at the same
/// worker-local seam used by production gRPC dispatch.
fn prepared_dispatch(
    table: &PreparedEndpointTable,
    key: EndpointKey,
    mut turn: PreparedTurn,
    capture: RawCapturePolicy,
) -> PreparedGrpcDispatch {
    let endpoint = table.get(key).expect("fixture prepared endpoint");
    let turns = match endpoint.descriptor().id {
        "riva_asr" => vec![Turn {
            audios: vec![Media::new(vec!["AQI=".to_string()])],
            ..Turn::default()
        }],
        "sglang_runtime_v1_generate" => vec![Turn {
            raw_token_ids: Some(vec![1]),
            max_tokens: None,
            ..Turn::default()
        }],
        "sglang_runtime_v1_text_generate" | "kserve_v2_infer" => vec![Turn {
            texts: vec![Media::new(vec!["prompt".to_string()])],
            max_tokens: None,
            ..Turn::default()
        }],
        "vllm_grpc_generate" => vec![Turn {
            texts: vec![Media::new(vec!["prompt".to_string()])],
            max_tokens: Some(8),
            ..Turn::default()
        }],
        endpoint_id => panic!("fixture has no byte-native turn for {endpoint_id}"),
    };
    let request = PreparedRequest::new(
        &turn.model,
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        turn.request.x_correlation_id.as_deref(),
        None,
    );
    let body = endpoint
        .format_payload(&request)
        .expect("fixture endpoint payload");
    turn.request.body = Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
        body.materialize_standalone().expect("fixture body wire"),
    ));
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            turn.request.uuid,
            capture,
        )
        .expect("fixture byte-native gRPC operation");
    PreparedGrpcDispatch::new(turn, operation)
}

fn slow_turn(key: EndpointKey, endpoint_id: EndpointId) -> PreparedTurn {
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "s".to_string(),
        responses_continuation_keys: None,
        request: Request {
            uuid: Uuid::new_v4(),
            input_length: 1,
            max_output_tokens: 4,
            prompt_text: None,
            body: Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                Bytes::new(),
            )),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: Some("c".to_string()),
            is_final_turn: true,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            image_count: None,
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        },
        model: "model".to_string(),
        endpoint: aiperf_core::request_execution::dispatch::PreparedEndpointBinding::Prepared(
            PreparedEndpointReference { key, endpoint_id },
        ),
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
        endpoint_aware: true,
        allows_response_chaining: true,
    }
}
