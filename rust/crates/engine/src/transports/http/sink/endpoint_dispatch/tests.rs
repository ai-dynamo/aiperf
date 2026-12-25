// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owner-local unit controls.

mod report_split;

fn mark_received_status_settled(
    observer: &dyn RequestObserver,
    uuid: uuid::Uuid,
    has_received_status: bool,
) {
    if has_received_status {
        observer.on_response_settled(uuid);
    }
}

#[test]
fn received_status_settles_the_response_but_transport_failure_does_not() {
    let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    let observer = aiperf_results::metrics::observer::NativeMetricsObserver::new(
        clock,
        0,
        aiperf_core::model::metrics::MetricsConfig::default(),
    );
    for (id, received) in [(200_u128, true), (503, true), (1, false)] {
        let uuid = uuid::Uuid::from_u128(id);
        observer.on_arrival(uuid, 0, 1, 1);
        mark_received_status_settled(&observer, uuid, received);
        assert_eq!(observer.is_response_settled(uuid), received);
    }
}

use super::*;
use crate::transports::endpoint_binding::decode_sse_response;
use aiperf_core::clock::Clock;
use aiperf_core::clock::drive_sim_body;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::dispatch::ObservedLoadReport;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::reduce::absorb_usage;
use axum::{
    Router,
    body::Bytes,
    extract::State,
    http::{HeaderMap, header},
    response::{IntoResponse, Json, Response as AxumResponse},
    routing::post,
};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use {aiperf_core::endpoints::PreparedEndpoint, aiperf_core::endpoints::PreparedEndpointTable};
use {aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::Phase};
use {
    aiperf_core::request_execution::dispatch::DispatchResult,
    aiperf_core::request_execution::dispatch::PreparedEndpointBinding,
    aiperf_core::request_execution::dispatch::PreparedTurn,
};

use aiperf_results::metrics::observer::NativeMetricsObserver;
use {
    aiperf_core::request_execution::dispatch::Dispatcher,
    aiperf_core::request_execution::dispatch::IngestDemand,
    aiperf_core::request_execution::dispatch::MeasuredContext,
    aiperf_core::request_execution::dispatch::OperationControlPolicy,
    aiperf_core::request_execution::dispatch::ReportDemand,
};

#[test]
fn authored_identity_probe_does_not_materialize_id_free_views() {
    use aiperf_core::model::exchange::transport::body_views::{BodyChunks, PinnedBody, WireBody};

    struct Chunks(Vec<Bytes>);
    impl BodyChunks for Chunks {
        fn chunk_count(&self) -> usize {
            self.0.len()
        }
        fn chunk(&self, index: usize) -> &[u8] {
            &self.0[index]
        }
    }

    for (wire, expected) in [
        (
            br#"{"input":[{"content":"plain media payload"}]}"#.as_slice(),
            None,
        ),
        (
            br#"{"previous_response_id":"resp-authored","input":[]}"#,
            Some("resp-authored"),
        ),
        (
            br#"{"previous\u005fresponse_id":"resp-authored","input":[]}"#,
            Some("resp-authored"),
        ),
    ] {
        for width in 1..=wire.len() {
            let body = WireBody::Views(
                PinnedBody::new(Arc::new(Chunks(
                    wire.chunks(width).map(Bytes::copy_from_slice).collect(),
                )))
                .unwrap(),
            );
            let mut cache = None;
            assert_eq!(
                authored_responses_id(&mut cache, &body).as_deref(),
                expected
            );
            assert_eq!(cache.is_some(), expected.is_some(), "chunk width {width}");
        }
    }
}

fn test_control_policy() -> OperationControlPolicy {
    OperationControlPolicy {
        context_overflow_substrings: Arc::from([]),
        classify_context_overflow: |_, _| false,
    }
}

fn test_report(uuid: uuid::Uuid) -> PendingRequestReport {
    PendingRequestReport::new(
        uuid,
        ReportDemand {
            ingest: IngestDemand::None,
            raw_exchange: true,
            response_capture: false,
        },
        test_control_policy(),
    )
}

/// Fixture-only join retaining the actual exchange without cloning frames.
#[derive(Debug)]
enum TestExchange {
    Pending(Box<PendingRequestReport>),
    Ready(Box<RawRequestExchange>),
}

#[derive(Debug)]
struct TestCollectedReport {
    outcome: TurnDispatchOutcome,
    provider_origin: Option<ProviderDispatchOrigin>,
    exchange: TestExchange,
    native_response: NativeResponseMetadata,
}

impl TestCollectedReport {
    fn exchange(&self) -> &RawRequestExchange {
        match &self.exchange {
            TestExchange::Ready(exchange) => exchange,
            TestExchange::Pending(report) => match report.exchange() {
                ReportPayload::Captured(exchange) => exchange,
                _ => panic!("fixture requested captured exchange"),
            },
        }
    }

    fn record(&self) -> &RequestRecord {
        &self.exchange().record
    }
    fn request_payload(&self) -> &Bytes {
        &self.exchange().request_payload
    }
}

async fn emit_test_report(observer: &dyn RequestObserver, report: &mut PendingRequestReport) {
    let counts = match std::mem::replace(&mut report.counts, RequestTokenCounts::NotRequested) {
        RequestTokenCounts::NotRequested => None,
        RequestTokenCounts::Ready(counts) => Some(counts),
        RequestTokenCounts::Pending(counts) => Some(counts.resolve().await.unwrap()),
    };
    if let Some(counts) = counts {
        if let Some(visible) = counts.visible {
            observer.on_visible_output_tokens(report.uuid, visible.output, visible.reasoning);
        }
        if let Some(input) = counts.input {
            observer.on_input_tokens(report.uuid, input);
        }
    }
    if let Some(settlement) = report.settlement {
        observer.on_terminal_at(report.uuid, settlement.terminal, settlement.at_ns);
    }
}

fn join_test_report(
    result: Result<DispatchResult>,
    mut report: PendingRequestReport,
) -> Result<TestCollectedReport> {
    let result = result?;
    let native_response = report
        .native_response
        .take()
        .expect("settled response metadata");
    Ok(TestCollectedReport {
        outcome: result.outcome,
        provider_origin: result.provider_origin,
        exchange: TestExchange::Pending(Box::new(report)),
        native_response,
    })
}

impl TransportSink {
    fn reduce_test_report<A, B>(
        &self,
        input: RecordReduction<'_, A, B>,
        record: &RequestRecord,
        report: &mut PendingRequestReport,
    ) -> Result<ReducedRecord>
    where
        A: RuntimeEndpointAdapter + ?Sized,
        B: HttpEndpointBinding,
    {
        // Pass the sent body by wire view: the accounting seam decodes it
        // in place, so neither arm copies the body to contiguous bytes.
        let sent_body = match &input.sent_body {
            CanonicalSentBody::Bytes(bytes) => Bytes::copy_from_slice(bytes).into(),
            CanonicalSentBody::Wire(body) => (*body).clone(),
        };
        self.prepare_canonical_input(
            input.uuid,
            input.input_length,
            sent_body,
            input.endpoint,
            // This reduction helper carries no per-model accounting table, so
            // the empty wire model selects the run default, exactly as an
            // unlisted model does in production.
            "",
            report,
        );
        let reduced = self.reduce_collected_record(input, record)?;
        if let RequestTokenCounts::Pending(counts) = &mut report.counts {
            counts.set_response(&reduced.model_response)?;
        }
        report.freeze_control(
            reduced
                .invalid_result_error
                .as_ref()
                .or(record.error.as_ref()),
        )?;
        report.freeze_settlement(OperationSettlement {
            terminal: reduced.terminal,
            at_ns: self.relative_ns(reduced.end_ns),
        })?;
        Ok(reduced)
    }

    async fn collect_test_report(
        &self,
        req: Request,
        endpoint: Arc<dyn PreparedEndpoint>,
        model: &str,
        hooks: EndpointDispatchHooks<'_>,
    ) -> Result<TestCollectedReport> {
        self.collect_session_test_report(req, endpoint, model, None, None, hooks)
            .await
    }

    async fn collect_session_test_report(
        &self,
        req: Request,
        endpoint: Arc<dyn PreparedEndpoint>,
        model: &str,
        session: Option<&str>,
        parent: Option<&str>,
        hooks: EndpointDispatchHooks<'_>,
    ) -> Result<TestCollectedReport> {
        let mut report = test_report(req.uuid);
        report.demand.raw_exchange = hooks.data_policy.retain_raw_exchange();
        let observer = hooks.observer;
        let result = self
            .dispatch_prepared_endpoint_collect_record_with_hooks_for_session(
                req,
                endpoint,
                model,
                hooks.with_session(session, parent),
                &mut report,
            )
            .await;
        emit_test_report(observer, &mut report).await;
        join_test_report(result, report)
    }
    async fn replay_test_report(
        &self,
        observer: &NativeMetricsObserver,
        request: RecordReplayRequest<'_>,
        context: &MeasuredContext,
    ) -> Result<TestCollectedReport> {
        let uuid = request.uuid;
        let mut report = test_report(uuid);
        aiperf_core::request_execution::measure::begin_measured_request(observer, uuid, context);
        let result = self
            .replay_record(observer, request, context.input_length, &mut report)
            .await;
        self.complete_test_report(observer, result, report).await
    }

    async fn measured_test_report(
        &self,
        observer: &NativeMetricsObserver,
        turn: PreparedTurn,
        context: &MeasuredContext,
        first: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
    ) -> Result<TestCollectedReport> {
        let uuid = turn.request.uuid;
        let mut report = test_report(uuid);
        aiperf_core::request_execution::measure::begin_measured_request(observer, uuid, context);
        let result = self
            .dispatch_collect_streaming(turn, observer, first, responses, &mut report)
            .await;
        self.complete_test_report(observer, result, report).await
    }

    async fn complete_test_report(
        &self,
        observer: &NativeMetricsObserver,
        result: Result<DispatchResult>,
        mut report: PendingRequestReport,
    ) -> Result<TestCollectedReport> {
        result
            .as_ref()
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let metadata = report.native_response.take().expect("response metadata");
        report.native_response = Some(metadata.clone());
        let ready =
            aiperf_core::request_execution::measure::complete_request_report(observer, &mut report)
                .await?;
        let exchange = ready.exchange.expect("fixture requested raw exchange");
        let result = result?;
        Ok(TestCollectedReport {
            outcome: result.outcome,
            provider_origin: result.provider_origin,
            exchange: TestExchange::Ready(Box::new(exchange)),
            native_response: metadata,
        })
    }
}

/// Content, usage-only chunk, `[DONE]`, and close at distinct instants:
/// the raw-response end counts the last SSE message whatever it carries,
/// and stream setup is the 2xx header instant.
#[test]
fn http_trace_ends_at_the_last_raw_response_and_acks_only_2xx_headers() {
    let mut record = RequestRecord {
        start_ns: 1_000,
        end_ns: Some(20_000),
        recv_start_ns: Some(3_000),
        status: Some(200),
        responses: vec![
            Response::Sse(SseMessage::parse(
                r#"data: {"choices":[{"delta":{"content":"hi"}}]}"#,
                8_000,
            )),
            Response::Sse(SseMessage::parse(
                r#"data: {"choices":[],"usage":{"completion_tokens":1}}"#,
                10_000,
            )),
            Response::Sse(SseMessage::parse("data: [DONE]", 12_000)),
        ],
        ..RequestRecord::default()
    };
    let trace = http_trace(&record);
    assert_eq!(trace.stream_setup_ns, Some(2_000));
    assert_eq!(trace.last_response_ns, Some(11_000));
    assert_eq!(trace.agentx_metadata_end_offset_ns, Some(11_000));

    // A 2xx stream that fails after its headers keeps the acknowledgement.
    record.error = Some(ErrorDetails::sse("stream reset by peer"));
    assert_eq!(http_trace(&record).stream_setup_ns, Some(2_000));

    record.responses.clear();
    assert_eq!(http_trace(&record).last_response_ns, None);

    // Non-2xx headers are neither an acknowledgement nor a response: a
    // drained error body leaves the end at the transport terminal.
    record.status = Some(503);
    record.responses = vec![Response::Sse(SseMessage::parse("data: overloaded", 4_000))];
    let trace = http_trace(&record);
    assert_eq!(trace.stream_setup_ns, None);
    assert_eq!(trace.last_response_ns, None);
}

#[test]
fn reference_end_distinguishes_drained_http_error_from_terminal_failure() {
    let mut record = RequestRecord {
        start_ns: 1_000,
        end_ns: Some(20_000),
        status: Some(200),
        error: Some(ErrorDetails::sse("named error before content")),
        ..Default::default()
    };
    assert_eq!(
        http_trace(&record).agentx_metadata_end_offset_ns,
        Some(19_000)
    );

    record.status = Some(503);
    record.error = Some(ErrorDetails::http(503, "overloaded"));
    record.reusable_connection = true;
    let trace = http_trace(&record);
    assert_eq!(trace.agentx_metadata_end_offset_ns, Some(0));
    assert_eq!(
        trace.last_response_end_ns(record.start_ns, None, 20_000),
        20_000
    );

    // An unread redirect or a body-read failure has a terminal observation,
    // even though non-2xx headers were received.
    record.reusable_connection = false;
    assert_eq!(
        http_trace(&record).agentx_metadata_end_offset_ns,
        Some(19_000)
    );
    record.error = Some(ErrorDetails::timeout());
    assert_eq!(
        http_trace(&record).agentx_metadata_end_offset_ns,
        Some(19_000)
    );

    record.status = None;
    record.error = Some(ErrorDetails::cancelled("cancelled before headers"));
    assert_eq!(
        http_trace(&record).agentx_metadata_end_offset_ns,
        Some(19_000)
    );
    record.end_ns = None;
    assert_eq!(http_trace(&record).agentx_metadata_end_offset_ns, Some(0));
}

/// Prepare a builtin streaming endpoint by its open ID.
fn prepared_streaming(endpoint_name: &str) -> Arc<dyn PreparedEndpoint> {
    aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new(endpoint_name).unwrap(),
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                ..aiperf_core::endpoints::RawEndpointConfig::default()
            },
        )
        .unwrap()
        .into()
}

#[derive(Clone)]
enum ResponsesScript {
    Completed {
        response_id: Option<String>,
    },
    CompletedWithStore {
        response_id: String,
    },
    Incomplete {
        response_id: String,
    },
    FinishedIncomplete {
        response_id: String,
        reason: String,
        event_type: &'static str,
    },
    NonStreaming {
        response: Value,
    },
    Frames(Vec<Value>),
    HttpError,
    Pending,
}

#[derive(Clone)]
struct ScriptedResponses {
    scripts: Arc<Mutex<VecDeque<ResponsesScript>>>,
    requests: Arc<Mutex<Vec<Value>>>,
}

fn responses_sse_data(value: Value) -> String {
    format!(
        "data: {}\n\n",
        serde_json::to_string(&value).expect("test event is serializable")
    )
}

fn completed_responses_stream(response_id: Option<&str>, store: bool) -> String {
    let mut created_response = serde_json::json!({
        "object": "response",
        "status": "in_progress",
    });
    let mut completed_response = serde_json::json!({
        "object": "response",
        "status": "completed",
        "usage": {
            "input_tokens": 3,
            "output_tokens": 1,
        },
    });
    if let Some(response_id) = response_id {
        created_response["id"] = Value::String(response_id.to_string());
        completed_response["id"] = Value::String(response_id.to_string());
    }
    if store {
        completed_response["store"] = Value::Bool(true);
    }
    [
        responses_sse_data(serde_json::json!({
            "type": "response.created",
            "response": created_response,
        })),
        responses_sse_data(serde_json::json!({
            "type": "response.output_text.delta",
            "delta": "answer",
        })),
        responses_sse_data(serde_json::json!({
            "type": "response.completed",
            "response": completed_response,
        })),
    ]
    .concat()
}

fn incomplete_responses_stream(response_id: &str) -> String {
    [
        responses_sse_data(serde_json::json!({
            "type": "response.created",
            "response": {
                "id": response_id,
                "object": "response",
                "status": "in_progress",
            },
        })),
        responses_sse_data(serde_json::json!({
            "type": "response.reasoning_text.delta",
            "delta": "think",
        })),
        responses_sse_data(serde_json::json!({
            "type": "response.output_text.delta",
            "delta": "partial",
        })),
        responses_sse_data(serde_json::json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "id": "msg_partial",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "raw_token_ids": [41, 42],
                "content": [{
                    "type": "output_text",
                    "text": "structured partial",
                    "annotations": [],
                }],
            },
        })),
    ]
    .concat()
}

async fn scripted_responses_handler(
    State(scripted): State<ScriptedResponses>,
    body: Bytes,
) -> AxumResponse {
    scripted
        .requests
        .lock()
        .expect("request captures mutex is not poisoned")
        .push(serde_json::from_slice(&body).expect("Responses request is JSON"));
    let script = scripted
        .scripts
        .lock()
        .expect("response scripts mutex is not poisoned")
        .pop_front()
        .expect("script available for every request");
    match script {
            ResponsesScript::Completed { response_id } => (
                [(header::CONTENT_TYPE, "text/event-stream")],
                completed_responses_stream(response_id.as_deref(), false),
            )
                .into_response(),
            ResponsesScript::CompletedWithStore { response_id } => (
                [(header::CONTENT_TYPE, "text/event-stream")],
                completed_responses_stream(Some(&response_id), true),
            )
                .into_response(),
            ResponsesScript::Incomplete { response_id } => (
                [(header::CONTENT_TYPE, "text/event-stream")],
                incomplete_responses_stream(&response_id),
            )
                .into_response(),
            ResponsesScript::FinishedIncomplete { response_id, reason, event_type } => (
                [(header::CONTENT_TYPE, "text/event-stream")],
                format!("{}{}", incomplete_responses_stream(&response_id), responses_sse_data(serde_json::json!({"type": event_type, "response": {"id": response_id, "object": "response", "status": "incomplete", "store": true, "incomplete_details": {"reason": reason}, "usage": {"input_tokens": 5, "output_tokens": 8}}}))),
            ).into_response(),
            ResponsesScript::NonStreaming { response } => Json(response).into_response(),
            ResponsesScript::Frames(frames) => (
                [(header::CONTENT_TYPE, "text/event-stream")],
                frames.into_iter().map(responses_sse_data).collect::<String>(),
            ).into_response(),
            ResponsesScript::HttpError => (
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "upstream error",
            )
                .into_response(),
            ResponsesScript::Pending => {
                futures::future::pending::<()>().await;
                panic!("a pending scripted response never completes")
            }
        }
}

async fn spawn_scripted_responses_mock(
    scripts: impl IntoIterator<Item = ResponsesScript>,
) -> (String, Arc<Mutex<Vec<Value>>>) {
    let requests = Arc::new(Mutex::new(Vec::new()));
    let scripted = ScriptedResponses {
        scripts: Arc::new(Mutex::new(scripts.into_iter().collect())),
        requests: requests.clone(),
    };
    let app = Router::new()
        .route("/v1/responses", post(scripted_responses_handler))
        .with_state(scripted);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test server");
    let address = listener.local_addr().expect("test server address");
    tokio::spawn(async move {
        axum::serve(listener, app)
            .await
            .expect("scripted Responses server exited");
    });
    (format!("http://{address}"), requests)
}

fn stored_responses_sink_and_reference(base: &str) -> (TransportSink, PreparedEndpointReference) {
    responses_sink_and_reference_with_config(base, true, true)
}

fn responses_sink_and_reference_with_streaming(
    base: &str,
    streaming: bool,
) -> (TransportSink, PreparedEndpointReference) {
    responses_sink_and_reference_with_config(base, streaming, false)
}

fn responses_sink_and_reference_with_config(
    base: &str,
    streaming: bool,
    store: bool,
) -> (TransportSink, PreparedEndpointReference) {
    responses_sink_and_reference_with_clock(
        base,
        streaming,
        store,
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
    )
}

fn responses_sink_and_reference_with_clock(
    base: &str,
    streaming: bool,
    store: bool,
    clock: Rc<dyn Clock>,
) -> (TransportSink, PreparedEndpointReference) {
    let endpoint_id = EndpointId::new("responses").expect("Responses endpoint id");
    let mut endpoints = PreparedEndpointTable::new();
    let key = endpoints
        .push(
            aiperf_core::endpoints::EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &aiperf_core::registry::registry_id::RegistryId::new("responses").unwrap(),
                    aiperf_core::endpoints::RawEndpointConfig {
                        streaming,
                        use_server_token_count: store,
                        extra: store.then(|| {
                            serde_json::Map::from_iter([("store".into(), Value::Bool(true))])
                        }),
                        ..aiperf_core::endpoints::RawEndpointConfig::default()
                    },
                )
                .unwrap(),
        )
        .expect("Responses endpoint is prepared");
    (
        TransportSink::new_multi_configured(
            clock.clone(),
            clock.now_ns(),
            std::slice::from_ref(&base.to_string()),
            "m",
            fixture_sink_config(),
        )
        .expect("Responses sink")
        .with_prepared_endpoints(Rc::new(endpoints)),
        PreparedEndpointReference { key, endpoint_id },
    )
}

fn responses_turn(
    endpoint: PreparedEndpointReference,
    session: &str,
    input: Value,
    is_final_turn: bool,
    cancel_after_ns: Option<i64>,
) -> PreparedTurn {
    responses_turn_with_store(
        endpoint,
        session,
        input,
        is_final_turn,
        cancel_after_ns,
        None,
    )
}

fn responses_turn_with_store(
    endpoint: PreparedEndpointReference,
    session: &str,
    input: Value,
    is_final_turn: bool,
    cancel_after_ns: Option<i64>,
    store: Option<Value>,
) -> PreparedTurn {
    responses_turn_with_streaming_and_store(
        endpoint,
        session,
        input,
        is_final_turn,
        cancel_after_ns,
        store,
        true,
    )
}

fn responses_turn_with_streaming_and_store(
    endpoint: PreparedEndpointReference,
    session: &str,
    input: Value,
    is_final_turn: bool,
    cancel_after_ns: Option<i64>,
    store: Option<Value>,
    streaming: bool,
) -> PreparedTurn {
    let mut body = serde_json::json!({
        "model": "m",
        "stream": streaming,
        "input": input,
    });
    if let Some(store) = store {
        body["store"] = store;
    }
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: session.to_string(),
        responses_continuation_keys: None,
        request: Request {
            uuid: uuid::Uuid::new_v4(),
            input_length: 3,
            max_output_tokens: 8,
            prompt_text: None,
            body: Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                Bytes::from(serde_json::to_vec(&body).expect("Responses request is serializable")),
            )),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming,
            x_correlation_id: Some(session.to_string()),
            is_final_turn,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
            cancel_after_ns,
            url_index: None,
            image_count: None,
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        },
        model: "m".to_string(),
        endpoint: PreparedEndpointBinding::Prepared(endpoint),
        endpoint_aware: true,
        allows_response_chaining: true,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
    }
}

fn full_responses_history(last_user_text: &str) -> Value {
    serde_json::json!([
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "first question"}],
        },
        {
            "role": "assistant",
            "content": [{"type": "output_text", "text": "answer"}],
        },
        {
            "role": "user",
            "content": [{"type": "input_text", "text": last_user_text}],
        },
    ])
}

async fn dispatch_responses_turn(sink: &TransportSink, turn: PreparedTurn) -> TestCollectedReport {
    let observer = SilentObserver;
    let on_first_token = |_| {};
    let mut report = test_report(turn.request.uuid);
    // Boxed so the multi-dispatch Responses tests keep the unoptimized
    // dispatch future (and its by-value moves) off the default 2 MiB test
    // stack; production dispatch is unaffected.
    let result = Box::pin(sink.dispatch_collect_streaming(
        turn,
        &observer,
        &on_first_token,
        None,
        &mut report,
    ))
    .await;
    emit_test_report(&observer, &mut report).await;
    join_test_report(result, report).expect("Responses dispatch")
}

fn captured_requests(requests: &Arc<Mutex<Vec<Value>>>) -> Vec<Value> {
    requests
        .lock()
        .expect("request captures mutex is not poisoned")
        .clone()
}

async fn assert_failed_responses_replay(script: ResponsesScript, structured: bool) {
    use aiperf_core::rng::RngRoot;
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
    use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
    use aiperf_workloads::multiturn::{
        ConversationSource, DEFAULT_RESIDENT_DATASET_LOWERER, NativeDatasetConversationSource,
        PreparedEndpointTableResolver, prepare_resident_dataset,
    };

    let (base, _) = spawn_scripted_responses_mock([script]).await;
    let (sink, endpoint) = stored_responses_sink_and_reference(&base);
    let outcome = dispatch_responses_turn(
        &sink,
        responses_turn(
            endpoint,
            "failed-responses-replay",
            full_responses_history("question"),
            false,
            None,
        ),
    )
    .await
    .outcome;
    assert_eq!(outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(outcome.response_text, "thinkpartial");
    if structured {
        // A truncated stream with no `response.failed` event keeps the items it
        // did emit, exactly as the oracle's builder does.
        assert_eq!(
            outcome.model_response.assistant_message,
            Some(serde_json::json!({
                "id": "msg_partial",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "raw_token_ids": [41, 42],
                "content": [{"type": "output_text", "text": "structured partial", "annotations": []}]
            }))
        );
        assert!(outcome.model_response.assistant_raw_messages.is_some());
    } else {
        // A `response.failed` event replays the endpoint's plain-text fallback.
        assert_eq!(
            outcome.model_response.assistant_message,
            Some(serde_json::json!({"role":"assistant","content":"partial"}))
        );
        assert_eq!(outcome.model_response.assistant_raw_messages, None);
    }

    let endpoint_id = EndpointId::new("responses").unwrap();
    let prepared_endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                ..Default::default()
            },
        )
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(prepared_endpoint).unwrap();
    let resolver = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(serde_json::json!([{
                "session_id": "responses-session",
                "turns": [
                    {"text": "q0 alpha", "output_length": 4},
                    {"text": "q1 beta", "output_length": 4},
                ],
            }]))),
            &ComposeConfig::new("m", RngRoot::new(Some(1))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "m",
        &DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
        aiperf_workloads::dataset::ResidentDatasetView::full(resident),
        "m",
        4,
        resolver,
    )
    .unwrap();
    let session = source
        .session_for("responses-session", "responses-replay".into())
        .unwrap();
    let turn0 = session.build_first_turn(None, Default::default()).unwrap();
    let response = session
        .backend
        .prepare_reply_capture(outcome.to_turn_response())
        .await
        .unwrap();
    let next = session
        .build_next_turn(&turn0, response, Default::default())
        .unwrap();
    let body: Value = serde_json::from_slice(
        &next
            .request_body
            .as_ref()
            .expect("next Responses body")
            .to_wire()
            .unwrap(),
    )
    .unwrap();
    // The next turn's history carries the same assistant turn the replay
    // produced: a truncated stream keeps its structured item, a
    // `response.failed` stream replays the plain fallback.
    let assistant = if structured {
        serde_json::json!({
            "id": "msg_partial",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "raw_token_ids": [41, 42],
            "content": [{"type": "output_text", "text": "structured partial", "annotations": []}]
        })
    } else {
        serde_json::json!({"role":"assistant","content":"partial"})
    };
    assert_eq!(
        body["input"],
        serde_json::json!([
            {"type":"message","role":"user","content":"q0 alpha"},
            assistant,
            {"type":"message","role":"user","content":"q1 beta"},
        ])
    );
}

#[tokio::test(flavor = "current_thread")]
async fn failed_responses_sink_to_workload_replays_the_oracle_turn() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (script, structured) in [
                (
                    ResponsesScript::Incomplete {
                        response_id: "resp-eof".into(),
                    },
                    true,
                ),
                (
                    ResponsesScript::FinishedIncomplete {
                        response_id: "resp-failed".into(),
                        reason: "server_error".into(),
                        event_type: "response.failed",
                    },
                    false,
                ),
            ] {
                assert_failed_responses_replay(script, structured).await;
            }
        })
        .await;
}

#[tokio::test]
async fn responses_isolated_context_neither_reads_nor_commits_continuations() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::Completed {
                    response_id: Some("resp-1".into()),
                },
                ResponsesScript::Completed {
                    response_id: Some("resp-2".into()),
                },
                ResponsesScript::Completed {
                    response_id: Some("resp-3".into()),
                },
            ])
            .await;
            let (sink, endpoint) = stored_responses_sink_and_reference(&base);
            // A stale id must also be ignored, not just ids this mode would save.
            sink.seed_responses_continuation("isolated", "stale-id");
            for index in 0..3 {
                let input = serde_json::json!([{
                    "role": "user",
                    "content": [{"type": "input_text", "text": format!("question {index}")}],
                }]);
                let mut turn = responses_turn_with_store(
                    endpoint.clone(),
                    "isolated",
                    input.clone(),
                    index == 2,
                    None,
                    Some(Value::Bool(true)),
                );
                turn.allows_response_chaining = false;
                let result = dispatch_responses_turn(&sink, turn).await;
                assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
                assert!(!sink.has_responses_continuation("isolated"));
                let captured = captured_requests(&requests);
                assert_eq!(captured.len(), index + 1);
                assert_eq!(captured[index]["input"], input);
                assert!(captured[index].get("previous_response_id").is_none());
            }
        })
        .await;
}

#[tokio::test]
async fn responses_continuation_identity_controls_newest_image_input_on_the_wire() {
    tokio::task::LocalSet::new().run_until(async {
        for live_head in [false, true] {
            for authored in [Value::Null, serde_json::json!("resp-authored")] {
                let (base, requests) = spawn_scripted_responses_mock([
                    ResponsesScript::Completed { response_id: Some("resp-result".into()) },
                ]).await;
                let (sink, endpoint) = stored_responses_sink_and_reference(&base);
                if live_head {
                    sink.seed_responses_continuation("images", "resp-live");
                }
                let newest = serde_json::json!({"role":"user","content":[
                    {"type":"input_text","text":"NEW"},
                    {"type":"input_image","image_url":"https://example.com/new.png"}
                ]});
                let history = serde_json::json!([
                    {"role":"user","content":[{"type":"input_image","image_url":"https://example.com/old.png"}]},
                    {"role":"assistant","content":"answer"},
                    newest.clone()
                ]);
                let mut turn = responses_turn(endpoint, "images", history.clone(), true, None);
                turn.request.current_turn_boundary = Some(
                    aiperf_core::model::exchange::endpoint::CurrentTurnBoundary::new(1),
                );
                let body = serde_json::json!({
                    "model":"m", "stream":true, "store":true,
                    "input":history, "previous_response_id":authored,
                    "instructions":"PREFIX"
                });
                turn.request.body = Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                    Bytes::from(serde_json::to_vec(&body).unwrap()),
                ));
                // Explicit intent is independent of automatic-context policy.
                turn.allows_response_chaining = live_head;
                let result = dispatch_responses_turn(&sink, turn).await;
                assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
                let requests = captured_requests(&requests);
                assert_eq!(requests.len(), 1);
                // A live head wins over any authored value, including null
                // (seed-and-progress; escalated). Without one, an
                // authored id chains and null ships the full history.
                let expected_previous =
                    if live_head { serde_json::json!("resp-live") } else { authored.clone() };
                assert_eq!(requests[0]["previous_response_id"], expected_previous);
                assert_eq!(requests[0]["instructions"], "PREFIX");
                let expected = if !live_head && authored.is_null() {
                    history
                } else {
                    serde_json::json!([newest])
                };
                assert_eq!(requests[0]["input"], expected, "live={live_head}, authored={authored}");
            }
        }
    }).await;
}

#[tokio::test]
async fn responses_created_identity_survives_missing_terminal_id_but_not_invalidation() {
    tokio::task::LocalSet::new().run_until(async {
        for invalidation in [None, Some("incomplete"), Some("failed")] {
            let mut frames = vec![serde_json::json!({"type":"response.created","response":{
                "id":"resp-created","status":"in_progress","store":true
            }})];
            if let Some(status) = invalidation {
                // Even an earlier aborted status followed by a healthy terminal
                // must not resurrect the candidate identity.
                frames.push(serde_json::json!({"type":"response.in_progress","response":{"status":status}}));
            }
            frames.push(serde_json::json!({"type":"response.output_text.delta","delta":"answer"}));
            frames.push(serde_json::json!({"type":"response.completed","response":{
                "status":"completed","usage":{"input_tokens":3,"output_tokens":1}
            }}));
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::Frames(frames),
                ResponsesScript::Completed { response_id: Some("resp-next".into()) },
            ]).await;
            let (sink, endpoint) = stored_responses_sink_and_reference(&base);
            let first = dispatch_responses_turn(&sink, responses_turn(
                endpoint.clone(), "created", serde_json::json!([{"role":"user","content":"first"}]), false, None,
            )).await;
            assert_eq!(first.outcome.terminal, ReplayTerminalStatus::Completed);
            let history = full_responses_history("second");
            let second = dispatch_responses_turn(&sink, responses_turn(
                endpoint, "created", history.clone(), true, None,
            )).await;
            assert_eq!(second.outcome.terminal, ReplayTerminalStatus::Completed);
            let requests = captured_requests(&requests);
            assert_eq!(requests.len(), 2);
            if invalidation.is_none() {
                assert_eq!(requests[1]["previous_response_id"], "resp-created");
                assert_eq!(requests[1]["input"].as_array().unwrap().len(), 1);
            } else {
                assert!(requests[1].get("previous_response_id").is_none());
                assert_eq!(requests[1]["input"], history);
            }
        }
    }).await;
}

#[tokio::test]
async fn responses_created_identity_is_not_committed_for_a_truncated_stream() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::Frames(vec![
                    serde_json::json!({"type":"response.created","response":{
                        "id":"resp-truncated","status":"in_progress","store":true
                    }}),
                    serde_json::json!({"type":"response.output_text.delta","delta":"partial"}),
                ]),
                ResponsesScript::Completed {
                    response_id: Some("resp-next".into()),
                },
            ])
            .await;
            let (sink, endpoint) = stored_responses_sink_and_reference(&base);
            let first = dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint.clone(),
                    "truncated",
                    serde_json::json!([{"role":"user","content":"first"}]),
                    false,
                    None,
                ),
            )
            .await;
            assert_eq!(first.outcome.terminal, ReplayTerminalStatus::Failed);

            let history = full_responses_history("second");
            let second = dispatch_responses_turn(
                &sink,
                responses_turn(endpoint, "truncated", history.clone(), true, None),
            )
            .await;
            assert_eq!(second.outcome.terminal, ReplayTerminalStatus::Completed);
            let requests = captured_requests(&requests);
            assert_eq!(requests.len(), 2);
            assert!(requests[1].get("previous_response_id").is_none());
            assert_eq!(requests[1]["input"], history);
        })
        .await;
}

/// Scripts a stored Responses SSE turn that ends after `response.created` and a
/// delta, optionally followed by its terminal event.
fn created_then_maybe_completed_frames(terminated: bool) -> Vec<Value> {
    let mut frames = vec![
        serde_json::json!({"type":"response.created","response":{
            "id":"resp-sse","status":"in_progress","store":true
        }}),
        serde_json::json!({"type":"response.output_text.delta","delta":"partial"}),
    ];
    if terminated {
        frames.push(serde_json::json!({"type":"response.completed","response":{
            "id":"resp-sse","status":"completed","store":true,
            "usage":{"input_tokens":3,"output_tokens":1}
        }}));
    }
    frames
}

#[tokio::test]
async fn responses_sse_requires_a_terminal_before_its_created_id_continues() {
    tokio::task::LocalSet::new()
        .run_until(async {
            // A clean EOF after `response.created` is unfinished; the completed
            // control proves the same framing commits its created identity once
            // the terminal arrives.
            for terminated in [false, true] {
                let (base, requests) = spawn_scripted_responses_mock([
                    ResponsesScript::Frames(created_then_maybe_completed_frames(terminated)),
                    ResponsesScript::Completed {
                        response_id: Some("resp-next".into()),
                    },
                ])
                .await;
                let (sink, endpoint) = responses_sink_and_reference_with_config(&base, true, true);
                let first = dispatch_responses_turn(
                    &sink,
                    responses_turn_with_streaming_and_store(
                        endpoint.clone(),
                        "streaming",
                        serde_json::json!([{"role":"user","content":"first"}]),
                        false,
                        None,
                        Some(Value::Bool(true)),
                        true,
                    ),
                )
                .await;
                let expected_first = if terminated {
                    ReplayTerminalStatus::Completed
                } else {
                    ReplayTerminalStatus::Failed
                };
                assert_eq!(
                    first.outcome.terminal, expected_first,
                    "terminated={terminated}"
                );

                let history = full_responses_history("second");
                let second = dispatch_responses_turn(
                    &sink,
                    responses_turn_with_streaming_and_store(
                        endpoint,
                        "streaming",
                        history.clone(),
                        true,
                        None,
                        Some(Value::Bool(true)),
                        true,
                    ),
                )
                .await;
                assert_eq!(second.outcome.terminal, ReplayTerminalStatus::Completed);
                let requests = captured_requests(&requests);
                assert_eq!(requests.len(), 2);
                assert_eq!(requests[0]["stream"], true);
                if terminated {
                    assert_eq!(requests[1]["previous_response_id"], "resp-sse");
                    assert_eq!(requests[1]["input"].as_array().unwrap().len(), 1);
                } else {
                    assert!(
                        requests[1].get("previous_response_id").is_none(),
                        "a truncated SSE stream must not seed a continuation"
                    );
                    assert_eq!(requests[1]["input"], history);
                }
            }
        })
        .await;
}

#[tokio::test]
async fn responses_non_streaming_sse_body_cannot_seed_a_continuation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            // SSE framing is gated on authored streaming, so a non-streaming
            // request collects a server-selected `text/event-stream` body as
            // text with no parsed response. Neither
            // a truncated nor a terminated body may commit its created id or
            // drop local history: the chain breaks and the next turn resends
            // the full history. If the SSE gating adopts response-selected framing,
            // the terminal requirement still applies to the truncated case.
            for terminated in [false, true] {
                let (base, requests) = spawn_scripted_responses_mock([
                    ResponsesScript::Frames(created_then_maybe_completed_frames(terminated)),
                    ResponsesScript::NonStreaming {
                        response: serde_json::json!({
                            "id":"resp-next", "object":"response", "status":"completed",
                            "store":true, "output_text":"answer",
                            "usage":{"input_tokens":3,"output_tokens":1},
                        }),
                    },
                ])
                .await;
                let (sink, endpoint) = responses_sink_and_reference_with_config(&base, false, true);
                dispatch_responses_turn(
                    &sink,
                    responses_turn_with_streaming_and_store(
                        endpoint.clone(),
                        "configured-non-streaming",
                        serde_json::json!([{"role":"user","content":"first"}]),
                        false,
                        None,
                        Some(Value::Bool(true)),
                        false,
                    ),
                )
                .await;
                assert!(
                    !sink.has_responses_continuation("configured-non-streaming"),
                    "terminated={terminated}: a non-streaming SSE body must not seed a chain head"
                );

                let history = full_responses_history("second");
                let second = dispatch_responses_turn(
                    &sink,
                    responses_turn_with_streaming_and_store(
                        endpoint,
                        "configured-non-streaming",
                        history.clone(),
                        true,
                        None,
                        Some(Value::Bool(true)),
                        false,
                    ),
                )
                .await;
                assert_eq!(second.outcome.terminal, ReplayTerminalStatus::Completed);
                let requests = captured_requests(&requests);
                assert_eq!(requests.len(), 2);
                assert_eq!(requests[0]["stream"], false);
                assert!(
                    requests[1].get("previous_response_id").is_none(),
                    "terminated={terminated}: the next turn must not chain onto resp-sse"
                );
                assert_eq!(requests[1]["input"], history);
            }
        })
        .await;
}

#[tokio::test]
async fn responses_http_sse_continues_with_only_new_input_and_previous_response_id() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::Completed {
                    response_id: Some("resp-1".to_string()),
                },
                ResponsesScript::Completed {
                    response_id: Some("resp-2".to_string()),
                },
            ])
            .await;
            let (sink, endpoint) = stored_responses_sink_and_reference(&base);

            let first = dispatch_responses_turn(
                &sink,
                responses_turn_with_store(
                    endpoint.clone(),
                    "conversation-a",
                    serde_json::json!([{
                        "role": "user",
                        "content": [{"type": "input_text", "text": "first question"}],
                    }]),
                    false,
                    None,
                    Some(Value::Bool(true)),
                ),
            )
            .await;
            assert_eq!(first.outcome.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(first.outcome.prompt_tokens, Some(3));
            assert_eq!(first.outcome.completion_tokens, Some(1));
            assert_eq!(
                first.outcome.model_response.assistant_message,
                Some(serde_json::json!({
                    "role": "assistant",
                    "content": "answer",
                }))
            );

            let second = dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint,
                    "conversation-a",
                    full_responses_history("second question"),
                    true,
                    None,
                ),
            )
            .await;
            assert_eq!(second.outcome.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(second.outcome.response_text, "answer");
            assert_eq!(second.outcome.completion_tokens, Some(1));

            let requests = captured_requests(&requests);
            assert_eq!(requests.len(), 2);
            assert_eq!(
                requests[1].get("previous_response_id"),
                Some(&Value::String("resp-1".to_string()))
            );
            assert_eq!(
                requests[1].get("input"),
                Some(&serde_json::json!([{
                    "role": "user",
                    "content": [{"type": "input_text", "text": "second question"}],
                }]))
            );
        })
        .await;
}

/// The oracle records `stored_history_has_system_prompt` from the built
/// payload, so a non-chained turn whose body already carries the prompt as an
/// input item records it too. Without that, a later chain (including a FORK
/// seed) would resend `instructions` on top of the stored item.
#[tokio::test]
async fn responses_non_chained_merged_body_records_the_stored_history_flag() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, _requests) = spawn_scripted_responses_mock([
                ResponsesScript::Completed {
                    response_id: Some("resp-1".to_string()),
                },
                ResponsesScript::Completed {
                    response_id: Some("resp-2".to_string()),
                },
            ])
            .await;
            let (sink, endpoint) = stored_responses_sink_and_reference(&base);

            let merged = dispatch_responses_turn(
                &sink,
                responses_turn_with_store(
                    endpoint.clone(),
                    "conversation-merged",
                    serde_json::json!([
                        {"role": "system", "content": "prefix\n\nauthored"},
                        {"role": "user", "content": "first question"},
                    ]),
                    false,
                    None,
                    Some(Value::Bool(true)),
                ),
            )
            .await;
            assert_eq!(merged.outcome.terminal, ReplayTerminalStatus::Completed);
            let head = sink
                .responses_continuation("responses", Some("conversation-merged"))
                .expect("the stored response seeds a head");
            assert_eq!(head.id, "resp-1");
            assert!(
                head.system_prompt_in_stored_history,
                "a merged system item is stored input"
            );

            // A body that carries the prompt in `instructions` has not stored
            // it: `instructions` is not replayed across `previous_response_id`.
            let mut instructed = responses_turn_with_store(
                endpoint,
                "conversation-instructed",
                serde_json::json!([{"role": "user", "content": "question"}]),
                false,
                None,
                Some(Value::Bool(true)),
            );
            let instructed_body = serde_json::json!({
                "model": "m",
                "stream": true,
                "store": true,
                "input": [{"role": "user", "content": "question"}],
                "instructions": "prefix",
            });
            instructed.request.body =
                Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                    Bytes::from(serde_json::to_vec(&instructed_body).expect("body serializes")),
                ));
            let instructed = dispatch_responses_turn(&sink, instructed).await;
            assert_eq!(instructed.outcome.terminal, ReplayTerminalStatus::Completed);
            let head = sink
                .responses_continuation("responses", Some("conversation-instructed"))
                .expect("the stored response seeds a head");
            assert_eq!(head.id, "resp-2");
            assert!(
                !head.system_prompt_in_stored_history,
                "instructions are not stored input items"
            );
        })
        .await;
}

#[tokio::test]
async fn responses_http_sse_without_store_sends_full_history_after_a_completed_response() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::Completed {
                    response_id: Some("resp-1".to_string()),
                },
                ResponsesScript::Completed {
                    response_id: Some("resp-2".to_string()),
                },
            ])
            .await;
            let (sink, endpoint) = responses_sink_and_reference_with_streaming(&base, true);

            dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint.clone(),
                    "conversation-store-off",
                    serde_json::json!([{"role": "user", "content": "first question"}]),
                    false,
                    None,
                ),
            )
            .await;
            dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint,
                    "conversation-store-off",
                    full_responses_history("second question"),
                    true,
                    None,
                ),
            )
            .await;

            let requests = captured_requests(&requests);
            assert!(requests[1].get("previous_response_id").is_none());
            assert_eq!(
                requests[1].get("input"),
                Some(&full_responses_history("second question"))
            );
        })
        .await;
}

#[tokio::test]
async fn responses_http_failed_rewrite_preserves_accounting_and_warning_state() {
    tokio::task::LocalSet::new().run_until(async {
            for streaming in [true, false] {
                let script = if streaming {
                    ResponsesScript::CompletedWithStore { response_id: "resp-seed".into() }
                } else {
                    ResponsesScript::NonStreaming { response: serde_json::json!({
                        "id":"resp-seed", "object":"response", "status":"completed",
                        "store":true, "output_text":"answer", "usage":{"input_tokens":3,"output_tokens":1},
                    }) }
                };
                let (base, requests) = spawn_scripted_responses_mock([script.clone(), script]).await;
                let (sink, endpoint) = responses_sink_and_reference_with_streaming(&base, streaming);
                let observer = TerminalObserver::new();
                let first_token = |_| {};
                let seed = responses_turn_with_streaming_and_store(
                    endpoint.clone(), "rewrite-failure", serde_json::json!([{"role":"user","content":"first question"}]),
                    false, None, None, streaming,
                );
                let mut report = test_report(seed.request.uuid);
                sink.dispatch_collect_streaming(seed, &observer, &first_token, None, &mut report).await.unwrap();
                emit_test_report(&observer, &mut report).await;
                for input in [
                    Value::Null,
                    serde_json::json!([{"role":"user","content":"missing assistant"}]),
                    serde_json::json!([{"role":"assistant","content":"missing new input"}]),
                ] {
                    let malformed = responses_turn_with_streaming_and_store(
                        endpoint.clone(), "rewrite-failure", input, false, None, None, streaming,
                    );
                    let mut report = test_report(malformed.request.uuid);
                    assert!(sink.dispatch_collect_streaming(malformed, &observer, &first_token, None, &mut report).await.is_err());
                    emit_test_report(&observer, &mut report).await;
                    assert_eq!(captured_requests(&requests).len(), 1, "only the seed reached the server");
                    assert_eq!(observer.server_count_promotions.get(), 0);
                    assert!(sink.responses_chaining_warnings.borrow().is_empty(), "failed rewrite must not consume warning state");
                    assert!(sink.has_responses_continuation("rewrite-failure"));
                }
                let valid = responses_turn_with_streaming_and_store(
                    endpoint, "rewrite-failure", full_responses_history("next question"),
                    true, None, None, streaming,
                );
                let mut report = test_report(valid.request.uuid);
                sink.dispatch_collect_streaming(valid, &observer, &first_token, None, &mut report).await.unwrap();
                emit_test_report(&observer, &mut report).await;
                assert_eq!(captured_requests(&requests).len(), 2);
                assert_eq!(observer.server_count_promotions.get(), 1);
                assert_eq!(sink.responses_chaining_warnings.borrow().len(), 1);
            }
        }).await;
}

#[tokio::test]
async fn responses_http_warning_once_state_is_per_endpoint_not_session() {
    tokio::task::LocalSet::new().run_until(async {
            let (base, _) = spawn_scripted_responses_mock((0..12).map(|_| {
                ResponsesScript::CompletedWithStore { response_id: "resp-stored".into() }
            })).await;
            let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
            let mut table = PreparedEndpointTable::new();
            let mut references = Vec::new();
            for server_counts in [true, false, false] {
                let key = table.push(registry.prepare(
                    &aiperf_core::registry::registry_id::RegistryId::new("responses").unwrap(),
                    aiperf_core::endpoints::RawEndpointConfig {
                        streaming: true, use_server_token_count: server_counts,
                        ..Default::default()
                    },
                ).unwrap()).unwrap();
                references.push(PreparedEndpointReference {
                    key, endpoint_id: EndpointId::new("responses").unwrap(),
                });
            }
            let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
            let sink = TransportSink::new_multi_configured(
                clock.clone(), clock.now_ns(), &[base], "m",
                fixture_sink_config(),
            ).unwrap().with_prepared_endpoints(Rc::new(table));
            for (key, session, expected_warnings) in [
                (0, "server-counts", 0),
                (1, "client-a", 1),
                (1, "client-b", 1),
                (2, "another-endpoint", 2),
            ] {
                let before_seed = sink.responses_chaining_warnings.borrow().len();
                for index in 0..3 {
                    let input = if index == 0 {
                        serde_json::json!([{"role":"user","content":"first question"}])
                    } else {
                        full_responses_history("next question")
                    };
                    let result = dispatch_responses_turn(&sink, responses_turn(
                        references[key].clone(), session, input, index == 2, None,
                    )).await;
                    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
                    if index == 0 {
                        assert_eq!(sink.responses_chaining_warnings.borrow().len(), before_seed);
                    } else {
                        assert_eq!(sink.responses_chaining_warnings.borrow().len(), expected_warnings,
                            "configured server counts do not consume once-state; client warning state spans sessions, independently per endpoint");
                    }
                }
            }
        }).await;
}

#[tokio::test]
async fn responses_http_server_count_promotion_requires_unopted_in_echo_chain() {
    tokio::task::LocalSet::new().run_until(async {
            for endpoint_store in [false, true] {
                for final_body_store in [false, true] {
                    let (base, requests) = spawn_scripted_responses_mock([
                        ResponsesScript::CompletedWithStore { response_id: "resp-seed".into() },
                        ResponsesScript::Completed { response_id: Some("resp-final".into()) },
                    ]).await;
                    let (sink, endpoint) = responses_sink_and_reference_with_config(&base, true, endpoint_store);
                    let observer = TerminalObserver::new();
                    let on_first_token = |_| {};
                    let seed = responses_turn_with_store(
                        endpoint.clone(), "promotion-scope",
                        serde_json::json!([{"role":"user","content":"first question"}]),
                        false, None, endpoint_store.then_some(Value::Bool(true)),
                    );
                    let mut report = test_report(seed.request.uuid);
                    sink.dispatch_collect_streaming(seed, &observer, &on_first_token, None, &mut report).await.unwrap();
                    emit_test_report(&observer, &mut report).await;
                    assert_eq!(observer.server_count_promotions.get(), 0, "an unchained seed keeps its configured mode");
                    let followup = responses_turn_with_store(
                        endpoint, "promotion-scope", full_responses_history("second question"),
                        true, None, Some(Value::Bool(final_body_store)),
                    );
                    let mut report = test_report(followup.request.uuid);
                    sink.dispatch_collect_streaming(followup, &observer, &on_first_token, None, &mut report).await.unwrap();
                    emit_test_report(&observer, &mut report).await;
                    assert_eq!(captured_requests(&requests)[1]["previous_response_id"], "resp-seed");
                    assert_eq!(observer.server_count_promotions.get(), usize::from(!endpoint_store),
                        "validated endpoint opt-in already requires server counts, even with a final-body opt-out");
                }
            }
        }).await;
}

#[tokio::test]
async fn responses_http_sse_response_store_echo_enables_continuation() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::CompletedWithStore {
                    response_id: "resp-1".to_string(),
                },
                ResponsesScript::Completed {
                    response_id: Some("resp-2".to_string()),
                },
            ])
            .await;
            let (sink, endpoint) = responses_sink_and_reference_with_streaming(&base, true);

            dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint.clone(),
                    "conversation-store-echo",
                    serde_json::json!([{"role": "user", "content": "first question"}]),
                    false,
                    None,
                ),
            )
            .await;
            dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint,
                    "conversation-store-echo",
                    full_responses_history("second question"),
                    true,
                    None,
                ),
            )
            .await;

            let requests = captured_requests(&requests);
            assert_eq!(
                requests[1].get("previous_response_id"),
                Some(&Value::String("resp-1".to_string()))
            );
        })
        .await;
}

#[tokio::test]
async fn responses_http_sse_reducer_error_preserves_the_saved_continuation_id() {
    let local = tokio::task::LocalSet::new();
    local
            .run_until(async {
                let (base, requests) = spawn_scripted_responses_mock([
                    ResponsesScript::Completed {
                        response_id: Some("resp-1".to_string()),
                    },
                    ResponsesScript::Completed {
                        response_id: Some("resp-2".to_string()),
                    },
                ])
                .await;
                let (sink, endpoint) = stored_responses_sink_and_reference(&base);

                dispatch_responses_turn(
                    &sink,
                    responses_turn_with_store(
                        endpoint.clone(),
                        "conversation-reducer-error",
                        serde_json::json!([{"role": "user", "content": "first question"}]),
                        false,
                        None,
                        Some(Value::Bool(true)),
                    ),
                )
                .await;
                let observer = SilentObserver;
                let on_first_token = |_| {};
                let rejected = responses_turn(
                    endpoint.clone(),
                    "conversation-reducer-error",
                    serde_json::json!([{"role": "user", "content": "invalid continuation"}]),
                    false,
                    None,
                );
                let mut report = test_report(rejected.request.uuid);
                let error = sink
                    .dispatch_collect_streaming(
                        rejected,
                        &observer,
                        &on_first_token,
                        None,
                        &mut report,
                    )
                    .await
                    .expect_err("a history without a continuation boundary is rejected");
                emit_test_report(&observer, &mut report).await;
                assert!(error
                    .to_string()
                    .contains("must contain an assistant input item"));
                dispatch_responses_turn(
                    &sink,
                    responses_turn(
                        endpoint,
                        "conversation-reducer-error",
                        serde_json::json!([
                            {"type": "function_call", "call_id": "call-1", "name": "lookup", "arguments": "{}"},
                            {"type": "function_call_output", "call_id": "call-1", "output": "result"},
                            {"role": "user", "content": "retry"},
                        ]),
                        true,
                        None,
                    ),
                )
                .await;

                let requests = captured_requests(&requests);
                assert_eq!(
                    requests.len(),
                    2,
                    "reducer rejection must not send an HTTP request"
                );
                assert_eq!(
                    requests[1].get("previous_response_id"),
                    Some(&Value::String("resp-1".to_string()))
                );
            })
            .await;
}

#[tokio::test]
async fn responses_http_sse_final_reducer_error_clears_the_saved_continuation_id() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::Completed {
                    response_id: Some("resp-1".to_string()),
                },
                ResponsesScript::Completed {
                    response_id: Some("resp-2".to_string()),
                },
            ])
            .await;
            let (sink, endpoint) = stored_responses_sink_and_reference(&base);

            dispatch_responses_turn(
                &sink,
                responses_turn_with_store(
                    endpoint.clone(),
                    "conversation-final-reducer-error",
                    serde_json::json!([{"role": "user", "content": "first question"}]),
                    false,
                    None,
                    Some(Value::Bool(true)),
                ),
            )
            .await;
            let observer = SilentObserver;
            let on_first_token = |_| {};
            let rejected = responses_turn(
                endpoint.clone(),
                "conversation-final-reducer-error",
                serde_json::json!([{"role": "user", "content": "invalid continuation"}]),
                true,
                None,
            );
            let mut report = test_report(rejected.request.uuid);
            let error = sink
                .dispatch_collect_streaming(rejected, &observer, &on_first_token, None, &mut report)
                .await
                .expect_err("a history without a continuation boundary is rejected");
            emit_test_report(&observer, &mut report).await;
            assert!(
                error
                    .to_string()
                    .contains("must contain an assistant input item")
            );

            dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint,
                    "conversation-final-reducer-error",
                    full_responses_history("after final"),
                    false,
                    None,
                ),
            )
            .await;

            let requests = captured_requests(&requests);
            assert_eq!(
                requests.len(),
                2,
                "reducer rejection must not send an HTTP request"
            );
            assert!(
                requests[1].get("previous_response_id").is_none(),
                "a final session must not retain a continuation id"
            );
            assert_eq!(
                requests[1].get("input"),
                Some(&full_responses_history("after final"))
            );
        })
        .await;
}

async fn assert_non_streaming_responses_status_does_not_continue(
    status: &str,
    terminal: ReplayTerminalStatus,
) {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-failed",
                        "object": "response",
                        "status": status,
                        "store": true,
                        "output_text": "partial",
                        "usage": {
                            "input_tokens": 3,
                            "output_tokens": 1,
                        },
                    }),
                },
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-2",
                        "object": "response",
                        "status": "completed",
                        "output_text": "answer",
                        "usage": {
                            "input_tokens": 3,
                            "output_tokens": 1,
                        },
                    }),
                },
            ])
            .await;
            let (sink, endpoint) = responses_sink_and_reference_with_config(&base, false, true);

            let first = dispatch_responses_turn(
                &sink,
                responses_turn_with_streaming_and_store(
                    endpoint.clone(),
                    "conversation-non-streaming-failure",
                    serde_json::json!([{"role": "user", "content": "first question"}]),
                    false,
                    None,
                    Some(Value::Bool(true)),
                    false,
                ),
            )
            .await;
            assert_eq!(first.outcome.terminal, terminal);
            dispatch_responses_turn(
                &sink,
                responses_turn_with_streaming_and_store(
                    endpoint,
                    "conversation-non-streaming-failure",
                    full_responses_history("second question"),
                    true,
                    None,
                    None,
                    false,
                ),
            )
            .await;

            let requests = captured_requests(&requests);
            assert_eq!(requests.len(), 2);
            assert!(
                requests[1].get("previous_response_id").is_none(),
                "a non-streaming Responses status {status:?} cannot seed continuation"
            );
            assert_eq!(
                requests[1].get("input"),
                Some(&full_responses_history("second question"))
            );
        })
        .await;
}

#[tokio::test]
async fn responses_http_non_streaming_incomplete_status_succeeds_but_does_not_continue() {
    assert_non_streaming_responses_status_does_not_continue(
        "incomplete",
        ReplayTerminalStatus::Completed,
    )
    .await;
}

#[tokio::test]
async fn responses_http_non_streaming_failed_status_fails_and_does_not_continue() {
    assert_non_streaming_responses_status_does_not_continue("failed", ReplayTerminalStatus::Failed)
        .await;
}

#[test]
fn responses_continuations_evict_deterministically_and_clear_final_sessions() {
    let sink = TransportSink::new(
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        0,
        "http://localhost:8000",
        "m",
        false,
    );
    for index in 0..65 {
        sink.commit_responses_continuation(
            "responses",
            Some(&format!("session-{index:03}")),
            false,
            super::ResponsesTurnOutcome::Returned {
                response_id: Some(&format!("resp-{index:03}")),
                system_prompt_in_stored_history: false,
                system_prompt: None,
            },
        );
    }

    assert_eq!(
        sink.take_responses_continuation("responses", Some("session-000")),
        None,
        "the lexicographically first entry is evicted at capacity"
    );
    assert_eq!(
        sink.take_responses_continuation("responses", Some("session-001")),
        Some("resp-001".to_string())
    );

    sink.commit_responses_continuation(
        "responses",
        Some("final-session"),
        false,
        super::ResponsesTurnOutcome::Returned {
            response_id: Some("resp-final"),
            system_prompt_in_stored_history: false,
            system_prompt: None,
        },
    );
    sink.commit_responses_continuation(
        "responses",
        Some("final-session"),
        true,
        super::ResponsesTurnOutcome::Returned {
            response_id: Some("ignored"),
            system_prompt_in_stored_history: false,
            system_prompt: None,
        },
    );
    assert_eq!(
        sink.take_responses_continuation("responses", Some("final-session")),
        None,
        "a final session must not retain a continuation id"
    );
}

/// Diagnosis for the dag_jsonl + responses + reasoning-model shape that
/// fails graph dispatch with FailedReply: the mock's reasoning-model reply
/// carries a reasoning item with `reasoning_text` content and a message
/// item whose output_text is empty.
#[tokio::test]
async fn repro_reasoning_model_reply_with_empty_message_text() {
    let local = tokio::task::LocalSet::new();
    local
            .run_until(async {
                let (base, _requests) = spawn_scripted_responses_mock([
                    ResponsesScript::NonStreaming {
                        response: serde_json::json!({
                            "id": "resp-0",
                            "object": "response",
                            "status": "completed",
                            "created_at": 1791874887,
                            "model": "openai/gpt-oss-120b",
                            "output": [
                                {"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"dhood That fears a"}]},
                                {"type":"message","role":"assistant","content":[{"type":"output_text","text":""}]}
                            ],
                            "usage": {"input_tokens":1,"output_tokens":4,"total_tokens":5}
                        }),
                    },
                ])
                .await;
                let (sink, endpoint) = responses_sink_and_reference_with_streaming(&base, false);
                let result = dispatch_responses_turn(
                    &sink,
                    responses_turn_with_store(
                        endpoint,
                        "s",
                        serde_json::json!([{"role": "user", "content": "p0"}]),
                        true,
                        None,
                        None,
                    ),
                )
                .await;
                assert_eq!(
                    result.outcome.terminal,
                    ReplayTerminalStatus::Completed,
                    "reasoning reply with empty message text must complete"
                );
            })
            .await;
}

/// Sibling FORK branches each chain the parent's Responses
/// continuation. A branch that has never held continuation state seeds
/// itself with a COPY of the parent branch's entry (oracle
/// `session_manager.seed_from_parent`), so the parent's entry survives for
/// every sibling instead of being consumed by the first.
#[tokio::test]
async fn fork_sibling_branches_each_inherit_the_parent_continuation() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-parent",
                        "object": "response",
                        "status": "completed",
                        "output_text": "parent answer",
                        "usage": {"input_tokens": 3, "output_tokens": 1},
                    }),
                },
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-c0",
                        "object": "response",
                        "status": "completed",
                        "output_text": "child zero",
                        "usage": {"input_tokens": 3, "output_tokens": 1},
                    }),
                },
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-c1",
                        "object": "response",
                        "status": "completed",
                        "output_text": "child one",
                        "usage": {"input_tokens": 3, "output_tokens": 1},
                    }),
                },
            ])
            .await;
            let (sink, endpoint) = responses_sink_and_reference_with_config(&base, false, true);
            let branch_keys = |session: &str, fork_parent: Option<&str>| {
                Some(
                    aiperf_core::request_execution::dispatch::ResponsesContinuationKeys {
                        session: session.to_string(),
                        fork_parent: fork_parent.map(str::to_string),
                    },
                )
            };

            // The parent branch's turn commits its response id under the
            // parent branch key (a forking turn is never the final one).
            let mut parent_turn = responses_turn_with_streaming_and_store(
                endpoint.clone(),
                "trace:root",
                serde_json::json!([{"role": "user", "content": "parent question"}]),
                false,
                None,
                Some(Value::Bool(true)),
                false,
            );
            parent_turn.responses_continuation_keys = branch_keys("trace:root", None);
            let parent = dispatch_responses_turn(&sink, parent_turn).await;
            assert_eq!(parent.outcome.terminal, ReplayTerminalStatus::Completed);
            assert!(sink.has_responses_continuation("trace:root"));

            for (index, child_session) in ["trace:c0", "trace:c1"].iter().enumerate() {
                let mut child_turn = responses_turn_with_streaming_and_store(
                    endpoint.clone(),
                    child_session,
                    full_responses_history(&format!("child {index} question")),
                    true,
                    None,
                    Some(Value::Bool(true)),
                    false,
                );
                child_turn.responses_continuation_keys =
                    branch_keys(child_session, Some("trace:root"));
                let child = dispatch_responses_turn(&sink, child_turn).await;
                assert_eq!(child.outcome.terminal, ReplayTerminalStatus::Completed);
            }

            let requests = captured_requests(&requests);
            assert_eq!(requests.len(), 3);
            assert!(requests[0].get("previous_response_id").is_none());
            for (index, request) in requests[1..].iter().enumerate() {
                assert_eq!(
                    request.get("previous_response_id").and_then(Value::as_str),
                    Some("resp-parent"),
                    "sibling {index} chains the parent's response id: {request}"
                );
            }
            assert!(
                sink.has_responses_continuation("trace:root"),
                "the parent's entry survives both inherited reads"
            );
        })
        .await;
}

/// Follow-up: the fork seed fires ONCE.
/// The pinned oracle's session assigns `previous_response_id =
/// extract_response_id(record)` on EVERY completed turn — store:false or a
/// failure yields None and breaks the chain (live-proven against the
/// oracle's UserSessionManager at 62510dc2b2). A two-turn fork child
/// (parent store:true; child turn1 store:false; child turn2 store:true)
/// must send the parent id on turn1 ONLY, full history on turn2, and its
/// own fresh id afterwards — never the stale parent id again.
#[tokio::test]
async fn fork_child_never_reseeds_after_a_broken_chain() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-parent",
                        "object": "response",
                        "status": "completed",
                        "output_text": "parent answer",
                        "usage": {"input_tokens": 3, "output_tokens": 1},
                    }),
                },
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-c1-t1",
                        "object": "response",
                        "status": "completed",
                        "output_text": "child turn one",
                        "usage": {"input_tokens": 3, "output_tokens": 1},
                    }),
                },
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-c1-t2",
                        "object": "response",
                        "status": "completed",
                        "output_text": "child turn two",
                        "usage": {"input_tokens": 3, "output_tokens": 1},
                    }),
                },
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-c1-t3",
                        "object": "response",
                        "status": "completed",
                        "output_text": "child turn three",
                        "usage": {"input_tokens": 3, "output_tokens": 1},
                    }),
                },
            ])
            .await;
            let (sink, endpoint) = responses_sink_and_reference_with_config(&base, false, true);
            let branch_keys = |session: &str, fork_parent: Option<&str>| {
                Some(
                    aiperf_core::request_execution::dispatch::ResponsesContinuationKeys {
                        session: session.to_string(),
                        fork_parent: fork_parent.map(str::to_string),
                    },
                )
            };

            // Parent branch: one store:true turn commits the chain head.
            let mut parent_turn = responses_turn_with_streaming_and_store(
                endpoint.clone(),
                "trace:root",
                serde_json::json!([{"role": "user", "content": "parent question"}]),
                false,
                None,
                Some(Value::Bool(true)),
                false,
            );
            parent_turn.responses_continuation_keys = branch_keys("trace:root", None);
            let parent = dispatch_responses_turn(&sink, parent_turn).await;
            assert_eq!(parent.outcome.terminal, ReplayTerminalStatus::Completed);

            // Child turn 1 WITHOUT store: seeds from the parent (chains
            // resp-parent), but the unstored completion captures no id and
            // breaks the branch's chain.
            let mut child_turn1 = responses_turn_with_streaming_and_store(
                endpoint.clone(),
                "trace:c1",
                full_responses_history("child first question"),
                false,
                None,
                Some(Value::Bool(false)),
                false,
            );
            child_turn1.responses_continuation_keys = branch_keys("trace:c1", Some("trace:root"));
            let turn1 = dispatch_responses_turn(&sink, child_turn1).await;
            assert_eq!(turn1.outcome.terminal, ReplayTerminalStatus::Completed);

            // Child turn 2 WITH store: the broken chain must NOT re-seed
            // the parent — full history, no previous_response_id. Its own
            // stored completion installs the next head.
            let mut child_turn2 = responses_turn_with_streaming_and_store(
                endpoint.clone(),
                "trace:c1",
                full_responses_history("child second question"),
                false,
                None,
                Some(Value::Bool(true)),
                false,
            );
            child_turn2.responses_continuation_keys = branch_keys("trace:c1", Some("trace:root"));
            let turn2 = dispatch_responses_turn(&sink, child_turn2).await;
            assert_eq!(turn2.outcome.terminal, ReplayTerminalStatus::Completed);

            // Child turn 3 WITH store: chains the branch's OWN new head.
            let mut child_turn3 = responses_turn_with_streaming_and_store(
                endpoint.clone(),
                "trace:c1",
                full_responses_history("child third question"),
                false,
                None,
                Some(Value::Bool(true)),
                false,
            );
            child_turn3.responses_continuation_keys = branch_keys("trace:c1", Some("trace:root"));
            let turn3 = dispatch_responses_turn(&sink, child_turn3).await;
            assert_eq!(turn3.outcome.terminal, ReplayTerminalStatus::Completed);

            let requests = captured_requests(&requests);
            assert_eq!(requests.len(), 4);
            assert_eq!(
                requests[1]
                    .get("previous_response_id")
                    .and_then(Value::as_str),
                Some("resp-parent"),
                "the fork child's first turn chains the seeded parent head: {}",
                requests[1]
            );
            assert!(
                requests[2].get("previous_response_id").is_none(),
                "the broken chain never re-seeds the stale parent id: {}",
                requests[2]
            );
            assert_eq!(
                requests[2].get("input"),
                Some(&full_responses_history("child second question")),
                "a broken chain sends the branch's full local history: {}",
                requests[2]
            );
            assert_eq!(
                requests[3]
                    .get("previous_response_id")
                    .and_then(Value::as_str),
                Some("resp-c1-t2"),
                "the next stored turn chains the branch's own new head: {}",
                requests[3]
            );
            assert!(
                sink.has_responses_continuation("trace:root"),
                "the parent's entry survives every child read"
            );
        })
        .await;
}

/// The sibling failure transition matches the oracle: its worker stores an id
/// only when the record has no error (`not record.has_error`), so a
/// transport-failed turn keeps the last good id — here the seeded parent
/// head — and the next turn chains onto it with only its own input.
#[tokio::test]
async fn fork_child_failure_keeps_the_last_good_id() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-parent",
                        "object": "response",
                        "status": "completed",
                        "output_text": "parent answer",
                        "usage": {"input_tokens": 3, "output_tokens": 1},
                    }),
                },
                ResponsesScript::HttpError,
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-c2-t2",
                        "object": "response",
                        "status": "completed",
                        "output_text": "child recovered",
                        "usage": {"input_tokens": 3, "output_tokens": 1},
                    }),
                },
            ])
            .await;
            let (sink, endpoint) = responses_sink_and_reference_with_config(&base, false, true);
            let branch_keys = |session: &str, fork_parent: Option<&str>| {
                Some(
                    aiperf_core::request_execution::dispatch::ResponsesContinuationKeys {
                        session: session.to_string(),
                        fork_parent: fork_parent.map(str::to_string),
                    },
                )
            };

            let mut parent_turn = responses_turn_with_streaming_and_store(
                endpoint.clone(),
                "trace:root",
                serde_json::json!([{"role": "user", "content": "parent question"}]),
                false,
                None,
                Some(Value::Bool(true)),
                false,
            );
            parent_turn.responses_continuation_keys = branch_keys("trace:root", None);
            let parent = dispatch_responses_turn(&sink, parent_turn).await;
            assert_eq!(parent.outcome.terminal, ReplayTerminalStatus::Completed);

            // Child turn 1 seeds the parent head and then FAILS on the wire:
            // the seeded head survives.
            let mut child_turn1 = responses_turn_with_streaming_and_store(
                endpoint.clone(),
                "trace:c2",
                full_responses_history("child first question"),
                false,
                None,
                Some(Value::Bool(true)),
                false,
            );
            child_turn1.responses_continuation_keys = branch_keys("trace:c2", Some("trace:root"));
            let failed = dispatch_responses_turn(&sink, child_turn1).await;
            assert_eq!(failed.outcome.terminal, ReplayTerminalStatus::Failed);

            // Child turn 2 chains onto the last good id again.
            let mut child_turn2 = responses_turn_with_streaming_and_store(
                endpoint.clone(),
                "trace:c2",
                full_responses_history("child second question"),
                false,
                None,
                Some(Value::Bool(true)),
                false,
            );
            child_turn2.responses_continuation_keys = branch_keys("trace:c2", Some("trace:root"));
            let recovered = dispatch_responses_turn(&sink, child_turn2).await;
            assert_eq!(recovered.outcome.terminal, ReplayTerminalStatus::Completed);

            let requests = captured_requests(&requests);
            assert_eq!(requests.len(), 3);
            assert_eq!(
                requests[1]
                    .get("previous_response_id")
                    .and_then(Value::as_str),
                Some("resp-parent"),
                "the fork child's first turn chains the seeded parent head: {}",
                requests[1]
            );
            assert_eq!(
                requests[2]
                    .get("previous_response_id")
                    .and_then(Value::as_str),
                Some("resp-parent"),
                "a wire failure keeps the last good id: {}",
                requests[2]
            );
            assert_ne!(
                requests[2].get("input"),
                Some(&full_responses_history("child second question")),
                "a kept chain sends only the new turn: {}",
                requests[2]
            );
        })
        .await;
}

#[tokio::test]
async fn responses_http_sse_failure_keeps_the_last_good_continuation() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::Completed {
                    response_id: Some("resp-1".to_string()),
                },
                ResponsesScript::HttpError,
                ResponsesScript::Completed {
                    response_id: Some("resp-3".to_string()),
                },
            ])
            .await;
            let (sink, endpoint) = stored_responses_sink_and_reference(&base);

            dispatch_responses_turn(
                &sink,
                responses_turn_with_store(
                    endpoint.clone(),
                    "conversation-b",
                    serde_json::json!([{"role": "user", "content": "first question"}]),
                    false,
                    None,
                    Some(Value::Bool(true)),
                ),
            )
            .await;
            let failed = dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint.clone(),
                    "conversation-b",
                    full_responses_history("second question"),
                    false,
                    None,
                ),
            )
            .await;
            assert_eq!(failed.outcome.terminal, ReplayTerminalStatus::Failed);
            dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint,
                    "conversation-b",
                    full_responses_history("third question"),
                    true,
                    None,
                ),
            )
            .await;

            // The oracle's worker stores an id only for an error-free record,
            // so the failed turn leaves `resp-1` as the chain head.
            let requests = captured_requests(&requests);
            assert_eq!(
                requests[1]
                    .get("previous_response_id")
                    .and_then(Value::as_str),
                Some("resp-1")
            );
            assert_eq!(
                requests[2]
                    .get("previous_response_id")
                    .and_then(Value::as_str),
                Some("resp-1"),
                "a wire failure keeps the last good id: {}",
                requests[2]
            );
            assert_ne!(
                requests[2].get("input"),
                Some(&full_responses_history("third question")),
                "a kept chain sends only the new turn"
            );
        })
        .await;
}

/// A completed stored response without content (a `generate: false`
/// prewarm) carries no wire error, so the oracle's worker stores its id and
/// the next turn chains onto it, even though the record processor later
/// classifies the empty reply as an invalid inference result.
#[tokio::test]
async fn responses_contentless_completed_turn_seeds_the_continuation() {
    assert_contentless_completed_turn_continuation(false).await;
}

/// A whole JSON reply does not satisfy a streaming Responses request's terminal
/// contract, even when the JSON object reports completed. Its id is not reusable.
#[tokio::test]
async fn responses_streaming_whole_json_reply_cannot_seed_a_continuation() {
    assert_contentless_completed_turn_continuation(true).await;
}

async fn assert_contentless_completed_turn_continuation(streaming: bool) {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-prewarm",
                        "object": "response",
                        "status": "completed",
                        "output": [],
                        "usage": {"input_tokens": 3, "output_tokens": 0},
                    }),
                },
                ResponsesScript::NonStreaming {
                    response: serde_json::json!({
                        "id": "resp-2",
                        "object": "response",
                        "status": "completed",
                        "output_text": "answer",
                        "usage": {"input_tokens": 3, "output_tokens": 1},
                    }),
                },
            ])
            .await;
            let (sink, endpoint) = responses_sink_and_reference_with_config(&base, streaming, true);

            let first = dispatch_responses_turn(
                &sink,
                responses_turn_with_streaming_and_store(
                    endpoint.clone(),
                    "conversation-prewarm",
                    serde_json::json!([{"role": "user", "content": "prewarm"}]),
                    false,
                    None,
                    Some(Value::Bool(true)),
                    streaming,
                ),
            )
            .await;
            // Empty output is invalid inference in either mode, but only a
            // completed non-streaming JSON reply can still supply a stored id.
            assert_eq!(first.outcome.terminal, ReplayTerminalStatus::Failed);
            let second = dispatch_responses_turn(
                &sink,
                responses_turn_with_streaming_and_store(
                    endpoint,
                    "conversation-prewarm",
                    full_responses_history("second question"),
                    true,
                    None,
                    None,
                    streaming,
                ),
            )
            .await;

            assert_eq!(
                second.outcome.terminal,
                if streaming {
                    ReplayTerminalStatus::Failed
                } else {
                    ReplayTerminalStatus::Completed
                }
            );
            let requests = captured_requests(&requests);
            assert_eq!(requests.len(), 2);
            assert_eq!(requests[0]["stream"], streaming);
            assert_eq!(requests[1]["stream"], streaming);
            if streaming {
                assert_eq!(
                    requests[1]["input"],
                    full_responses_history("second question")
                );
            }
            assert_eq!(
                requests[1]
                    .get("previous_response_id")
                    .and_then(Value::as_str),
                (!streaming).then_some("resp-prewarm"),
                "only a completed non-streaming reply can head the chain: {}",
                requests[1]
            );
        })
        .await;
}

#[tokio::test]
async fn responses_http_sse_missing_response_id_does_not_seed_continuation() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::Completed { response_id: None },
                ResponsesScript::Completed {
                    response_id: Some("resp-2".to_string()),
                },
            ])
            .await;
            let (sink, endpoint) = stored_responses_sink_and_reference(&base);

            dispatch_responses_turn(
                &sink,
                responses_turn_with_store(
                    endpoint.clone(),
                    "conversation-c",
                    serde_json::json!([{"role": "user", "content": "first question"}]),
                    false,
                    None,
                    Some(Value::Bool(true)),
                ),
            )
            .await;
            dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint,
                    "conversation-c",
                    full_responses_history("second question"),
                    true,
                    None,
                ),
            )
            .await;

            let requests = captured_requests(&requests);
            assert!(
                requests[1].get("previous_response_id").is_none(),
                "a response without an id cannot become a continuation parent"
            );
        })
        .await;
}

#[tokio::test]
async fn responses_http_sse_incomplete_stream_fails_and_clears_the_continuation() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, requests) = spawn_scripted_responses_mock([
                ResponsesScript::Completed {
                    response_id: Some("resp-1".to_string()),
                },
                ResponsesScript::Incomplete {
                    response_id: "resp-2".to_string(),
                },
                ResponsesScript::Completed {
                    response_id: Some("resp-3".to_string()),
                },
            ])
            .await;
            let (sink, endpoint) = stored_responses_sink_and_reference(&base);

            dispatch_responses_turn(
                &sink,
                responses_turn_with_store(
                    endpoint.clone(),
                    "conversation-d",
                    serde_json::json!([{"role": "user", "content": "first question"}]),
                    false,
                    None,
                    Some(Value::Bool(true)),
                ),
            )
            .await;
            let incomplete = dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint.clone(),
                    "conversation-d",
                    full_responses_history("second question"),
                    false,
                    None,
                ),
            )
            .await;
            assert_eq!(incomplete.outcome.terminal, ReplayTerminalStatus::Failed);
            assert_eq!(
                incomplete.outcome.response_text, "thinkpartial",
                "outputs.json text keeps the flat reasoning-plus-answer projection"
            );
            // A truncated stream carries no `response.failed` event, so the
            // builder keeps the items it did emit, exactly as the oracle does.
            assert_eq!(
                incomplete.outcome.model_response.assistant_message,
                Some(serde_json::json!({
                    "id": "msg_partial",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "raw_token_ids": [41, 42],
                    "content": [{"type": "output_text", "text": "structured partial", "annotations": []}]
                })),
                "a truncated stream keeps its completed output item"
            );
            assert!(
                incomplete.outcome.model_response.assistant_raw_messages.is_some(),
                "a truncated stream retains the structured item for continuation"
            );
            assert_eq!(
                incomplete.outcome.model_response.output_token_ids, None,
                "Responses never populates flat output token IDs"
            );
            dispatch_responses_turn(
                &sink,
                responses_turn(
                    endpoint,
                    "conversation-d",
                    full_responses_history("third question"),
                    true,
                    None,
                ),
            )
            .await;

            let requests = captured_requests(&requests);
            assert!(
                requests[2].get("previous_response_id").is_none(),
                "an incomplete stream must clear the saved continuation"
            );
        })
        .await;
}

#[tokio::test]
async fn responses_http_sse_finished_incomplete_succeeds_without_seeding_continuation() {
    for (event_type, reason, store) in [
        (
            "response.incomplete",
            "max_output_tokens",
            Some(Value::Bool(true)),
        ),
        ("response.incomplete", "content_filter", None),
        (
            "response.completed",
            "max_output_tokens",
            Some(Value::Bool(true)),
        ),
        ("response.completed", "content_filter", None),
    ] {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let (base, requests) = spawn_scripted_responses_mock([
                    ResponsesScript::FinishedIncomplete {
                        response_id: "resp-incomplete".into(),
                        reason: reason.into(),
                        event_type,
                    },
                    ResponsesScript::Completed {
                        response_id: Some("resp-next".into()),
                    },
                ])
                .await;
                let (sink, endpoint) = stored_responses_sink_and_reference(&base);
                let first = dispatch_responses_turn(
                    &sink,
                    responses_turn_with_store(
                        endpoint.clone(),
                        "finished-incomplete",
                        serde_json::json!([{"role": "user", "content": "first question"}]),
                        false,
                        None,
                        store,
                    ),
                )
                .await;
                assert_eq!(first.outcome.terminal, ReplayTerminalStatus::Completed);
                assert_eq!(first.outcome.prompt_tokens, Some(5));
                assert_eq!(
                    first.outcome.completion_tokens,
                    Some(8),
                    "server-counted OSL comes from the terminal {event_type} usage"
                );
                dispatch_responses_turn(
                    &sink,
                    responses_turn(
                        endpoint,
                        "finished-incomplete",
                        full_responses_history("second question"),
                        true,
                        None,
                    ),
                )
                .await;
                let requests = captured_requests(&requests);
                assert_eq!(requests.len(), 2);
                assert!(
                    requests[1].get("previous_response_id").is_none(),
                    "{reason} cannot seed an aborted-id continuation"
                );
                assert_eq!(
                    requests[1]["input"],
                    full_responses_history("second question")
                );
            })
            .await;
    }
}

#[tokio::test]
async fn responses_http_sse_cancellation_keeps_the_last_good_continuation() {
    for retain_raw in [false, true] {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let (base, requests) = spawn_scripted_responses_mock([
                    ResponsesScript::Completed {
                        response_id: Some("resp-1".to_string()),
                    },
                    ResponsesScript::Pending,
                    ResponsesScript::Completed {
                        response_id: Some("resp-3".to_string()),
                    },
                ])
                .await;
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let (sink, endpoint) =
                    responses_sink_and_reference_with_clock(&base, true, true, clock.clone());
                sink.set_retain_raw_responses(retain_raw);

                dispatch_responses_turn(
                    &sink,
                    responses_turn_with_store(
                        endpoint.clone(),
                        "conversation-e",
                        serde_json::json!([{"role": "user", "content": "first question"}]),
                        false,
                        None,
                        Some(Value::Bool(true)),
                    ),
                )
                .await;
                let cancelling = Box::pin(dispatch_responses_turn(
                    &sink,
                    responses_turn(
                        endpoint.clone(),
                        "conversation-e",
                        full_responses_history("second question"),
                        false,
                        Some(100_000_000),
                    ),
                ));
                tokio::pin!(cancelling);
                let expire = async {
                    while captured_requests(&requests).len() < 2
                        || clock.next_event_time() != Some(100_000_000)
                    {
                        tokio::task::yield_now().await;
                    }
                    clock.advance_to(100_000_000);
                };
                let cancelled = tokio::select! {
                    biased;
                    _ = &mut cancelling => panic!("pending response ended before cancellation"),
                    () = expire => cancelling.await,
                };
                assert_eq!(clock.now_ns(), 100_000_000);
                // A post-send cancellation returns with a 499
                // RequestCancellationError record, which this boundary
                // settles as Failed; only task/phase aborts settle as
                // Canceled (see reduce_collected_record).
                assert_eq!(cancelled.outcome.terminal, ReplayTerminalStatus::Failed);
                assert_eq!(
                    cancelled.record().error.as_ref().map(|error| error.code),
                    Some(Some(499))
                );
                assert_eq!(
                    cancelled.outcome.completion_error,
                    aiperf_core::model::exchange::measure::observe::CompletionError::Present
                );
                assert_eq!(
                    cancelled.outcome.completion_error,
                    aiperf_core::model::exchange::measure::observe::CompletionError::from_record(
                        cancelled.record()
                    )
                );
                dispatch_responses_turn(
                    &sink,
                    responses_turn(
                        endpoint,
                        "conversation-e",
                        full_responses_history("third question"),
                        true,
                        None,
                    ),
                )
                .await;

                // The 499 record has an error, so the oracle's worker keeps
                // the last good id.
                let requests = captured_requests(&requests);
                assert_eq!(
                    requests[2]
                        .get("previous_response_id")
                        .and_then(Value::as_str),
                    Some("resp-1"),
                    "a cancelled turn keeps the last good id: {}",
                    requests[2]
                );
            })
            .await;
    }
}

/// Discards every observation; these tests assert only the returned payload.
struct SilentObserver;

impl RequestObserver for SilentObserver {
    fn on_arrival(&self, _: uuid::Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: uuid::Uuid, _: i64, _: usize) {}
    fn on_token(&self, _: uuid::Uuid, _: i64) {}
    fn on_usage(&self, _: uuid::Uuid, _: ObservedUsage) {}
    fn on_terminal(&self, _: uuid::Uuid, _: ReplayTerminalStatus) {}
}

/// Captures the collect-path lifecycle without retaining a response record.
struct TerminalObserver {
    server_count_promotions: Cell<usize>,
    admits: Cell<usize>,
    terminals: RefCell<Vec<ReplayTerminalStatus>>,
    usages: RefCell<Vec<ObservedUsage>>,
    tokens: RefCell<Vec<i64>>,
    token_eligibilities: RefCell<Vec<(bool, bool)>>,
    input_tokens: RefCell<Vec<Option<usize>>>,
    settlements: Cell<usize>,
}

impl TerminalObserver {
    fn new() -> Self {
        Self {
            server_count_promotions: Cell::new(0),
            admits: Cell::new(0),
            terminals: RefCell::new(Vec::new()),
            usages: RefCell::new(Vec::new()),
            tokens: RefCell::new(Vec::new()),
            token_eligibilities: RefCell::new(Vec::new()),
            input_tokens: RefCell::new(Vec::new()),
            settlements: Cell::new(0),
        }
    }
}

impl RequestObserver for TerminalObserver {
    fn on_server_token_count(&self, _: uuid::Uuid) {
        self.server_count_promotions
            .set(self.server_count_promotions.get() + 1);
    }
    fn on_token_eligibility(
        &self,
        _: uuid::Uuid,
        input_token_eligible: bool,
        produces_tokens: bool,
    ) {
        self.token_eligibilities
            .borrow_mut()
            .push((input_token_eligible, produces_tokens));
    }
    fn on_arrival(&self, _: uuid::Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: uuid::Uuid, _: i64, _: usize) {
        self.admits.set(self.admits.get() + 1);
    }
    fn on_token(&self, _: uuid::Uuid, at_ns: i64) {
        self.tokens.borrow_mut().push(at_ns);
    }
    fn on_usage(&self, _: uuid::Uuid, usage: ObservedUsage) {
        self.usages.borrow_mut().push(usage);
    }
    fn on_input_tokens(&self, _: uuid::Uuid, input_tokens: Option<usize>) {
        assert!(
            self.terminals.borrow().is_empty(),
            "client ISL must be reported before the terminal"
        );
        self.input_tokens.borrow_mut().push(input_tokens);
    }
    fn on_response_settled(&self, _: uuid::Uuid) {
        self.settlements.set(self.settlements.get() + 1);
    }
    fn on_terminal(&self, _: uuid::Uuid, status: ReplayTerminalStatus) {
        self.terminals.borrow_mut().push(status);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn streamed_chat_nested_cache_write_usage_reaches_measurement() {
    for details in ["prompt_tokens_details", "input_tokens_details"] {
        for alias in ["cache_write_tokens", "created_cache_tokens"] {
            for count in [0, 7] {
                let sink = collect_sink("http://127.0.0.1:1");
                let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
                let endpoint: Arc<dyn PreparedEndpoint> = registry
                    .prepare(
                        &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
                        aiperf_core::endpoints::RawEndpointConfig {
                            streaming: true,
                            use_server_token_count: true,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                    .into();
                let adapter = WorkerPreparedEndpointAdapter(endpoint.clone());
                let binding = MetadataHttpEndpointBinding::from_prepared(
                    endpoint.as_ref(),
                    &sink.base_urls,
                    "m",
                );
                let observer = TerminalObserver::new();
                let mut usage =
                    serde_json::json!({"prompt_tokens":21,"completion_tokens":3,"total_tokens":24});
                usage[details] = serde_json::json!({});
                usage[details][alias] = serde_json::json!(count);
                let terminal = serde_json::json!({"object":"chat.completion.chunk","choices":[],"usage":usage});
                let record = RequestRecord {
                    status: Some(200),
                    end_ns: Some(30),
                    responses: vec![
                        Response::Sse(SseMessage::parse(
                            "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
                            10,
                        )),
                        Response::Sse(SseMessage::parse(&format!("data: {terminal}\n\n"), 20)),
                        Response::Sse(SseMessage::parse("data: [DONE]\n\n", 25)),
                    ],
                    ..RequestRecord::started(0)
                };
                let mut report = test_report(uuid::Uuid::new_v4());
                let reduced = sink.reduce_test_report(
                    RecordReduction {
                        projected_json: None,
                        uuid: report.uuid,
                        input_length: 1,
                        sent_body: CanonicalSentBody::Bytes(br#"{"messages":[{"role":"user","content":"x"}],"max_completion_tokens":3}"#),
                        image_count_known: true,
                        endpoint: &adapter,
                        binding: &binding,
                        observer: &observer,
                        first_token_released: &Cell::new(false),
                        on_first_token: &|_| {},
                        data_policy: TurnDataPolicy::ordinary(),
                        captures_turn: false,
                        asks_for_one_token: false,
                        chat_assembler: &mut None,
                        store_requested: false,
                        endpoint_metrics: ObservedEndpointMetrics::default(),
                        streamed: None,
                        request_url: "/v1/chat/completions",
                        source: RecordSource::ClientPlane,
                    },
                    &record,
                    &mut report,
                ).unwrap();
                assert_eq!(reduced.terminal, ReplayTerminalStatus::Completed);
                let observed = observer.usages.borrow();
                assert_eq!(observed.len(), 1);
                assert_eq!(observed[0].prompt_cache_write_tokens, Some(count));
                assert_eq!(observed[0].prompt_tokens, Some(21));
            }
        }
    }
}

fn token_native_usage_case(
    endpoint_id: &str,
    use_server_token_count: bool,
    provider_prompt: Option<usize>,
    body: &[u8],
) -> (Option<usize>, Option<usize>, Option<usize>) {
    let sink = collect_sink("http://127.0.0.1:1");
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let streaming = endpoint_id == "sglang_generate";
    let endpoint: Arc<dyn PreparedEndpoint> = registry
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new(endpoint_id).unwrap(),
            aiperf_core::endpoints::RawEndpointConfig {
                streaming,
                use_server_token_count,
                ..aiperf_core::endpoints::RawEndpointConfig::default()
            },
        )
        .unwrap()
        .into();
    let adapter = WorkerPreparedEndpointAdapter(endpoint.clone());
    let binding =
        MetadataHttpEndpointBinding::from_prepared(endpoint.as_ref(), &sink.base_urls, "m");
    let observer = TerminalObserver::new();
    let mut frame = if streaming {
        serde_json::json!({"output_ids": [11, 12], "meta_info": {"finish_reason": "length"}})
    } else {
        serde_json::json!({"choices": [{"index": 0, "token_ids": [11, 12], "finish_reason": "stop"}]})
    };
    if let Some(prompt) = provider_prompt {
        if streaming {
            frame["meta_info"]["prompt_tokens"] = serde_json::json!(prompt);
            frame["meta_info"]["completion_tokens"] = serde_json::json!(2);
        } else {
            frame["usage"] = serde_json::json!({"prompt_tokens": prompt, "completion_tokens": 2, "total_tokens": prompt + 2});
        }
    }
    let frame = frame.to_string();
    let response = if streaming {
        Response::Sse(SseMessage::parse(&format!("data: {frame}\n\n"), 10))
    } else {
        Response::Text(aiperf_core::model::exchange::measure::TextResponse {
            perf_ns: 10,
            body: Bytes::copy_from_slice(frame.as_bytes()),
            text: frame,
            content_type: Some("application/json".into()),
        })
    };
    let record = RequestRecord {
        status: Some(200),
        end_ns: Some(30),
        responses: vec![response],
        ..RequestRecord::started(0)
    };
    let mut report = test_report(uuid::Uuid::new_v4());
    let reduced = sink
        .reduce_test_report(
            RecordReduction {
                projected_json: None,
                uuid: report.uuid,
                input_length: 1,
                sent_body: CanonicalSentBody::Bytes(body),
                image_count_known: false,
                endpoint: &adapter,
                binding: &binding,
                observer: &observer,
                first_token_released: &Cell::new(false),
                on_first_token: &|_| {},
                data_policy: TurnDataPolicy::ordinary(),
                captures_turn: false,
                asks_for_one_token: false,
                chat_assembler: &mut None,
                store_requested: false,
                endpoint_metrics: ObservedEndpointMetrics::default(),
                streamed: None,
                request_url: if streaming {
                    "/sglang/generate"
                } else {
                    "/inference/v1/generate"
                },
                source: RecordSource::ClientPlane,
            },
            &record,
            &mut report,
        )
        .unwrap();
    assert_eq!(reduced.terminal, ReplayTerminalStatus::Completed);
    let usages = observer.usages.borrow();
    assert_eq!(usages.len(), 1);
    (
        usages[0].prompt_tokens,
        usages[0].completion_tokens,
        usages[0].total_tokens,
    )
}

#[tokio::test(flavor = "current_thread")]
async fn token_native_usage_preserves_provider_counts_and_server_authority() {
    for endpoint_id in ["sglang_generate", "vllm_generate"] {
        let body = if endpoint_id == "sglang_generate" {
            br#"{"input_ids":[11,12,11,12,21]}"#.as_slice()
        } else {
            br#"{"token_ids":[11,12,11,12,21]}"#.as_slice()
        };
        for use_server_token_count in [false, true] {
            for provider_prompt in [None, Some(5), Some(0)] {
                let prompt = provider_prompt.or((!use_server_token_count).then_some(5));
                let completion = (provider_prompt.is_some()
                    || !use_server_token_count
                    || endpoint_id == "vllm_generate")
                    .then_some(2);
                assert_eq!(
                    token_native_usage_case(
                        endpoint_id,
                        use_server_token_count,
                        provider_prompt,
                        body
                    ),
                    (
                        prompt,
                        completion,
                        prompt.zip(completion).map(|(p, c)| p + c)
                    ),
                    "{endpoint_id}, server={use_server_token_count}, provider={provider_prompt:?}"
                );
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn token_native_usage_does_not_invent_prompt_from_missing_sent_ids() {
    for endpoint_id in ["sglang_generate", "vllm_generate"] {
        for body in [
            b"not-json".as_slice(),
            b"[]".as_slice(),
            b"{}".as_slice(),
            br#"{"input_ids":[],"token_ids":[]}"#.as_slice(),
            br#"{"input_ids":"bad","token_ids":{}}"#.as_slice(),
        ] {
            assert_eq!(
                token_native_usage_case(endpoint_id, false, None, body),
                (None, Some(2), None),
                "{endpoint_id}: {body:?}"
            );
            assert_eq!(
                token_native_usage_case(endpoint_id, false, Some(0), body),
                (Some(0), Some(2), Some(2))
            );
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn agent_provider_capture_failure_and_tool_only_validity_reach_record_terminal() {
    let completed = r#"{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":3,"output_tokens":2}}}"#;
    // Each invalid case pins its typed capture failure AND the faithful
    // record-level diagnostic fragment: truncation names the missing
    // provider terminal event, a frame violation names frame validation,
    // and neither blames the bounded capture envelope. The fourth element
    // pins the canonical-output observation where it matters: a tool-only
    // truncation proves its paid prefix through the captured fragment, and
    // a stream that ended before any decoded frame observed nothing.
    type CaptureCase = (
        &'static str,
        Vec<&'static str>,
        Option<(DispatchFailure, &'static str)>,
        Option<bool>,
        Option<bool>,
    );
    let cases: [CaptureCase; 6] = [
        (
            "responses",
            vec![
                r#"{"type":"response.output_text.delta","delta":"hello"}"#,
                "{broken",
                completed,
            ],
            Some((
                DispatchFailure::MalformedStream,
                "provider stream frame failed canonical capture validation",
            )),
            None,
            Some(true),
        ),
        (
            "messages",
            vec![
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":2}}"#,
            ],
            Some((
                DispatchFailure::StreamTruncated,
                "provider stream ended before its terminal lifecycle event",
            )),
            Some(true),
            Some(true),
        ),
        (
            // A tool-only stream truncated before `message_stop`: no text
            // timing witness exists; the captured tool-call fragment is
            // the canonical-output evidence.
            "messages",
            vec![
                r#"{"type":"message_start","message":{"usage":{"input_tokens":25}}}"#,
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"c1","name":"bash","input":{}}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}"#,
            ],
            Some((
                DispatchFailure::StreamTruncated,
                "provider stream ended before its terminal lifecycle event",
            )),
            Some(true),
            Some(true),
        ),
        (
            // A clean end-of-stream before ANY decoded frame (here: an
            // empty body) is a truncation for a bound provider dialect,
            // never a frame-validation failure.
            "messages",
            vec![],
            Some((
                DispatchFailure::StreamTruncated,
                "provider stream ended before its terminal lifecycle event",
            )),
            Some(false),
            Some(false),
        ),
        (
            "messages",
            vec![
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}"#,
                r#"{"type":"error","error":{"type":"overloaded_error"}}"#,
            ],
            Some((
                DispatchFailure::MalformedStream,
                "provider stream frame failed canonical capture validation",
            )),
            None,
            Some(false),
        ),
        (
            "messages",
            vec![
                r#"{"type":"message_start","message":{"usage":{"input_tokens":3}}}"#,
                r#"{"type":"content_block_start","index":4,"content_block":{"type":"tool_use","id":"c1","name":"bash","input":{}}}"#,
                r#"{"type":"content_block_stop","index":4}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}"#,
                r#"{"type":"message_stop"}"#,
            ],
            None,
            None,
            None,
        ),
    ];
    for (dialect, frames, expected_failure, expected_output_observed, expected_usage_observed) in
        cases
    {
        let is_valid = expected_failure.is_none();
        let sink = collect_sink("http://127.0.0.1:1");
        let endpoint = prepared_streaming(dialect);
        let adapter = WorkerPreparedEndpointAdapter(endpoint.clone());
        let binding =
            MetadataHttpEndpointBinding::from_prepared(endpoint.as_ref(), &sink.base_urls, "m");
        let observer = TerminalObserver::new();
        let first_token = Cell::new(None);
        let cap = std::num::NonZeroU32::new(8192).unwrap();
        let mut assembler = Some(ChatToolCallAssembler::for_capture(cap, cap, None, false));
        // Mirror the dispatch path: the provider-terminal requirement is
        // bound from the endpoint identity before any frame.
        assembler
            .as_mut()
            .unwrap()
            .expect_provider_terminal(dialect);
        let record = RequestRecord {
            status: Some(200),
            end_ns: Some(30),
            responses: frames
                .iter()
                .enumerate()
                .map(|(index, data)| {
                    Response::Sse(SseMessage::parse(
                        &format!("event: provider\ndata: {data}"),
                        index as i64 + 1,
                    ))
                })
                .collect(),
            ..RequestRecord::started(0)
        };
        let uuid = uuid::Uuid::new_v4();
        let mut report = test_report(uuid);
        let reduced = sink
            .reduce_test_report(
                RecordReduction {
                    projected_json: None,
                    uuid,
                    input_length: 3,
                    sent_body: CanonicalSentBody::Bytes(b"{}"),
                    image_count_known: false,
                    endpoint: &adapter,
                    binding: &binding,
                    observer: &observer,
                    first_token_released: &Cell::new(false),
                    on_first_token: &|ns| first_token.set(Some(ns)),
                    data_policy: TurnDataPolicy::ordinary(),
                    captures_turn: false,
                    asks_for_one_token: false,
                    chat_assembler: &mut assembler,
                    store_requested: false,
                    endpoint_metrics: ObservedEndpointMetrics::default(),
                    streamed: None,
                    request_url: "/fixture",
                    source: RecordSource::ClientPlane,
                },
                &record,
                &mut report,
            )
            .unwrap();
        emit_test_report(&observer, &mut report).await;
        let expected = if is_valid {
            ReplayTerminalStatus::Completed
        } else {
            ReplayTerminalStatus::Failed
        };
        assert_eq!(reduced.terminal, expected);
        assert_eq!(*observer.terminals.borrow(), vec![expected]);
        let capture = reduced.chat_capture.unwrap();
        if is_valid {
            assert!(capture.failure.is_none());
            assert_eq!(
                capture.message.unwrap().tool_calls[0].function.arguments,
                "{}"
            );
            assert!(
                first_token.get().is_none(),
                "no synthetic text timing for tool metadata only"
            );
            assert_eq!(reduced.observed_usage.prompt_tokens, Some(3));
            assert_eq!(reduced.observed_usage.completion_tokens, Some(2));
        } else {
            let (failure, message_fragment) = expected_failure.unwrap();
            assert_eq!(capture.failure, Some(failure), "{dialect}: {frames:?}");
            if let Some(observed) = expected_output_observed {
                assert_eq!(
                    capture.canonical_output_observed, observed,
                    "{dialect}: canonical output observation"
                );
            }
            if let Some(usage_observed) = expected_usage_observed {
                assert_eq!(
                    capture.positive_output_usage_observed, usage_observed,
                    "{dialect}: sticky positive output-usage observation"
                );
            }
            let error = reduced
                .invalid_result_error
                .expect("a provider capture failure carries a record diagnostic");
            assert!(
                error.message.contains(message_fragment),
                "{dialect}: {:?} must contain {message_fragment:?}",
                error.message
            );
            assert!(
                !error.message.contains("bounded canonical capture"),
                "{dialect}: the diagnostic must not blame the capture envelope: {:?}",
                error.message
            );
            if failure == DispatchFailure::StreamTruncated {
                // Honest progress evidence: the number of frames retained
                // before the clean end-of-stream, and never a fabricated
                // terminal event or usage synthesis.
                assert!(
                    error
                        .message
                        .contains(&format!("after {} captured frames", record.responses.len())),
                    "{dialect}: {:?}",
                    error.message
                );
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn replay_defers_counts_and_never_reuses_them_for_redacted_execution_text() {
    let sink = collect_sink("http://127.0.0.1:1").with_optional_token_accounting(Some(
        aiperf_core::request_execution::token_accounting::RecordTokenAccounting::endpoint(
            std::sync::Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
            false,
        ),
    ));
    let endpoint = prepared_streaming("chat");
    let reference = PreparedEndpointReference {
        key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
        endpoint_id: EndpointId::new("chat").unwrap(),
    };
    for secret in [None, Some("unrelated"), Some("credential")] {
        let redacted = secret == Some("credential");
        let mut record = RequestRecord::started(0);
        record.status = Some(200);
        record.end_ns = Some(10);
        record.responses.push(Response::Sse(SseMessage::parse(
            &format!(
                "data: {}\n\n",
                serde_json::json!({
                    "choices": [{"index": 0, "delta": {"content": "credential"}}],
                })
            ),
            5,
        )));
        if let Some(secret) = secret {
            record.secret_values =
                aiperf_core::model::exchange::redact::SecretValues::new([secret.into()]);
        }
        let observer = TerminalObserver::new();
        let mut report = test_report(uuid::Uuid::new_v4());
        let dispatch = sink
            .replay_collected_record(
                RecordReplayRequest {
                    uuid: report.uuid,
                    endpoint: &reference,
                    model: "m",
                    request_body: None,
                    request_path: "/v1/chat/completions",
                    record,
                },
                endpoint.clone(),
                10,
                &observer,
                0,
                &mut report,
            )
            .await
            .unwrap();
        assert_eq!(dispatch.outcome.model_response.client_output_tokens, None);
        assert_eq!(
            dispatch.outcome.to_turn_response().client_completion_tokens,
            None
        );
        assert_eq!(dispatch.outcome.completion_tokens, None);
        if redacted {
            assert_ne!(dispatch.outcome.response_text, "credential");
        }
    }
}

/// The client ISL is counted after the response, from the exact sent body,
/// through the endpoint's own extraction -- never from the authored
/// pre-send length, which is only the fallback for an unknown body.
#[tokio::test(flavor = "current_thread")]
async fn reduction_counts_client_isl_from_the_sent_body_after_the_response() {
    let sink = collect_sink("http://127.0.0.1:1").with_optional_token_accounting(Some(
        crate::kernel::test_util::off_reactor_input_accounting(),
    ));
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let endpoint: Arc<dyn PreparedEndpoint> = registry
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
            aiperf_core::endpoints::RawEndpointConfig::default(),
        )
        .unwrap()
        .into();
    let adapter = WorkerPreparedEndpointAdapter(endpoint.clone());
    let binding =
        MetadataHttpEndpointBinding::from_prepared(endpoint.as_ref(), &sink.base_urls, "m");
    for (sent_body, expected) in [
        (
            &br#"{"model":"m","messages":[{"role":"user","content":"hello"}]}"#[..],
            Some(5),
        ),
        (&b"not json"[..], None),
    ] {
        let observer = TerminalObserver::new();
        let mut record = RequestRecord::started(0);
        record.end_ns = Some(10);
        record.status = Some(500);
        let uuid = uuid::Uuid::new_v4();
        let mut report = test_report(uuid);
        let reduced = sink
            .reduce_test_report(
                RecordReduction {
                    projected_json: None,
                    uuid,
                    // The authored length must not leak into the client ISL.
                    input_length: 999,
                    sent_body: CanonicalSentBody::Bytes(sent_body),
                    image_count_known: false,
                    endpoint: &adapter,
                    binding: &binding,
                    observer: &observer,
                    first_token_released: &Cell::new(false),
                    on_first_token: &|_| {},
                    data_policy: TurnDataPolicy::ordinary(),
                    captures_turn: false,
                    asks_for_one_token: false,
                    chat_assembler: &mut None,
                    store_requested: false,
                    endpoint_metrics: ObservedEndpointMetrics::default(),
                    streamed: None,
                    request_url: "http://127.0.0.1:1",
                    source: RecordSource::ListenerReplay,
                },
                &record,
                &mut report,
            )
            .unwrap();
        assert_eq!(reduced.terminal, ReplayTerminalStatus::Failed);
        emit_test_report(&observer, &mut report).await;
        assert_eq!(*observer.input_tokens.borrow(), vec![expected]);
    }
}

#[tokio::test]
async fn preparation_failure_accounts_optional_canonical_input_before_terminal() {
    let local = tokio::task::LocalSet::new();
    local.run_until(async {
            let sink = collect_sink("http://127.0.0.1:1")
                .with_optional_token_accounting(Some(crate::kernel::test_util::off_reactor_input_accounting()));
            let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
            for (name, body, expected) in [
                ("chat", &br#"{"messages":[{"role":"user","content":"hello"}]}"#[..], Some(5)),
                ("responses", &br#"{"input":"hello"}"#[..], Some(5)),
                ("responses", &br#"{"input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.invalid/image.png"}]}]}"#[..], None),
            ] {
                let endpoint: Arc<dyn PreparedEndpoint> = registry.prepare(&aiperf_core::registry::registry_id::RegistryId::new(name).unwrap(),
                aiperf_core::endpoints::RawEndpointConfig::default(),).unwrap().into();
                let observer = TerminalObserver::new();
                let mut request = collect_request(
                    Some(aiperf_core::segment_store::body_plan::RequestBody::wire(Bytes::copy_from_slice(body))),
                    None,
                );
                request.input_length = 999;
                request.headers.insert("x-invalid".to_owned(), "\n".to_owned());
                let error = Box::pin(sink.collect_test_report(
                    request, endpoint.clone(), "m",
                    EndpointDispatchHooks::new(&observer, &|_| {}, None, TurnDataPolicy::ordinary()),
                )).await.map(|_| ()).expect_err("malformed header must fail preparation");
                assert!(error.to_string().contains("invalid request header value"), "{error}");
                assert_eq!(*observer.input_tokens.borrow(), vec![expected], "{name}");
                // Collected dispatch leaves error-terminal emission to
                // its measurement owner, exercised by the credit e2e.
                // Its counts-only report never settles the response.
                assert!(observer.terminals.borrow().is_empty());
                assert_eq!(observer.settlements.get(), 0, "{name}");
            }
        }).await;
}

struct AnthropicTemplateTokenizer {
    renders: bool,
}

impl aiperf_core::model::exchange::TextTokenizer for AnthropicTemplateTokenizer {
    fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
        aiperf_core::model::exchange::TextTokenizer::encode(
            &aiperf_core::tokenizers::ScalarOnlyTokenizer,
            text,
        )
    }

    fn decode(&self, ids: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
        aiperf_core::model::exchange::TextTokenizer::decode(
            &aiperf_core::tokenizers::ScalarOnlyTokenizer,
            ids,
        )
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }
    fn eos_token_id(&self) -> Option<u32> {
        None
    }
    fn name(&self) -> &str {
        "anthropic-template-fixture"
    }

    fn apply_chat_template(
        &self,
        messages: &[Value],
        add_generation_prompt: bool,
    ) -> aiperf_core::model::exchange::TokenizerResult<Option<Vec<u32>>> {
        assert!(add_generation_prompt);
        assert_eq!(
            messages,
            &[
                serde_json::json!({"role":"user","content":"ask"}),
                serde_json::json!({"role":"assistant","content":""}),
                serde_json::json!({"role":"user","content":""}),
            ]
        );
        if !self.renders {
            return Ok(None);
        }
        let mut rendered = messages
            .iter()
            .map(|message| {
                format!(
                    "{}:{}|",
                    message["role"].as_str().unwrap(),
                    message["content"].as_str().unwrap()
                )
            })
            .collect::<String>();
        rendered.push_str("assistant:");
        assert_eq!(rendered, "user:ask|assistant:|user:|assistant:");
        self.encode(&rendered).map(Some)
    }
}

fn local_system_tokenizer(template: &str) -> aiperf_core::tokenizers::HuggingFaceTokenizer {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("tokenizer.json"), serde_json::to_vec(&serde_json::json!({
            "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
            "normalizer":null, "pre_tokenizer":{"type":"Whitespace"}, "post_processor":null, "decoder":null,
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"system":1,"first":2,"second":3,"user":4,"ask":5,"assistant":6},"unk_token":"[UNK]"}
        })).unwrap()).unwrap();
    std::fs::write(
        directory.path().join("tokenizer_config.json"),
        serde_json::to_vec(&serde_json::json!({
            "chat_template":template
        }))
        .unwrap(),
    )
    .unwrap();
    aiperf_core::tokenizers::HuggingFaceTokenizer::from_directory(directory.path()).unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn anthropic_templated_input_accounting_matches_sent_wire() {
    use aiperf_core::endpoints::models::Turn;
    use aiperf_core::model::exchange::credit::CreditPhase;
    use aiperf_core::request_execution::token_accounting::RecordTokenAccounting;
    use serde_json::json;
    use {
        aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedRequest,
        aiperf_core::endpoints::RawEndpointConfig,
    };

    async fn reply(State(captured): State<Arc<Mutex<Vec<Bytes>>>>, body: Bytes) -> Json<Value> {
        captured.lock().unwrap().push(body);
        Json(
            json!({"type":"message","content":[{"type":"text","text":"ok"}],
                "usage":{"input_tokens":777,"output_tokens":1}}),
        )
    }

    tokio::task::LocalSet::new().run_until(async {
            let captured = Arc::new(Mutex::new(Vec::new()));
            let app = Router::new().route("/v1/messages", post(reply)).with_state(captured.clone());
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let endpoint: Arc<dyn PreparedEndpoint> = EndpointRegistry::builtin().unwrap().prepare(&EndpointId::new("messages").unwrap(), RawEndpointConfig::default(),).unwrap().into();
            let messages = vec![
                json!({"role":"user","content":"ask"}),
                json!({"role":"assistant","content":[{"type":"tool_use","name":"lookup","input":{"q":"x"}}]}),
                json!({"role":"user","content":[
                    {"type":"tool_result","content":"done"},
                    {"type":"tool_result","content":[{"type":"text","text":"nested"}]}
                ]}),
            ];
            let tools = vec![json!({"name":"lookup","description":"find","input_schema":{"type":"object"}})];
            let turns = [Turn {
                raw_messages: Some(messages.clone()), raw_tools: Some(tools.clone()), ..Turn::default()
            }];
            let prepared = PreparedRequest::new("m", &turns, None, None, CreditPhase::Profiling, None, None, None);
            let bytes = endpoint.format_payload(&prepared).unwrap().materialize_standalone().unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), json!({
                "model":"m", "messages":messages, "max_tokens":1024, "tools":tools
            }));
            for (apply_template, renders, expected) in [(true, true, "user:ask|assistant:|user:|assistant:".len() + 58), (true, false, 62), (false, true, 62)] {
                let sink = collect_sink(&base).with_optional_token_accounting(Some(RecordTokenAccounting::endpoint(
                    Arc::new(AnthropicTemplateTokenizer { renders }), apply_template,
                )));
                let mut request = collect_request(Some(aiperf_core::segment_store::body_plan::RequestBody::wire(bytes.clone())), None);
                request.streaming = false;
                request.input_length = 999;
                let observer = TerminalObserver::new();
                let result = Box::pin(sink.collect_test_report(
                    request, endpoint.clone(), "m", EndpointDispatchHooks::new(
                        &observer, &|_| {}, None, TurnDataPolicy::ordinary(),
                    ),
                )).await.unwrap();
                assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
                assert_eq!(result.outcome.prompt_tokens, Some(777));
                assert_eq!(*observer.input_tokens.borrow(), vec![Some(expected)]);
                assert_eq!(*observer.terminals.borrow(), vec![ReplayTerminalStatus::Completed]);
            }
            let mut expected_bodies = vec![bytes.clone(); 3];
            use {aiperf_core::model::exchange::TextTokenizer};
            let supported = "{% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}";
            let rejecting = format!("{{% if messages[0]['role'] == 'system' %}}{{{{ raise_exception('unsupported system') }}}}{{% endif %}}{supported}");
            let ignoring = "{% for message in messages %}{% if message['role'] != 'system' %}{{ message['role'] }} {{ message['content'] }} {% endif %}{% endfor %}{% if add_generation_prompt %}assistant{% endif %}";
            for (template, enabled, has_system, expected_ids, expected_count) in [
                (supported, true, true, Some(vec![1, 2, 3, 4, 5, 6]), 6),
                (rejecting.as_str(), true, true, None, 3),
                (supported, false, true, Some(vec![1, 2, 3, 4, 5, 6]), 3),
                (ignoring, true, true, Some(vec![4, 5, 6]), 3),
                (rejecting.as_str(), true, false, Some(vec![4, 5, 6]), 3),
            ] {
                let tokenizer = Arc::new(local_system_tokenizer(template));
                let raw_system = vec![json!({"type":"text","text":"first ","cache_control":{"type":"ephemeral"},"vendor":7}), json!({"type":"text","text":"second"})];
                let turns = [Turn {
                    raw_messages: Some(vec![json!({"role":"user","content":"ask"})]),
                    raw_system: has_system.then(|| raw_system.clone()),
                    ..Turn::default()
                }];
                let prepared = PreparedRequest::new("m", &turns, None, None, CreditPhase::Profiling, None, None, None);
                let bytes = endpoint.format_payload(&prepared).unwrap().materialize_standalone().unwrap();
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                let mut expected_body = json!({"model":"m","messages":[{"role":"user","content":"ask"}],"max_tokens":1024});
                if has_system {
                    expected_body["system"] = json!(raw_system);
                }
                assert_eq!(body, expected_body);
                let inputs = endpoint.extract_payload_inputs(&body);
                let normalized = inputs.messages.as_ref().unwrap();
                let mut expected_messages = vec![];
                if has_system {
                    expected_messages.push(json!({"role":"system","content":"first second"}));
                }
                expected_messages.push(json!({"role":"user","content":"ask"}));
                assert_eq!(normalized, &expected_messages);
                assert_eq!(tokenizer.apply_chat_template(normalized, true).unwrap(), expected_ids);
                assert_eq!(tokenizer.encode("system first second user ask assistant").unwrap(), [1, 2, 3, 4, 5, 6]);
                assert_eq!(tokenizer.encode("first second ask").unwrap(), [2, 3, 5]);
                let sink = collect_sink(&base).with_optional_token_accounting(Some(RecordTokenAccounting::endpoint(tokenizer, enabled)));
                for _ in 0..3 {
                    let mut request = collect_request(Some(aiperf_core::segment_store::body_plan::RequestBody::wire(bytes.clone())), None);
                    request.streaming = false;
                    request.input_length = 999;
                    let observer = TerminalObserver::new();
                    let result = Box::pin(sink.collect_test_report(
                        request, endpoint.clone(), "m", EndpointDispatchHooks::new(
                            &observer, &|_| {}, None, TurnDataPolicy::ordinary(),
                        ),
                    )).await.unwrap();
                    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
                    assert_eq!(result.outcome.prompt_tokens, Some(777));
                    assert_eq!(*observer.input_tokens.borrow(), vec![Some(expected_count)]);
                    assert_eq!(*observer.terminals.borrow(), vec![ReplayTerminalStatus::Completed]);
                    expected_bodies.push(bytes.clone());
                }
            }
            server.abort();
            assert_eq!(*captured.lock().unwrap(), expected_bodies);
        }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn typed_comma_audio_normalization_reaches_actual_http_wire() {
    use aiperf_core::model::exchange::credit::CreditPhase;
    use axum::extract::OriginalUri;
    use serde_json::json;
    use {
        aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedRequest,
        aiperf_core::endpoints::RawEndpointConfig,
    };
    use {aiperf_core::endpoints::models::Media, aiperf_core::endpoints::models::Turn};

    async fn reply(
        State(captured): State<Arc<Mutex<Vec<Bytes>>>>,
        OriginalUri(uri): OriginalUri,
        body: Bytes,
    ) -> Json<Value> {
        captured.lock().unwrap().push(body);
        Json(if uri.path() == "/v1/responses" {
            json!({"object":"response","status":"completed","output":[
                {"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}
            ]})
        } else {
            json!({"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]})
        })
    }

    tokio::task::LocalSet::new()
        .run_until(async {
            let captured = Arc::new(Mutex::new(Vec::new()));
            let app = Router::new()
                .route("/v1/chat/completions", post(reply))
                .route("/v1/responses", post(reply))
                .with_state(captured.clone());
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let sink = collect_sink(&format!("http://{}", listener.local_addr().unwrap()));
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let registry = EndpointRegistry::builtin().unwrap();
            let mut expected = Vec::new();
            for dialect in ["chat", "responses"] {
                let endpoint: Arc<dyn PreparedEndpoint> = registry
                    .prepare(
                        &EndpointId::new(dialect).unwrap(),
                        RawEndpointConfig::default(),
                    )
                    .unwrap()
                    .into();
                for (audio, format) in [
                    ("data:audio/wav,AQID", "wav"),
                    ("data:audio/wav;base64,AQID", "wav"),
                    ("wav,AQID", "wav"),
                    ("mp3,AQID", "mp3"),
                ] {
                    let turns = [Turn {
                        audios: vec![Media::new(vec![audio.into()])],
                        ..Turn::default()
                    }];
                    let prepared = PreparedRequest::new(
                        "m",
                        &turns,
                        None,
                        None,
                        CreditPhase::Profiling,
                        None,
                        None,
                        None,
                    );
                    let bytes = endpoint
                        .format_payload(&prepared)
                        .unwrap()
                        .materialize_standalone()
                        .unwrap();
                    let body: Value = serde_json::from_slice(&bytes).unwrap();
                    let items = if dialect == "chat" {
                        &body["messages"]
                    } else {
                        &body["input"]
                    };
                    assert_eq!(
                        items[0]["content"][0],
                        json!({"type":"input_audio","input_audio":{"data":"AQID","format":format}})
                    );
                    let mut request = collect_request(
                        Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                            bytes.clone(),
                        )),
                        None,
                    );
                    request.streaming = false;
                    let observer = TerminalObserver::new();
                    let result = Box::pin(sink.collect_test_report(
                        request,
                        endpoint.clone(),
                        "m",
                        EndpointDispatchHooks::new(
                            &observer,
                            &|_| {},
                            None,
                            TurnDataPolicy::ordinary(),
                        ),
                    ))
                    .await
                    .unwrap();
                    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
                    expected.push(bytes);
                }
            }
            for (dialect, audio) in [
                ("chat", "wav"),
                ("responses", "wav"),
                ("messages", "wav,AQID"),
            ] {
                let endpoint: Arc<dyn PreparedEndpoint> = registry
                    .prepare(
                        &EndpointId::new(dialect).unwrap(),
                        RawEndpointConfig::default(),
                    )
                    .unwrap()
                    .into();
                let turns = [Turn {
                    audios: vec![Media::new(vec![audio.into()])],
                    ..Turn::default()
                }];
                let prepared = PreparedRequest::new(
                    "m",
                    &turns,
                    None,
                    None,
                    CreditPhase::Profiling,
                    None,
                    None,
                    None,
                );
                assert!(endpoint.format_payload(&prepared).is_err());
            }
            server.abort();
            assert_eq!(*captured.lock().unwrap(), expected);
        })
        .await;
}

#[tokio::test]
async fn capture_validation_before_preparation_accounts_attempted_input() {
    tokio::task::LocalSet::new().run_until(async {
            let sink = collect_sink("http://127.0.0.1:1")
                .with_optional_token_accounting(Some(crate::kernel::test_util::off_reactor_input_accounting()));
            let endpoint = prepared_streaming("responses");
            for (body, expected) in [
                (&br#"{"messages":[{"role":"user","content":"hello"}]}"#[..], Some(5)),
                (&br#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.invalid/a.png"}}]}]}"#[..], None),
            ] {
                let mut request = collect_request(Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                    Bytes::copy_from_slice(body),
                )), None);
                request.streaming = false;
                request.headers.insert("x-invalid".into(), "\n".into());
                request.response_capture = ResponseCapture::ChatMessage {
                    max_response_bytes: std::num::NonZeroU32::new(1024).unwrap(),
                    max_retained_bytes: std::num::NonZeroU32::new(1024).unwrap(),
                    max_tool_calls: None,
                };
                let observer = TerminalObserver::new();
                let error = sink.collect_test_report(
                    request, endpoint.clone(), "m", EndpointDispatchHooks::new(
                        &observer, &|_| {}, None, TurnDataPolicy::ordinary(),
                    ),
                ).await.err().unwrap();
                assert!(error.to_string().contains("typed chat capture requires streaming"));
                assert_eq!(*observer.input_tokens.borrow(), vec![expected]);
                assert!(observer.terminals.borrow().is_empty());
                assert_eq!(observer.settlements.get(), 0);
            }
        }).await;
}

#[tokio::test]
async fn failed_preparation_respects_per_record_server_count_authority() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let endpoint = prepared_streaming("chat");
            for run_default in [false, true] {
                for profile_mode in [false, true] {
                    let sink = collect_sink("http://127.0.0.1:1").with_optional_token_accounting(
                        Some(crate::kernel::test_util::off_reactor_input_accounting()),
                    );
                    let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
                    let observer = NativeMetricsObserver::new(
                        clock.clone(),
                        clock.now_ns(),
                        aiperf_core::model::metrics::MetricsConfig {
                            use_server_token_count: run_default,
                            ..Default::default()
                        },
                    );
                    let mut request = collect_request(
                        Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                            Bytes::from_static(
                                br#"{"messages":[{"role":"user","content":"hello"}]}"#,
                            ),
                        )),
                        None,
                    );
                    request.input_length = 999;
                    request.headers.insert("x-invalid".into(), "\n".into());
                    observer.register_metadata(
                        request.uuid,
                        aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
                            use_server_token_count: Some(profile_mode),
                            ..Default::default()
                        },
                    );
                    observer.on_arrival(request.uuid, 0, 999, 2);
                    let result = sink
                        .collect_test_report(
                            request,
                            endpoint.clone(),
                            "m",
                            EndpointDispatchHooks::new(
                                &observer,
                                &|_| {},
                                None,
                                TurnDataPolicy::ordinary(),
                            ),
                        )
                        .await;
                    assert!(result.is_err());
                    let records = observer.finish_with_records().records;
                    assert_eq!(records.len(), 1);
                    let ingest = &records[0].1;
                    assert!(ingest.errored);
                    assert_eq!(ingest.tokens.uses_server_counts, profile_mode);
                    assert_eq!(ingest.tokens.input, (!profile_mode).then_some(5));
                    assert_eq!(ingest.tokens.client_input, (!profile_mode).then_some(5));
                    assert_eq!(ingest.tokens.server_error_input, None);
                }
            }
        })
        .await;
}

#[tokio::test]
async fn canonical_input_survives_capture_and_continuation_validation_failures() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let sink = collect_sink("http://127.0.0.1:1").with_optional_token_accounting(Some(
                crate::kernel::test_util::off_reactor_input_accounting(),
            ));
            let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
            let responses: Arc<dyn PreparedEndpoint> = registry
                .prepare(
                    &aiperf_core::registry::registry_id::RegistryId::new("responses").unwrap(),
                    aiperf_core::endpoints::RawEndpointConfig::default(),
                )
                .unwrap()
                .into();
            sink.seed_responses_continuation("session", "resp-previous");
            let observer = TerminalObserver::new();
            let mut request = collect_request(
                Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                    Bytes::from_static(br#"{"input":"hello"}"#),
                )),
                None,
            );
            request.input_length = 999;
            let result = sink
                .collect_session_test_report(
                    request,
                    responses.clone(),
                    "m",
                    Some("session"),
                    None,
                    EndpointDispatchHooks::new(
                        &observer,
                        &|_| {},
                        None,
                        TurnDataPolicy::ordinary(),
                    ),
                )
                .await;
            assert!(
                result
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("must contain an input array")
            );
            assert_eq!(*observer.input_tokens.borrow(), vec![Some(5)]);
            assert!(observer.terminals.borrow().is_empty());
            assert_eq!(observer.settlements.get(), 0);

            let chat = prepared_streaming("chat");
            for (body, expected) in [
                (
                    &br#"{"messages":[{"role":"user","content":"hello"}],"logprobs":true}"#[..],
                    Some(5),
                ),
                (&b"not json"[..], None),
            ] {
                let observer = TerminalObserver::new();
                let mut request = collect_request(
                    Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                        Bytes::copy_from_slice(body),
                    )),
                    None,
                );
                request.response_capture = ResponseCapture::ChatMessage {
                    max_response_bytes: std::num::NonZeroU32::new(1024).unwrap(),
                    max_retained_bytes: std::num::NonZeroU32::new(1024).unwrap(),
                    max_tool_calls: None,
                };
                let result = sink
                    .collect_test_report(
                        request,
                        chat.clone(),
                        "m",
                        EndpointDispatchHooks::new(
                            &observer,
                            &|_| {},
                            None,
                            TurnDataPolicy::ordinary(),
                        ),
                    )
                    .await;
                assert!(result.is_err());
                assert_eq!(*observer.input_tokens.borrow(), vec![expected]);
                assert!(observer.terminals.borrow().is_empty());
                assert_eq!(observer.settlements.get(), 0);
            }
        })
        .await;
}

#[tokio::test]
async fn all_http_paths_report_selected_endpoint_token_eligibility() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let sink = collect_sink("http://127.0.0.1:1");
            let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
            for (name, expected) in [
                ("chat", (true, true)),
                ("vllm_generate", (true, true)),
                ("sglang_generate", (true, true)),
                ("audio_transcription", (false, false)),
            ] {
                let endpoint: Arc<dyn PreparedEndpoint> = registry
                    .prepare(
                        &aiperf_core::registry::registry_id::RegistryId::new(name).unwrap(),
                        aiperf_core::endpoints::RawEndpointConfig {
                            streaming: name != "audio_transcription",
                            ..aiperf_core::endpoints::RawEndpointConfig::default()
                        },
                    )
                    .unwrap()
                    .into();
                let invalid_request = || {
                    let mut request = collect_request(None, None);
                    // Fail request preparation deterministically, before IO.
                    request
                        .headers
                        .insert("x-invalid".to_owned(), "\n".to_owned());
                    request
                };
                let ordinary = TerminalObserver::new();
                assert!(
                    Box::pin(sink.collect_test_report(
                        invalid_request(),
                        endpoint.clone(),
                        "m",
                        EndpointDispatchHooks::new(
                            &ordinary,
                            &|_| {},
                            None,
                            TurnDataPolicy::ordinary()
                        )
                    ))
                    .await
                    .is_err()
                );
                assert_eq!(
                    *ordinary.token_eligibilities.borrow(),
                    vec![expected],
                    "ordinary {name}"
                );
                let collected = TerminalObserver::new();
                let adapter = WorkerPreparedEndpointAdapter(endpoint.clone());
                let binding = MetadataHttpEndpointBinding::from_prepared(
                    endpoint.as_ref(),
                    &sink.base_urls,
                    "m",
                );
                let mut record = RequestRecord::started(0);
                record.end_ns = Some(10);
                record.status = Some(500);
                let mut report = test_report(uuid::Uuid::new_v4());
                sink.reduce_test_report(
                    RecordReduction {
                        projected_json: None,
                        uuid: uuid::Uuid::new_v4(),
                        input_length: 2,
                        sent_body: CanonicalSentBody::Bytes(&[]),
                        image_count_known: false,
                        endpoint: &adapter,
                        binding: &binding,
                        observer: &collected,
                        first_token_released: &Cell::new(false),
                        on_first_token: &|_| {},
                        data_policy: TurnDataPolicy::ordinary(),
                        captures_turn: false,
                        asks_for_one_token: false,
                        chat_assembler: &mut None,
                        store_requested: false,
                        endpoint_metrics: ObservedEndpointMetrics::default(),
                        streamed: None,
                        request_url: "http://127.0.0.1:1",
                        source: RecordSource::ListenerReplay,
                    },
                    &record,
                    &mut report,
                )
                .unwrap();
                assert_eq!(
                    *collected.token_eligibilities.borrow(),
                    vec![expected],
                    "collected {name}"
                );
            }
        })
        .await;
}

fn collect_request(
    body: Option<aiperf_core::segment_store::body_plan::RequestBody>,
    cancel_after_ns: Option<i64>,
) -> Request {
    Request {
        uuid: uuid::Uuid::new_v4(),
        input_length: 2,
        max_output_tokens: 2,
        prompt_text: Some("collected prompt".to_string()),
        body,
        headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        streaming: true,
        x_correlation_id: None,
        is_final_turn: true,
        response_capture: ResponseCapture::Auto,
        cancel_after_ns,
        url_index: None,
        image_count: None,
        num_choices: None,
        recorded_api_time_ns: None,
        recorded_ttft_ns: None,
        current_turn_boundary: None,
        asks_for_one_token: false,
    }
}

/// Sink config for dispatch fixtures that pin non-timing behavior.
///
/// `ClientConfig::default()` carries the oracle's six-hour endpoint
/// deadline (`DEFAULT_TOTAL_TIMEOUT_NS`), which the transport arms as a
/// clock timer on every dispatch. Fixtures built on `FrozenClock` reject
/// any scheduled timer by contract, so they disable the deadline
/// explicitly; deadline enforcement itself is covered by driven-clock
/// tests (`internal_total_timeout_reduces_retained_text_before_report_fast_path`
/// and the transport's own `with_timeout` tests).
fn fixture_sink_config() -> crate::transports::http::sink::TransportSinkConfig {
    crate::transports::http::sink::TransportSinkConfig {
        client: aiperf_core::transport_http_wire::config::ClientConfig {
            total_timeout_ns: None,
            ..aiperf_core::transport_http_wire::config::ClientConfig::default()
        },
        ..crate::transports::http::TransportSinkConfig::default()
    }
}

fn collect_sink(base: &str) -> TransportSink {
    let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    TransportSink::new_multi_configured(
        clock.clone(),
        clock.now_ns(),
        std::slice::from_ref(&base.to_string()),
        "m",
        fixture_sink_config(),
    )
    .unwrap()
}

async fn spec_decode_chat_handler() -> impl IntoResponse {
    let body = concat!(
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2},\"metrics\":{\"speculative_decoding\":{\"mean_acceptance_length\":3.25,\"draft_acceptance_rate\":0.5625,\"acceptance_histogram\":[1,1,2,3,1],\"num_accepted_draft_tokens\":18,\"num_draft_tokens\":32,\"num_spec_steps\":8,\"num_spec_tokens\":4,\"per_step_accepted\":[2,3,1,4,2,0,3,3],\"per_step_drafted\":[4,4,4,4,4,4,4,4]}}}\n\n",
        "data: [DONE]\n\n",
    );
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

async fn spawn_spec_decode_chat_mock() -> String {
    let app = Router::new().route("/v1/chat/completions", post(spec_decode_chat_handler));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{address}")
}

/// A chat sink over the capture mock with the streaming binding at key 0.
fn chat_sink_and_reference(base: &str) -> (TransportSink, PreparedEndpointReference) {
    chat_sink_and_reference_with_clock(
        base,
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
    )
}

fn chat_sink_and_reference_with_clock(
    base: &str,
    clock: Rc<dyn Clock>,
) -> (TransportSink, PreparedEndpointReference) {
    let endpoint_id = EndpointId::new("chat").expect("chat endpoint id");
    let mut endpoints = PreparedEndpointTable::new();
    let key = endpoints
        .push(prepared_streaming("chat"))
        .expect("chat endpoint is prepared");
    (
        TransportSink::new_multi_configured(
            clock.clone(),
            clock.now_ns(),
            std::slice::from_ref(&base.to_string()),
            "m",
            fixture_sink_config(),
        )
        .expect("chat sink")
        .with_prepared_endpoints(Rc::new(endpoints)),
        PreparedEndpointReference { key, endpoint_id },
    )
}

fn chat_capture_turn(
    endpoint: PreparedEndpointReference,
    session: &str,
    is_final_turn: bool,
    response_capture: ResponseCapture,
) -> PreparedTurn {
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: session.to_string(),
        responses_continuation_keys: None,
        request: Request {
            uuid: uuid::Uuid::new_v4(),
            input_length: 3,
            max_output_tokens: 8,
            prompt_text: Some("hi".to_string()),
            body: None,
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: Some(session.to_string()),
            is_final_turn,
            response_capture,
            cancel_after_ns: None,
            url_index: None,
            image_count: None,
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        },
        model: "m".to_string(),
        endpoint: PreparedEndpointBinding::Prepared(endpoint),
        endpoint_aware: true,
        allows_response_chaining: true,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
    }
}

/// The sink reads `Request.response_capture`: under `Auto` the capture
/// predicate is exactly `!is_final_turn &&
/// endpoint.captures_assistant_turn()`, so a non-final chat turn retains
/// the reconstructed assistant message and a final turn does not (the field
/// reaches the HTTP sink through `Request`).
///
/// Observability limit, recorded honestly: with `Auto` the only variant, a
/// sink that never read the field would behave identically today, so this
/// test cannot detect such a bypass on its own. The per-hop flow
/// assertions in `request-execution` (`from_turn_carries_response_capture`,
/// `the_response_capture_crosses_the_projection`) pin the producer and
/// projection; this test pins the consumer's read path end to end; a
/// second variant would make a bypass behaviorally detectable.
#[tokio::test]
async fn chat_auto_capture_follows_the_final_turn_predicate() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let base = spawn_spec_decode_chat_mock().await;
            let (sink, endpoint) = chat_sink_and_reference(&base);
            let observer = SilentObserver;
            let on_first_token = |_| {};

            let captured_turn = chat_capture_turn(
                endpoint.clone(),
                "conversation-a",
                false,
                ResponseCapture::Auto,
            );
            let mut report = test_report(captured_turn.request.uuid);
            let captured = sink
                .dispatch_collect_streaming(
                    captured_turn,
                    &observer,
                    &on_first_token,
                    None,
                    &mut report,
                )
                .await
                .expect("non-final chat dispatch");
            emit_test_report(&observer, &mut report).await;
            assert_eq!(captured.outcome.terminal, ReplayTerminalStatus::Completed);
            assert!(
                captured.outcome.model_response.assistant_message.is_some(),
                "Auto captures the assistant turn on a non-final chat turn"
            );

            let final_request =
                chat_capture_turn(endpoint, "conversation-a", true, ResponseCapture::Auto);
            let mut report = test_report(final_request.request.uuid);
            let final_turn = sink
                .dispatch_collect_streaming(
                    final_request,
                    &observer,
                    &on_first_token,
                    None,
                    &mut report,
                )
                .await
                .expect("final chat dispatch");
            emit_test_report(&observer, &mut report).await;
            assert_eq!(final_turn.outcome.terminal, ReplayTerminalStatus::Completed);
            assert!(
                final_turn
                    .outcome
                    .model_response
                    .assistant_message
                    .is_none(),
                "Auto skips the assistant-turn reconstruction on the final turn"
            );
        })
        .await;
}

async fn spawn_header_capture_chat_mock()
-> (String, tokio::sync::mpsc::UnboundedReceiver<HeaderMap>) {
    let (headers_tx, headers_rx) = tokio::sync::mpsc::unbounded_channel();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |headers: HeaderMap| {
            let headers_tx = headers_tx.clone();
            async move {
                let _ = headers_tx.send(headers);
                spec_decode_chat_handler().await
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}"), headers_rx)
}

/// The exact ORCA header value the load-report mock reports.
const LOAD_HEADER_VALUE: &str = "TEXT cpu_utilization=0.25, named_metrics.kv_cache=0.5";

async fn load_report_chat_handler() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (
                header::HeaderName::from_static(ORCA_LOAD_HEADER),
                LOAD_HEADER_VALUE,
            ),
        ],
        spec_decode_chat_handler().await.into_response(),
    )
}

/// Records every server-reported load observation for one dispatch.
#[derive(Default)]
struct LoadReportObserver {
    reports: RefCell<Vec<(uuid::Uuid, String)>>,
}

impl RequestObserver for LoadReportObserver {
    fn on_arrival(&self, _: uuid::Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: uuid::Uuid, _: i64, _: usize) {}
    fn on_token(&self, _: uuid::Uuid, _: i64) {}
    fn on_usage(&self, _: uuid::Uuid, _: ObservedUsage) {}
    fn on_load_report(&self, uuid: uuid::Uuid, report: &ObservedLoadReport) {
        self.reports.borrow_mut().push((uuid, report.raw.clone()));
    }
    fn on_terminal(&self, _: uuid::Uuid, _: ReplayTerminalStatus) {}
}

#[tokio::test]
async fn orca_load_header_reaches_the_observer_once_per_request() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let app = Router::new().route("/v1/chat/completions", post(load_report_chat_handler));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let base = format!("http://{address}");

            let sink = collect_sink(&base);
            let endpoint = prepared_streaming("chat");
            let observer = LoadReportObserver::default();
            let uuid = uuid::Uuid::new_v4();
            let mut request = collect_request(None, None);
            request.uuid = uuid;
            let on_first_token = |_: i64| {};

            let dispatch = sink
                .collect_test_report(
                    request,
                    endpoint.clone(),
                    "m",
                    EndpointDispatchHooks::new(
                        &observer,
                        &on_first_token,
                        None,
                        TurnDataPolicy::ordinary(),
                    ),
                )
                .await
                .unwrap();

            assert_eq!(dispatch.outcome.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(
                observer.reports.into_inner(),
                vec![(uuid, LOAD_HEADER_VALUE.to_string())]
            );
        })
        .await;
}

#[tokio::test]
async fn spec_decode_attribution_guards_and_trtllm_terminal_choice() {
    use aiperf_core::model::exchange::transport::body_views::BodyChunks;
    use aiperf_core::model::exchange::transport::body_views::PinnedBody;
    use aiperf_core::model::exchange::transport::body_views::WireBody;
    struct Chunks(Vec<Bytes>);
    impl BodyChunks for Chunks {
        fn chunk_count(&self) -> usize {
            self.0.len()
        }
        fn chunk(&self, index: usize) -> &[u8] {
            &self.0[index]
        }
    }
    let trt = serde_json::json!({"acceptance_rate":0.5,"total_accepted_draft_tokens":30,"total_draft_tokens":60,"num_spec_steps":20,"acceptance_histogram":[8,0,6,6],"num_spec_tokens":3});
    for (n, payloads, expected) in [
        (serde_json::json!(1), 1, true),
        (serde_json::json!(2), 1, false),
        (serde_json::json!(2.0), 1, true),
        (serde_json::json!(true), 1, true),
        (serde_json::json!(1), 2, false),
    ] {
        let sink = collect_sink("http://127.0.0.1:1");
        let endpoint = prepared_streaming("chat");
        let adapter = WorkerPreparedEndpointAdapter(endpoint.clone());
        let binding =
            MetadataHttpEndpointBinding::from_prepared(endpoint.as_ref(), &sink.base_urls, "m");
        let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
        let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
        let uuid = uuid::Uuid::new_v4();
        observer.register_metadata(
            uuid,
            aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
                phase: Phase::Profiling,
                ..Default::default()
            },
        );
        observer.on_arrival(uuid, 0, 2, 2);
        let stats_frame = serde_json::json!({"id":"x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"think"},"speculative_decoding":trt}]});
        let mut responses = (0..payloads)
            .map(|index| {
                Response::Sse(SseMessage::parse(
                    &format!("data: {stats_frame}"),
                    index + 1,
                ))
            })
            .collect::<Vec<_>>();
        responses.push(Response::Sse(SseMessage::parse("data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":50}}",5)));
        let record = RequestRecord {
            status: Some(200),
            end_ns: Some(10),
            responses,
            ..RequestRecord::started(0)
        };
        let bytes = Bytes::from(serde_json::to_vec(&serde_json::json!({"n":n})).unwrap());
        let body = WireBody::Views(
            PinnedBody::new(std::sync::Arc::new(Chunks(vec![
                bytes.slice(..3),
                bytes.slice(3..),
            ])))
            .unwrap(),
        );
        let mut assembler = None;
        let mut report = test_report(uuid);
        let reduced = sink
            .reduce_test_report(
                RecordReduction {
                    projected_json: None,
                    uuid,
                    input_length: 2,
                    sent_body: CanonicalSentBody::Wire(&body),
                    image_count_known: true,
                    endpoint: &adapter,
                    binding: &binding,
                    observer: &observer,
                    first_token_released: &Cell::new(false),
                    on_first_token: &|_| {},
                    data_policy: TurnDataPolicy::ordinary(),
                    captures_turn: false,
                    asks_for_one_token: false,
                    chat_assembler: &mut assembler,
                    store_requested: false,
                    endpoint_metrics: ObservedEndpointMetrics::default(),
                    streamed: None,
                    request_url: "/fixture",
                    source: RecordSource::ClientPlane,
                },
                &record,
                &mut report,
            )
            .unwrap();
        assert_eq!(reduced.terminal, ReplayTerminalStatus::Completed);
        emit_test_report(&observer, &mut report).await;
        let record = observer.snapshot_record(uuid, 0).unwrap();
        assert_eq!(
            record.spec_decode_acceptance.is_some(),
            expected,
            "n={n} payloads={payloads}"
        );
        if let Some(acceptance) = record.spec_decode_acceptance {
            assert_eq!(acceptance.engine, "tensorrt_llm");
            assert_eq!(acceptance.completion_tokens, Some(50));
        }
    }
}

#[tokio::test]
async fn trailing_usage_spec_decode_metrics_reach_the_terminal_record() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let base = spawn_spec_decode_chat_mock().await;
            let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
            let sink = TransportSink::new_multi_configured(
                clock.clone(),
                clock.now_ns(),
                std::slice::from_ref(&base),
                "m",
                fixture_sink_config(),
            )
            .unwrap();
            let endpoint = prepared_streaming("chat");
            let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
            let uuid = uuid::Uuid::new_v4();
            let mut request = collect_request(None, None);
            request.uuid = uuid;
            observer.register_metadata(
                uuid,
                aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
                    phase: Phase::Profiling,
                    ..aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata::default(
                    )
                },
            );
            observer.on_arrival(uuid, 0, 2, 2);
            let on_first_token = |_: i64| {};

            let dispatch = sink
                .collect_test_report(
                    request,
                    endpoint.clone(),
                    "m",
                    EndpointDispatchHooks::new(
                        &observer,
                        &on_first_token,
                        None,
                        TurnDataPolicy::ordinary(),
                    ),
                )
                .await
                .unwrap();

            assert_eq!(dispatch.outcome.terminal, ReplayTerminalStatus::Completed);
            let record = observer.snapshot_record(uuid, 0).expect("terminal record");
            assert!(!record.errored);
            let acceptance = record
                .spec_decode_acceptance
                .expect("trailing usage metrics reach the observer record");
            assert_eq!(acceptance.num_spec_steps, 8);
            assert_eq!(acceptance.num_accepted_draft_tokens, 18);
            assert_eq!(acceptance.num_draft_tokens, 32);
            assert_eq!(acceptance.completion_tokens, Some(2));
        })
        .await;
}

/// SSE chunk sequence mirroring `aiperf-mock-server`'s `chat_stream` shape
/// for a non-continuous `stream_options.include_usage` request: content
/// chunks, then a trailing usage-only chunk, then `[DONE]`.
const TRAILING_USAGE_CHUNKS: [&[u8]; 4] = [
        b"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
        b"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        b"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\n",
        b"data: [DONE]\n\n",
    ];

/// The delay the handler holds between the last content chunk and the
/// trailing usage-only chunk, in virtual nanoseconds.
const TRAILING_USAGE_DELAY_NS: i64 = 200_000_000;
const TRAILING_DONE_DELAY_NS: i64 = 300_000_000;
const TRAILING_CLOSE_DELAY_NS: i64 = 400_000_000;
const TRAILING_TERMINAL_DELAY_NS: i64 =
    TRAILING_USAGE_DELAY_NS + TRAILING_DONE_DELAY_NS + TRAILING_CLOSE_DELAY_NS;

/// Serve one duplex-backed HTTP/1 connection streaming
/// [`TRAILING_USAGE_CHUNKS`], parking on the shared virtual clock before
/// the usage-only chunk.
///
/// Hand-rolled rather than served through `axum::serve`, whose
/// per-connection future must be `Send`: the handler holds `Rc<SimClock>`,
/// which is deliberately `!Send`. `tokio::io::duplex` is likewise the only
/// carrier that works under the virtual driver, which never parks the
/// runtime and so never ticks the OS IO reactor.
fn spawn_trailing_usage_delay_duplex_server(
    clock: Rc<aiperf_core::clock::SimClock>,
) -> tokio::io::DuplexStream {
    use std::convert::Infallible;

    use futures::stream::{self, StreamExt};
    use http_body_util::StreamBody;
    use hyper::body::Frame;
    use hyper::service::service_fn;
    use hyper_util::rt::TokioIo;

    let (client_io, server_io) = aiperf_core::transport_sdk::dial::DuplexDialer::pair();
    tokio::task::spawn_local(async move {
        let service = service_fn(move |_request| {
            let clock: Rc<dyn Clock> = clock.clone();
            async move {
                let body = stream::iter(0..=TRAILING_USAGE_CHUNKS.len()).then(move |index| {
                    let clock = clock.clone();
                    async move {
                        // Distinct events pin content latency, raw response
                        // metadata, and the transport terminal independently.
                        match index {
                            2 => clock.sleep(TRAILING_USAGE_DELAY_NS).await,
                            3 => clock.sleep(TRAILING_DONE_DELAY_NS).await,
                            4 => clock.sleep(TRAILING_CLOSE_DELAY_NS).await,
                            _ => {}
                        }
                        let bytes = TRAILING_USAGE_CHUNKS.get(index).copied().unwrap_or(b"");
                        Ok::<_, Infallible>(Frame::data(Bytes::from_static(bytes)))
                    }
                });
                hyper::Response::builder()
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(StreamBody::new(body))
            }
        });
        let _ = hyper::server::conn::http1::Builder::new()
            .serve_connection(TokioIo::new(server_io), service)
            .await;
    });
    client_io
}

/// Hands every acquisition a fresh duplex-backed connection to the
/// trailing-usage server. A duplex pair has no pool identity to return to,
/// so the lease is one-shot.
struct DuplexConnectionManager {
    clock: Rc<aiperf_core::clock::SimClock>,
}

#[async_trait::async_trait(?Send)]
impl aiperf_core::transport_http_wire::client::pool::ConnectionManager for DuplexConnectionManager {
    async fn acquire(
        &self,
        _url: &url::Url,
        _cfg: &aiperf_core::transport_http_wire::config::ClientConfig,
        _clock: Rc<dyn Clock>,
        _reuse: aiperf_core::model::exchange::measure::ConnectionReuseStrategy,
        _correlation_id: Option<&str>,
        _trace: &mut aiperf_core::model::exchange::measure::TraceData,
    ) -> Result<
        aiperf_core::transport_http_wire::client::pool::ConnectionLease,
        aiperf_core::model::exchange::measure::ErrorDetails,
    > {
        let client_io = spawn_trailing_usage_delay_duplex_server(self.clock.clone());
        let sender = aiperf_core::transport_http_wire::client::connection::handshake_over_stream(
            hyper_util::rt::TokioIo::new(client_io),
            false,
        )
        .await?;
        Ok(aiperf_core::transport_http_wire::client::pool::ConnectionLease::one_shot(sender))
    }

    fn release_session(&self, _correlation_id: &str) {}
}

#[test]
fn dataset_tool_delta_record_golden() {
    for response_capture in [
        ResponseCapture::Auto,
        ResponseCapture::chat_message(
            std::num::NonZeroU32::new(1_000_000).unwrap(),
            std::num::NonZeroU32::new(4096).unwrap(),
            None,
        ),
    ] {
        let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
        drive_sim_body(sim_clock.clone(), async {
            let clock: Rc<dyn Clock> = sim_clock.clone();
            let sink = TransportSink::new_multi_configured_with_connections(
                clock.clone(),
                0,
                &["http://duplex.invalid".to_string()],
                "m",
                crate::transports::http::sink::TransportSinkConfig::default(),
                Rc::new(GoldenChatConnectionManager {
                    clock: sim_clock,
                    frames: None,
                    acquisitions: None,
                    transport_error: None,
                    plain_json_body: None,
                }),
            )
            .unwrap();
            let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
            let mut request = collect_request(None, None);
            request.uuid = uuid::Uuid::from_u128(1876);
            request.response_capture = response_capture;
            let uuid = request.uuid;
            observer.register_metadata(
                uuid,
                aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
                    phase: Phase::Profiling,
                    ..Default::default()
                },
            );
            observer.on_arrival(uuid, 0, 2, 2);
            let mut dispatch = sink
                .collect_test_report(
                    request,
                    prepared_streaming("chat"),
                    "m",
                    EndpointDispatchHooks::new(
                        &observer,
                        &|_| {},
                        None,
                        TurnDataPolicy::ordinary(),
                    ),
                )
                .await
                .unwrap();
            assert_eq!(dispatch.outcome.terminal, ReplayTerminalStatus::Completed);
            observer.record_response(
                uuid,
                aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata {
                    start_ns: Some(dispatch.outcome.start_ns),
                    end_ns: Some(dispatch.outcome.end_ns),
                    last_content_ns: dispatch.outcome.last_content_ns,
                    prompt_tokens: dispatch.outcome.prompt_tokens,
                    completion_tokens: dispatch.outcome.completion_tokens,
                    http: dispatch.outcome.http,
                    trace_data: dispatch.native_response.trace_data.take(),
                    cancellation_ns: None,
                },
            );
            let metric_record = observer.snapshot_record(uuid, 0).unwrap();
            let raw: Vec<_> = dispatch
                .record()
                .responses
                .iter()
                .map(|response| match response {
                    Response::Sse(message) => {
                        serde_json::json!({"perf_ns":message.perf_ns,"data":message.data()})
                    }
                    _ => panic!("fixture is SSE"),
                })
                .collect();
            let actual = serde_json::to_string_pretty(&serde_json::json!({
                "response_text": dispatch.outcome.response_text,
                "content": dispatch.outcome.model_response.content,
                "reasoning": dispatch.outcome.model_response.reasoning,
                "metric_record": metric_record,
                "raw_record": {"start_ns":dispatch.record().start_ns,"end_ns":dispatch.record().end_ns,
                    "status":dispatch.record().status,"responses":raw},
            }))
            .unwrap()
                + "\n";
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/transports/fixtures/chat_tool_delta_dataset_golden.json");
            if std::env::var_os("AIPERF_CAPTURE_S3B_GOLDEN").is_some() {
                std::fs::write(&path, &actual).unwrap();
                println!("S3B_GOLDEN_CAPTURE {}\n{actual}", path.display());
            } else {
                assert_eq!(actual, std::fs::read_to_string(path).unwrap());
            }
        });
    }
}

fn capture_frames(tokens: usize, continuous_usage: bool, model: &str) -> Vec<Value> {
    let frame = |delta: Value, finish: Value| serde_json::json!({"id":model,"model":model,"created":123,"system_fingerprint":"fp","object":"chat.completion.chunk","choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
    let mut frames = vec![frame(serde_json::json!({"role":"assistant"}), Value::Null)];
    for _ in 0..tokens {
        let mut value = frame(serde_json::json!({"content":"x"}), Value::Null);
        if continuous_usage {
            value["usage"] = serde_json::json!({"prompt_tokens":2,"completion_tokens":tokens});
        }
        frames.push(value);
    }
    frames.push(frame(serde_json::json!({}), serde_json::json!("stop")));
    frames.push(serde_json::json!({"model":model,"object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":tokens}}));
    frames
}

fn capture_fixture(
    frames: Vec<Value>,
    request: Request,
    endpoint_id: &str,
    config: aiperf_core::endpoints::RawEndpointConfig,
) -> (Result<TestCollectedReport>, usize) {
    CHAT_CAPTURE_PEAK_CAPACITY.with(|peak| peak.set(0));
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let acquisitions = Rc::new(Cell::new(0));
    let output = drive_sim_body(clock.clone(), async {
        let sink = TransportSink::new_multi_configured_with_connections(
            clock.clone(),
            0,
            &["http://duplex.invalid".to_owned()],
            "m",
            Default::default(),
            Rc::new(GoldenChatConnectionManager {
                clock,
                frames: Some(frames),
                acquisitions: Some(acquisitions.clone()),
                transport_error: None,
                plain_json_body: None,
            }),
        )
        .unwrap();
        let endpoint: Arc<dyn PreparedEndpoint> =
            aiperf_core::endpoints::EndpointRegistry::builtin()
                .unwrap()
                .prepare(&EndpointId::new(endpoint_id).unwrap(), config)
                .unwrap()
                .into();
        sink.collect_test_report(
            request,
            endpoint.clone(),
            "m",
            EndpointDispatchHooks::new(&SilentObserver, &|_| {}, None, TurnDataPolicy::ordinary()),
        )
        .await
    });
    (output, acquisitions.get())
}

fn capture_request(max_tokens: usize, raw: u32, retained: u32) -> Request {
    let mut request = collect_request(None, None);
    request.max_output_tokens = max_tokens;
    request.response_capture = ResponseCapture::ChatMessage {
        max_response_bytes: std::num::NonZeroU32::new(raw).unwrap(),
        max_retained_bytes: std::num::NonZeroU32::new(retained).unwrap(),
        max_tool_calls: None,
    };
    request
}

#[test]
fn chat_capture_preserves_dataset_decode_counts_with_explicit_envelopes() {
    use crate::transports::endpoint_binding::test_hooks::SSE_VALUE_DECODES;
    let frames = capture_frames(150, false, "org/m");
    let mut counts = Vec::new();
    let mut results = Vec::new();
    for capture in [
        ResponseCapture::Auto,
        ResponseCapture::chat_message(
            std::num::NonZeroU32::new(1_000_000).unwrap(),
            std::num::NonZeroU32::new(4096).unwrap(),
            None,
        ),
    ] {
        CHAT_TYPED_DECODES.with(|counter| counter.borrow_mut().clear());
        SSE_VALUE_DECODES.with(|counter| counter.borrow_mut().clear());
        let mut request = collect_request(None, None);
        request.max_output_tokens = 150;
        request.response_capture = capture;
        let result = capture_fixture(
            frames.clone(),
            request,
            "chat",
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                ..Default::default()
            },
        )
        .0
        .unwrap();
        counts.push((
            CHAT_TYPED_DECODES.with(|counter| counter.borrow().clone()),
            SSE_VALUE_DECODES.with(|counter| counter.borrow().clone()),
        ));
        results.push(result);
    }
    assert_eq!(counts[0], counts[1]);
    assert_eq!(counts[0].0.len(), 153);
    assert_eq!(counts[0].1, vec![1_000_000, 2_000_000, 153_000_000]);
    assert_eq!(
        results[0].outcome.response_text,
        results[1].outcome.response_text
    );
    assert_eq!(
        results[0].outcome.model_response,
        results[1].outcome.model_response
    );
    assert_eq!(results[0].record().responses, results[1].record().responses);
    assert_eq!(
        results[1].outcome.chat_capture.as_ref().unwrap().failure,
        None
    );
    let mut request = collect_request(None, None);
    request.max_output_tokens = 4096;
    request.response_capture = ResponseCapture::chat_message(
        std::num::NonZeroU32::new(8_000_000).unwrap(),
        std::num::NonZeroU32::new(4096).unwrap(),
        None,
    );
    let result = capture_fixture(
        capture_frames(4096, true, &"m".repeat(256)),
        request,
        "chat",
        aiperf_core::endpoints::RawEndpointConfig {
            streaming: true,
            ..Default::default()
        },
    )
    .0
    .unwrap();
    assert_eq!(result.outcome.chat_capture.as_ref().unwrap().failure, None);
    assert!(result.record().error.is_none());
}

/// `capture_request` selects explicit `ChatMessage` retention, not `Auto`, so
/// canonical capture remains enabled on this final turn while usage switches
/// the generic metadata path. Both reductions must retain the text exactly once.
#[test]
fn chat_capture_objectless_delta_text_is_usage_independent() {
    for object in [None, Some(Value::Null)] {
        for with_usage in [false, true] {
            let mut content = serde_json::json!({
                "id": "golden",
                "choices": [{"index": 0, "delta": {"content": "hello"}}],
            });
            if let Some(object) = &object {
                content["object"] = object.clone();
            }
            if with_usage {
                content["usage"] = serde_json::json!({"prompt_tokens": 2, "completion_tokens": 1});
            }
            let dispatch = capture_fixture(
                vec![
                    content,
                    serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
                capture_request(1, 65536, 65536),
                "chat",
                aiperf_core::endpoints::RawEndpointConfig {
                    streaming: true,
                    use_server_token_count: with_usage,
                    per_chunk_usage: with_usage,
                    ..Default::default()
                },
            )
            .0
            .unwrap();

            assert_eq!(dispatch.outcome.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(
                dispatch.outcome.response_text, "hello",
                "object: {object:?}, usage: {with_usage}"
            );
            let capture = dispatch
                .outcome
                .chat_capture
                .as_ref()
                .expect("explicit ChatMessage capture retains the assistant response");
            assert_eq!(
                capture.failure, None,
                "object: {object:?}, usage: {with_usage}"
            );
            assert_eq!(
                capture
                    .message
                    .as_ref()
                    .and_then(|message| message.content.as_deref()),
                Some("hello"),
                "object: {object:?}, usage: {with_usage}"
            );
        }
    }
}

#[test]
fn capture_filter_accepts_keepalive_comments_and_rejects_other_fields() {
    let mut projection = None;
    let mut filter = ChatCaptureSseFilter {
        production: None,
        projection: &mut projection,
        json_perf_ns: None,
        malformed_json: false,
        raw_limit: None,
        raw_omitted: false,
        streaming: true,
        allows_event_fields: false,
        allows_missing_content_type: false,
        first_token: |_, _: &SseMessage| false,
        has_first_token: false,
        max_bytes: 1 << 20,
        bytes: 0,
        record_capacity_bytes: 0,
        overflow: None,
    };
    let comment = SseMessage::parse(": OPENROUTER PROCESSING", 1);
    assert!(filter.start_send(1, &comment).is_ok());
    assert!(filter.overflow.is_none());
    for rejected in ["id: 7", "retry: 5", "event: ping", "custom: x"] {
        let message = SseMessage::parse(rejected, 2);
        let error = filter.start_send(2, &message).unwrap_err();
        let kind = rejected.split(':').next().unwrap();
        let kind = if kind == "custom" { "unknown" } else { kind };
        assert!(error.message.contains(&format!("`{kind}`")), "{rejected}");
        assert!(!error.message.contains("custom"), "{rejected}");
    }
}

#[test]
fn capture_filter_provider_dialect_admits_comments_with_event_fields() {
    let mut projection = None;
    let mut filter = ChatCaptureSseFilter {
        production: None,
        projection: &mut projection,
        json_perf_ns: None,
        malformed_json: false,
        raw_limit: None,
        raw_omitted: false,
        streaming: true,
        allows_event_fields: true,
        allows_missing_content_type: false,
        first_token: |_, _: &SseMessage| false,
        has_first_token: false,
        max_bytes: 1 << 20,
        bytes: 0,
        record_capacity_bytes: 0,
        overflow: None,
    };
    for admitted in [
        ": keepalive",
        "event: content_block_delta\ndata: {}",
        "event: ping\n: keepalive",
    ] {
        let message = SseMessage::parse(admitted, 1);
        assert!(filter.start_send(1, &message).is_ok(), "{admitted}");
    }
    for rejected in ["id: 7", "retry: 5", "event: ping\nid: 7"] {
        let message = SseMessage::parse(rejected, 2);
        assert!(filter.start_send(2, &message).is_err(), "{rejected}");
    }
}

#[test]
fn chat_capture_char_fragments_beyond_token_frame_ratio_remain_valid() {
    let config = aiperf_core::endpoints::RawEndpointConfig {
        streaming: true,
        ..Default::default()
    };
    let mut frames = capture_frames(1024, false, "m");
    for frame in &mut frames[1..1025] {
        frame["choices"][0]["delta"]["content"] = serde_json::json!("é");
    }
    let result = capture_fixture(frames, capture_request(1, 1_000_000, 8192), "chat", config)
        .0
        .unwrap();
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert!(result.record().error.is_none());
    let capture = result.outcome.chat_capture.as_ref().unwrap();
    assert_eq!(capture.failure, None);
    assert_eq!(capture.history_content_bytes, 2048);
    assert_eq!(
        capture.message.as_ref().unwrap().content.as_deref(),
        Some("é".repeat(1024).as_str())
    );
    // Raw evidence includes the sentinel; typed assembly excludes it.
    assert_eq!(result.record().responses.len(), 1028);
    assert!(
        matches!(result.record().responses.last(), Some(Response::Sse(message)) if message.is_done())
    );
}

#[test]
fn chat_capture_dense_tool_calls_above_32_preserve_ids_and_explicit_caps() {
    let calls: Vec<_> = (0..64)
        .rev()
        .map(|index| {
            serde_json::json!({
                "index":index,"id":format!("call-{index}"),"type":"function",
                "function":{"name":"f","arguments":"{}"}
            })
        })
        .collect();
    let frames = vec![
        serde_json::json!({"object":"chat.completion.chunk","choices":[{
            "index":0,"delta":{"tool_calls":calls},"finish_reason":"tool_calls"
        }]}),
    ];
    let config = aiperf_core::endpoints::RawEndpointConfig {
        streaming: true,
        ..Default::default()
    };
    let result = capture_fixture(
        frames.clone(),
        capture_request(1, 65536, 65536),
        "chat",
        config.clone(),
    )
    .0
    .unwrap();
    let capture = result.outcome.chat_capture.unwrap();
    assert_eq!(capture.failure, None);
    let message = capture.message.unwrap();
    assert_eq!(message.tool_calls.len(), 64);
    for (index, call) in message.tool_calls.iter().enumerate() {
        assert_eq!(call.id.as_str(), format!("call-{index}"));
        assert_eq!(call.function.arguments, "{}");
    }
    let mut request = capture_request(1, 65536, 65536);
    request.response_capture = ResponseCapture::chat_message(
        std::num::NonZeroU32::new(65536).unwrap(),
        std::num::NonZeroU32::new(65536).unwrap(),
        std::num::NonZeroU32::new(32),
    );
    // Index bounds stay explicit; never an implicit native SWE count ceiling.
    let result = capture_fixture(frames, request, "chat", config).0.unwrap();
    assert_eq!(
        result.outcome.chat_capture.unwrap().failure,
        Some(DispatchFailure::TooManyToolCalls)
    );
}

#[test]
fn chat_capture_zero_content_records_charge_real_vector_capacity() {
    let empty = serde_json::json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":null}]});
    let frames = vec![empty; 1024];
    let budget = 8192;
    let result = capture_fixture(
        frames,
        capture_request(1, budget, budget),
        "chat",
        aiperf_core::endpoints::RawEndpointConfig {
            streaming: true,
            ..Default::default()
        },
    )
    .0
    .unwrap();
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert!(result.record().error.is_some());
    assert_eq!(
        result.outcome.chat_capture.as_ref().unwrap().failure,
        Some(DispatchFailure::CaptureOverflow {
            kind: CaptureOverflowKind::ResponseBytes
        })
    );
    let vector_bytes = result.record().responses.capacity() * std::mem::size_of::<Response>();
    let field_bytes: usize = result
        .record()
        .responses
        .iter()
        .map(|response| match response {
            Response::Sse(message) => message
                .packets
                .iter()
                .map(|field| field.value.as_ref().map_or(0, String::capacity))
                .sum::<usize>(),
            _ => 0,
        })
        .sum();
    assert!(vector_bytes > 0);
    assert!(vector_bytes + field_bytes <= budget as usize);
    assert!(result.record().responses.len() < 1024);
}

/// A 2xx exchange that never produces a content-bearing frame
/// carries the oracle's record-level `InvalidInferenceResultError`
/// classification instead of leaving the record to the generic
/// native-transport fallback. The typed chat capture keeps its own
/// no-failure disposition: the classification is record-level detail, not
/// a transport or capture failure.
#[test]
fn contentless_2xx_chat_record_carries_invalid_inference_result_detail() {
    let config = aiperf_core::endpoints::RawEndpointConfig {
        streaming: true,
        ..Default::default()
    };
    let result = capture_fixture(
        capture_frames(0, true, "m"),
        capture_request(1, 4096, 4096),
        "chat",
        config,
    )
    .0
    .unwrap();
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(
        result.outcome.completion_error,
        aiperf_core::model::exchange::measure::observe::CompletionError::Present
    );
    let error = result.record().error.as_ref().expect("classified error");
    // Content failure, not Decode: GenAI semconv retains `_OTHER`.
    assert_eq!(error.kind, ErrorKind::InvalidInferenceResult);
    assert_eq!(error.code, None);
    assert_eq!(error.report_type(), "InvalidInferenceResultError");
    assert!(
        error.message.contains("No parsed content responses"),
        "{error:?}"
    );
    assert_eq!(result.outcome.chat_capture.unwrap().failure, None);
}

/// The same contentless 2xx is a completed answer to a one-token priming
/// request (oracle `ParsedResponseRecord.asked_for_one_token`): a reasoning
/// parser may hold its one token back, so it is neither an invalid inference
/// result nor a completion error that would abort an agentic warmup.
#[test]
fn contentless_2xx_reply_to_one_token_request_completes_without_error() {
    let config = aiperf_core::endpoints::RawEndpointConfig {
        streaming: true,
        ..Default::default()
    };
    let mut request = capture_request(1, 4096, 4096);
    request.asks_for_one_token = true;
    let result = capture_fixture(capture_frames(0, true, "m"), request, "chat", config)
        .0
        .unwrap();
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert_eq!(
        result.outcome.completion_error,
        aiperf_core::model::exchange::measure::observe::CompletionError::Absent
    );
    assert!(
        result.record().error.is_none(),
        "{:?}",
        result.record().error
    );
}

/// Dispatch one non-streaming rankings request whose server returns `body`
/// verbatim, and return the collected record.
async fn dispatch_rankings_record(
    endpoint_id: &str,
    path: &str,
    body: &'static str,
) -> TestCollectedReport {
    let app = Router::new().route(
        path,
        post(move || async move {
            axum::http::Response::builder()
                .header("content-type", "application/json")
                .body(axum::body::Body::from(body))
                .unwrap()
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let sink = collect_sink(&base);
    let endpoint: Arc<dyn PreparedEndpoint> = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new(endpoint_id).unwrap(),
            aiperf_core::endpoints::RawEndpointConfig::default(),
        )
        .unwrap()
        .into();
    let mut request = collect_request(None, None);
    request.streaming = false;
    // The read-idle dispatch future exceeds the debug test thread's stack.
    let collected = Box::pin(sink.collect_test_report(
        request,
        endpoint.clone(),
        "m",
        EndpointDispatchHooks::new(&SilentObserver, &|_| {}, None, TurnDataPolicy::ordinary()),
    ))
    .await
    .unwrap();
    server.abort();
    let _ = server.await;
    collected
}

/// A Cohere `results` array that mixes a well-formed entry with a malformed
/// one is a per-request failure on the oracle: `extract_rankings`
/// (`cohere_rankings.py:25-29` at the pin) builds the
/// whole list with `r.get(...)` in one comprehension, so ANY non-dict entry
/// raises `AttributeError`, `parse_request_record` catches it and records an
/// error, and no ranking content survives. Native must too: dropping the malformed
/// entry, keeping the valid one, and recording SUCCESS would overstate the
/// server's success rate.
#[tokio::test]
async fn mixed_malformed_cohere_rankings_2xx_is_an_error_record() {
    for body in [
        // Valid-led: the malformed entry follows a well-formed one.
        r#"{"results":[{"index":0,"relevance_score":0.9},"a"]}"#,
        // Scalar-led: the golden's `parse_results_non_dict_entry` shape.
        r#"{"results":["bogus",{"index":0,"relevance_score":0.9}]}"#,
    ] {
        tokio::task::LocalSet::new()
            .run_until(async {
                let collected =
                    dispatch_rankings_record("cohere_rankings", "/v2/rerank", body).await;
                assert_eq!(
                    collected.outcome.terminal,
                    ReplayTerminalStatus::Failed,
                    "{body}: a mixed malformed results list is a failed operation"
                );
                assert_eq!(
                    collected.outcome.completion_error,
                    aiperf_core::model::exchange::measure::observe::CompletionError::Present,
                    "{body}: the oracle records an error for this request"
                );
                let error = collected
                    .record()
                    .error
                    .as_ref()
                    .unwrap_or_else(|| panic!("{body}: classified error"));
                assert_eq!(error.kind, ErrorKind::InvalidInferenceResult, "{body}");
                assert_eq!(error.report_type(), "InvalidInferenceResultError", "{body}");
            })
            .await;
    }
}

/// The control for the test above, and the premise check for the sibling
/// dialects: NIM (`json_obj.get("rankings", [])`) and HF TEI
/// (`json_obj if isinstance(json_obj, list) else json_obj.get("results", [])`)
/// return the collection verbatim at the pin, so a mixed array is NOT an error
/// there — both engines keep the valid entry and the malformed one and record
/// SUCCESS. Only Cohere normalizes entries and therefore only Cohere raises.
#[tokio::test]
async fn mixed_malformed_nim_and_hf_tei_rankings_2xx_stay_valid() {
    for (endpoint_id, path, body) in [
        (
            "nim_rankings",
            "/v1/ranking",
            r#"{"rankings":[{"index":0,"logit":0.9},"a"]}"#,
        ),
        (
            "hf_tei_rankings",
            "/rerank",
            r#"{"results":[{"index":0,"score":0.9},"a"]}"#,
        ),
    ] {
        tokio::task::LocalSet::new()
            .run_until(async {
                let collected = dispatch_rankings_record(endpoint_id, path, body).await;
                assert_eq!(
                    collected.outcome.terminal,
                    ReplayTerminalStatus::Completed,
                    "{endpoint_id}: the oracle passes the mixed array through verbatim"
                );
                assert!(
                    collected.record().error.is_none(),
                    "{endpoint_id}: {:?}",
                    collected.record().error
                );
            })
            .await;
    }
}

/// The residual non-list shape: `results` is an object, so the oracle iterates
/// its string keys and raises `AttributeError`, while the native parser treats
/// a non-array `results` as absent and returns no content. The parse-level
/// shapes still differ (documented in the Cohere disposition), but the record
/// outcome must not: a 2xx with no ranking content is an error on both sides.
#[tokio::test]
async fn non_list_cohere_rankings_results_2xx_is_an_error_record() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let collected =
                dispatch_rankings_record("cohere_rankings", "/v2/rerank", r#"{"results":{"a":1}}"#)
                    .await;
            assert_eq!(
                collected.outcome.terminal,
                ReplayTerminalStatus::Failed,
                "a non-list results shape carries no ranking content"
            );
            assert_eq!(
                collected.outcome.completion_error,
                aiperf_core::model::exchange::measure::observe::CompletionError::Present,
                "the oracle records an error for this request"
            );
            let error = collected.record().error.as_ref().expect("classified error");
            assert_eq!(error.kind, ErrorKind::InvalidInferenceResult);
            assert_eq!(error.report_type(), "InvalidInferenceResultError");
        })
        .await;
}

/// A contentless 2xx rankings or image-retrieval exchange is a per-request
/// failure on the oracle. `BaseRankingsEndpoint.parse_response` returns `None`
/// for an empty collection
/// (`src/aiperf/endpoints/base_rankings_endpoint.py:111-120` at the pin) and
/// `NIMImageRetrievalEndpoint.parse_response` returns `None` for a missing or
/// empty `data` array (`src/aiperf/endpoints/nim_image_retrieval.py:83-86` at
/// the pin); the parsed record then has no `content_responses`, and the
/// endpoint-agnostic `ParsedResponseRecord.create_error_from_invalid`
/// (`src/aiperf/common/models/record_models.py:1871-1891` at a4627193) raises
/// `InvalidInferenceResultError("Invalid inference result")` with the
/// "No parsed content responses" note. Native must carry the same
/// record-level classification rather than recording a successful request with
/// no content, which would overstate the server's success rate.
#[tokio::test]
async fn contentless_rankings_2xx_record_carries_invalid_inference_result_detail() {
    for (endpoint_id, path, body) in [
        ("cohere_rankings", "/v2/rerank", r#"{"results":[]}"#),
        ("hf_tei_rankings", "/rerank", r#"{"results":[]}"#),
        ("nim_rankings", "/v1/ranking", r#"{"rankings":[]}"#),
        (
            "kserve_v2_rankings",
            "/v2/models/m/infer",
            r#"{"outputs":[{"name":"scores","data":[]}]}"#,
        ),
        ("image_retrieval", "/v1/infer", r#"{"data":[]}"#),
    ] {
        tokio::task::LocalSet::new()
            .run_until(async {
                let collected = dispatch_rankings_record(endpoint_id, path, body).await;
                assert_eq!(
                    collected.outcome.terminal,
                    ReplayTerminalStatus::Failed,
                    "{endpoint_id}: a contentless 2xx is a failed operation"
                );
                assert_eq!(
                    collected.outcome.completion_error,
                    aiperf_core::model::exchange::measure::observe::CompletionError::Present,
                    "{endpoint_id}: the oracle records an error for this request"
                );
                let error = collected
                    .record()
                    .error
                    .as_ref()
                    .unwrap_or_else(|| panic!("{endpoint_id}: classified error"));
                assert_eq!(
                    error.kind,
                    ErrorKind::InvalidInferenceResult,
                    "{endpoint_id}"
                );
                assert_eq!(
                    error.report_type(),
                    "InvalidInferenceResultError",
                    "{endpoint_id}"
                );
                assert!(
                    error.message.contains("No parsed content responses"),
                    "{endpoint_id}: {error:?}"
                );
            })
            .await;
    }
}

/// Malformed and contentless ranking bodies must be error records. Some
/// malformed shapes return `Ok(None)`, while Cohere non-object entries return
/// `InvalidResponse`; neither may produce a successful record. The exported
/// error *type* differs by design: the oracle exports `type = "AttributeError"`
/// (`error_models.py:95` at the pin,
/// `type=e.__class__.__name__`), while native attaches
/// `InvalidInferenceResultError`. Error *presence* is what parity requires here;
/// the type difference is a known divergence.
#[tokio::test]
async fn malformed_rankings_2xx_record_carries_invalid_inference_result_detail() {
    for (endpoint_id, path, body) in [
        // Non-dict entry: the oracle raises on `r.get`; native rejects it.
        ("cohere_rankings", "/v2/rerank", r#"{"results":["a"]}"#),
        // Non-list `results`: the oracle raises iterating string keys.
        ("cohere_rankings", "/v2/rerank", r#"{"results":{"a":1}}"#),
        // Truthy scalar body: the oracle raises on `.get`.
        ("hf_tei_rankings", "/rerank", "5"),
        ("nim_rankings", "/v1/ranking", "5"),
        // Missing `data` on the image-retrieval dialect.
        ("image_retrieval", "/v1/infer", r#"{"other":1}"#),
    ] {
        tokio::task::LocalSet::new()
            .run_until(async {
                let collected = dispatch_rankings_record(endpoint_id, path, body).await;
                assert_eq!(
                    collected.outcome.terminal,
                    ReplayTerminalStatus::Failed,
                    "{endpoint_id}: the classifier only fires on a failed terminal"
                );
                assert_eq!(
                    collected.outcome.completion_error,
                    aiperf_core::model::exchange::measure::observe::CompletionError::Present,
                    "{endpoint_id}: a malformed body is an error record on both engines"
                );
                let error = collected
                    .record()
                    .error
                    .as_ref()
                    .unwrap_or_else(|| panic!("{endpoint_id}: classified error"));
                assert_eq!(
                    error.kind,
                    ErrorKind::InvalidInferenceResult,
                    "{endpoint_id}"
                );
                assert_eq!(
                    error.report_type(),
                    "InvalidInferenceResultError",
                    "{endpoint_id}"
                );
            })
            .await;
    }
}

/// The control for the test above: a rankings 2xx that does carry a ranking
/// entry stays a valid record with no error. `ResponseData::Rankings`
/// classifies as `FrameKind::Metadata`, so `seen_content_frame` is already true
/// and the invalid-result gate cannot fire on a successful response.
#[tokio::test]
async fn valid_rankings_2xx_record_stays_valid() {
    for (endpoint_id, path, body) in [
        (
            "cohere_rankings",
            "/v2/rerank",
            r#"{"results":[{"index":0,"relevance_score":0.9}]}"#,
        ),
        (
            "cohere_rankings",
            "/v2/rerank",
            r#"[{"index":1,"score":0.87,"document":"b"},{"index":0,"score":0.02,"document":"a"}]"#,
        ),
        ("hf_tei_rankings", "/rerank", r#"[{"index":0,"score":0.9}]"#),
        (
            "nim_rankings",
            "/v1/ranking",
            r#"{"rankings":[{"index":0,"logit":0.9}]}"#,
        ),
    ] {
        tokio::task::LocalSet::new()
            .run_until(async {
                let collected = dispatch_rankings_record(endpoint_id, path, body).await;
                assert_eq!(
                    collected.outcome.terminal,
                    ReplayTerminalStatus::Completed,
                    "{endpoint_id}: {body}: a ranking payload completes the operation"
                );
                assert_eq!(
                    collected.outcome.completion_error,
                    aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
                    "{endpoint_id}: {body}: a successful ranking carries no error"
                );
                assert!(
                    collected.record().error.is_none(),
                    "{endpoint_id}: {body}: {:?}",
                    collected.record().error
                );
            })
            .await;
    }
}

#[test]
fn chat_capture_budget_units_are_profile_invariant_and_raw_caps_error_the_record() {
    let config = aiperf_core::endpoints::RawEndpointConfig {
        streaming: true,
        ..Default::default()
    };
    for retained_budget in [4096, 8192] {
        let expected_failure = None;
        let mut captures = Vec::new();
        let mut raw_sizes = Vec::new();
        let mut overflow_frames = Vec::new();
        for (model, continuous, id, created, fingerprint) in [
            ("org/m", false, "response-alpha", 7, None),
            (
                "org/m-fp8",
                true,
                "independent-id-beta",
                987654321,
                Some("fingerprint-beta"),
            ),
        ] {
            let mut frames = capture_frames(3, continuous, model);
            let mut header = frames[0].clone();
            header["choices"][0]["delta"] = serde_json::json!({"tool_calls":[{"index":0,"id":"call-shared","type":"function","function":{"name":"bash","arguments":"{"}}]});
            let mut arguments = frames[0].clone();
            arguments["choices"][0]["delta"] =
                serde_json::json!({"tool_calls":[{"index":0,"function":{"arguments":"}"}}]});
            frames[4]["choices"][0]["finish_reason"] = serde_json::json!("tool_calls");
            frames.splice(4..4, [header, arguments]);
            for frame in &mut frames {
                frame["id"] = serde_json::json!(id);
                frame["created"] = serde_json::json!(created);
                if let Some(fingerprint) = fingerprint {
                    frame["system_fingerprint"] = serde_json::json!(fingerprint);
                } else {
                    frame.as_object_mut().unwrap().remove("system_fingerprint");
                }
            }
            let mut assembler = ChatToolCallAssembler::for_capture(
                std::num::NonZeroU32::new(1_000_000).unwrap(),
                std::num::NonZeroU32::new(retained_budget).unwrap(),
                None,
                false,
            );
            overflow_frames.push(frames.iter().enumerate().find_map(|(index, frame)| {
                let chunk: ChatChunk = serde_json::from_value(frame.clone()).unwrap();
                assembler
                    .push_chunk(&chunk)
                    .err()
                    .map(|failure| (index, failure))
            }));
            let result = capture_fixture(
                frames,
                capture_request(5, 1_000_000, retained_budget),
                "chat",
                config.clone(),
            )
            .0
            .unwrap();
            assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
            assert!(result.record().error.is_none());
            raw_sizes.push(
                result
                    .record()
                    .responses
                    .iter()
                    .map(|response| match response {
                        Response::Sse(message) => message.data().map_or(0, |data| data.len()),
                        _ => 0,
                    })
                    .sum::<usize>(),
            );
            let capture = result.outcome.chat_capture.unwrap();
            assert_eq!(capture.history_content_bytes, 5);
            assert_eq!(capture.failure, expected_failure);
            if expected_failure.is_none() {
                let message = capture.message.as_ref().unwrap();
                assert_eq!(message.content.as_deref(), Some("xxx"));
                assert_eq!(message.tool_calls.len(), 1);
                assert_eq!(message.tool_calls[0].function.arguments, "{}");
            } else {
                assert!(capture.message.is_none());
            }
            captures.push(capture);
        }
        assert_ne!(raw_sizes[0], raw_sizes[1]);
        assert_eq!(captures[0], captures[1]);
        assert_eq!(overflow_frames[0], overflow_frames[1]);
        assert_eq!(
            overflow_frames[0],
            expected_failure.map(|failure| (5, failure))
        );
    }
    for (frames, request, kind) in [
        (
            capture_frames(150, false, "org/m"),
            capture_request(150, 1000, 4096),
            CaptureOverflowKind::ResponseBytes,
        ),
        (
            capture_frames(150, false, "org/m"),
            capture_request(1, 2000, 4096),
            CaptureOverflowKind::ResponseBytes,
        ),
    ] {
        let raw_cap = match request.response_capture {
            ResponseCapture::ChatMessage {
                max_response_bytes, ..
            } => max_response_bytes.get() as usize,
            _ => panic!("unexpected test case"),
        };
        let result = capture_fixture(frames, request, "chat", config.clone())
            .0
            .unwrap();
        assert!(result.record().error.is_some());
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
        assert_eq!(
            result.outcome.chat_capture.as_ref().unwrap().failure,
            Some(DispatchFailure::CaptureOverflow { kind })
        );
        let retained: usize =
            result
                .record()
                .responses
                .iter()
                .map(|response| match response {
                    Response::Sse(message) => {
                        let fields = message
                            .packets
                            .iter()
                            .map(|field| field.value.as_ref().map_or(0, String::capacity))
                            .sum::<usize>();
                        fields
                            + if message.packets.spilled() {
                                message.packets.capacity()
                                    * std::mem::size_of::<
                                        aiperf_core::model::exchange::measure::SseField,
                                    >()
                            } else {
                                0
                            }
                    }
                    _ => 0,
                })
                .sum();
        let retained =
            retained + result.record().responses.capacity() * std::mem::size_of::<Response>();
        assert!(retained <= raw_cap);
        let assembly_allocated = CHAT_CAPTURE_PEAK_CAPACITY.with(Cell::get);
        assert!(assembly_allocated <= raw_cap);
        assert!(retained + assembly_allocated <= 2 * raw_cap);
    }
}

#[tokio::test]
async fn chat_capture_charges_spilled_data_field_capacity_before_retention() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let body = "data:x\ndata:x\ndata:x\ndata:x\ndata:x\n\n";
            let parsed = SseMessage::parse(body.trim(), 0);
            assert!(parsed.packets.spilled());
            let strings = parsed
                .packets
                .iter()
                .map(|field| field.value.as_ref().unwrap().capacity())
                .sum::<usize>();
            let retained = strings
                + parsed.packets.capacity()
                    * std::mem::size_of::<aiperf_core::model::exchange::measure::SseField>();
            assert!(body.len() < 64);
            assert!(strings < 64 && retained > 64);
            let app = Router::new().route(
                "/v1/chat/completions",
                post(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                        "data:x\ndata:x\ndata:x\ndata:x\ndata:x\n\n",
                    )
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let sink = collect_sink(&base);
            let endpoint = prepared_streaming("chat");
            let exact_budget = retained + std::mem::size_of::<Response>();
            for cap in [64, (exact_budget - 1) as u32, exact_budget as u32] {
                let result = sink
                    .collect_test_report(
                        capture_request(1, cap, 64),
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
                if cap as usize != exact_budget {
                    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
                    assert!(result.record().responses.is_empty());
                    assert_eq!(
                        result.outcome.chat_capture.unwrap().failure,
                        Some(DispatchFailure::CaptureOverflow {
                            kind: CaptureOverflowKind::ResponseBytes
                        })
                    );
                } else {
                    assert_eq!(result.record().responses.len(), 1);
                    let Response::Sse(message) = &result.record().responses[0] else {
                        panic!("SSE record expected");
                    };
                    let actual = message
                        .packets
                        .iter()
                        .map(|field| field.value.as_ref().unwrap().capacity())
                        .sum::<usize>()
                        + message.packets.capacity()
                            * std::mem::size_of::<aiperf_core::model::exchange::measure::SseField>(
                            );
                    let record_capacity =
                        result.record().responses.capacity() * std::mem::size_of::<Response>();
                    assert_eq!(actual + record_capacity, cap as usize);
                    // Raw retention succeeds at exactly its full allocation budget;
                    // these non-JSON data values are rejected by typed assembly.
                    assert_eq!(
                        result.outcome.chat_capture.unwrap().failure,
                        Some(DispatchFailure::MalformedStream)
                    );
                }
            }
            server.abort();
            let _ = server.await;
        })
        .await;
}

#[test]
fn chat_capture_retains_interleaved_keepalive_comments() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(clock.clone(), async {
        // Keepalives before the first frame, between tokens, and before the
        // finish and usage frames, as OpenRouter emits them.
        let mut rest = String::new();
        for (index, frame) in capture_frames(3, false, "m").iter().enumerate() {
            rest.push_str(&format!("data: {frame}\n\n"));
            if index % 2 == 0 {
                rest.push_str(": OPENROUTER PROCESSING\n\n");
            }
        }
        rest.push_str("data: [DONE]\n\n");
        // The leading keepalive arrives immediately; the first content frame
        // only after the delay, so the first-token time shows which frame
        // released the hook.
        const FIRST_CONTENT_DELAY_NS: i64 = 150_000_000;
        let sink = TransportSink::new_multi_configured_with_connections(
            clock.clone(),
            0,
            &["http://duplex.invalid".to_owned()],
            "m",
            Default::default(),
            Rc::new(ScriptedHttpConnectionManager {
                clock: clock.clone(),
                content_type: "text/event-stream",
                chunks: vec![
                    (0, Bytes::from_static(b": OPENROUTER PROCESSING\n\n")),
                    (FIRST_CONTENT_DELAY_NS, Bytes::from(rest)),
                ],
                hold_open: false,
            }),
        )
        .unwrap();
        let endpoint = prepared_streaming("chat");
        let first_tokens = Cell::new(0_u32);
        let first_token_ns = Cell::new(0_i64);
        let result = sink
            .collect_test_report(
                capture_request(8, 1_000_000, 8192),
                endpoint.clone(),
                "m",
                EndpointDispatchHooks::new(
                    &SilentObserver,
                    &|ttft_ns| {
                        first_tokens.set(first_tokens.get() + 1);
                        first_token_ns.set(ttft_ns);
                    },
                    None,
                    TurnDataPolicy::ordinary(),
                ),
            )
            .await
            .unwrap();
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
        assert!(result.record().error.is_none());
        let capture = result.outcome.chat_capture.as_ref().unwrap();
        assert_eq!(capture.failure, None);
        assert_eq!(
            capture.message.as_ref().unwrap().content.as_deref(),
            Some("xxx")
        );
        // Keepalives are retained as raw evidence next to the data frames.
        let comments = result
            .record()
            .responses
            .iter()
            .filter(|response| {
                matches!(response, Response::Sse(message)
                if message.data().is_none()
                    && message.packets.iter().all(|packet| {
                        packet.name == aiperf_core::model::exchange::measure::SseFieldName::Comment
                    }))
            })
            .count();
        assert_eq!(comments, 4);
        // Keepalives never release the first-token hook: it fires once, for
        // the first content frame after the delay, not the leading comment.
        assert_eq!(first_tokens.get(), 1);
        assert_eq!(first_token_ns.get(), FIRST_CONTENT_DELAY_NS);
        assert_eq!(clock.now_ns(), FIRST_CONTENT_DELAY_NS);
    });
}

#[test]
fn chat_capture_bounds_preframing_and_rejects_non_data_fields() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(clock.clone(), async {
        for body in [
            "id: identifier\n\n".to_owned(),
            "event: token\n\n".to_owned(),
            "retry: 1\n\n".to_owned(),
            "unknown-field: value\n\n".to_owned(),
            format!(": {}\n\n", "x".repeat(4096)),
        ] {
            let sink = TransportSink::new_multi_configured_with_connections(
                clock.clone(),
                0,
                &["http://duplex.invalid".to_owned()],
                "m",
                Default::default(),
                Rc::new(ScriptedHttpConnectionManager {
                    clock: clock.clone(),
                    content_type: "text/event-stream",
                    chunks: vec![(0, Bytes::from(body))],
                    hold_open: false,
                }),
            )
            .unwrap();
            let endpoint = prepared_streaming("chat");
            let result = sink
                .collect_test_report(
                    capture_request(1, 64, 64),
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
            assert!(result.record().responses.is_empty());
            assert!(result.outcome.chat_capture.unwrap().failure.is_some());
        }
        let sink = TransportSink::new_multi_configured_with_connections(
            clock.clone(),
            0,
            &["http://duplex.invalid".to_owned()],
            "m",
            Default::default(),
            Rc::new(ScriptedHttpConnectionManager {
                clock: clock.clone(),
                content_type: "text/event-stream",
                chunks: vec![
                    (0, Bytes::from(vec![b'x'; 32])),
                    (0, Bytes::from(vec![b'x'; 33])),
                ],
                hold_open: true,
            }),
        )
        .unwrap();
        let endpoint = prepared_streaming("chat");
        // A read beyond the overflowing bytes deadlocks this scripted
        // runtime immediately; no wall-time watchdog is needed.
        let result = Box::pin(sink.collect_test_report(
            capture_request(1, 64, 64),
            endpoint.clone(),
            "m",
            EndpointDispatchHooks::new(&SilentObserver, &|_| {}, None, TurnDataPolicy::ordinary()),
        ))
        .await
        .unwrap();
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
        assert!(result.record().responses.is_empty());
        assert_eq!(
            result.outcome.chat_capture.unwrap().failure,
            Some(DispatchFailure::CaptureOverflow {
                kind: CaptureOverflowKind::ResponseBytes
            })
        );
        assert_eq!(clock.now_ns(), 0);
    });
}

#[test]
fn chat_capture_malformed_decode_is_sticky_before_retained_overflow() {
    let mut frames = capture_frames(3, false, "m");
    frames[1]["choices"][0]["index"] = serde_json::json!("oops");
    let config = aiperf_core::endpoints::RawEndpointConfig {
        streaming: true,
        ..Default::default()
    };
    let mut auto = capture_request(3, 4096, 1);
    auto.response_capture = ResponseCapture::Auto;
    let ordinary = capture_fixture(frames.clone(), auto, "chat", config.clone())
        .0
        .unwrap();
    let captured = capture_fixture(frames, capture_request(3, 4096, 1), "chat", config)
        .0
        .unwrap();
    assert_eq!(captured.outcome.terminal, ReplayTerminalStatus::Completed);
    assert!(captured.record().error.is_none());
    assert_eq!(captured.record().responses, ordinary.record().responses);
    assert_eq!(
        captured.outcome.response_text,
        ordinary.outcome.response_text
    );
    let capture = captured.outcome.chat_capture.unwrap();
    assert_eq!(capture.failure, Some(DispatchFailure::MalformedStream));
    assert_eq!(capture.history_content_bytes, 0);
    assert!(capture.message.is_none());
}

/// A server that repeats a semantically invalid chunk (`choices:[7]`) warns
/// once per request, not once per frame; the repeats stay at trace level.
#[test]
fn repeated_malformed_chunks_warn_once_per_request() {
    const BAD_FRAMES: usize = 25;
    let mut frames = capture_frames(BAD_FRAMES, false, "m");
    for frame in &mut frames[1..=BAD_FRAMES] {
        frame["choices"] = serde_json::json!([7]);
    }
    let config = aiperf_core::endpoints::RawEndpointConfig {
        streaming: true,
        ..Default::default()
    };
    let mut request = collect_request(None, None);
    request.max_output_tokens = BAD_FRAMES;
    let (result, logs) =
        aiperf_test_support::tracing_capture::capture_logs_at_level(tracing::Level::TRACE, || {
            capture_fixture(frames, request, "chat", config).0
        });
    result.expect("the request still produces a report");
    let warnings = logs
        .lines()
        .filter(|line| line.contains(" WARN ") && line.contains("response parsing failed"))
        .count();
    let repeats = logs
        .lines()
        .filter(|line| line.contains("TRACE") && line.contains("response parsing failed again"))
        .count();
    assert_eq!(warnings, 1, "one warning per request:\n{logs}");
    assert_eq!(repeats, BAD_FRAMES - 1, "repeats stay at trace:\n{logs}");
}

/// The live stream tail from inference-api.example.com for nvidia/moonshotai/kimi-k3 that
/// The tolerated shape, shared with the endpoints crate's assembler tests: two tool-call
/// chunks with empty content, the empty-delta finish, then the zero-index usage trailer.
fn live_usage_trailer_tail() -> Vec<Value> {
    std::fs::read_to_string(
        aiperf_test_support::workspace_root()
            .join("crates/core/tests/endpoints/fixtures/chat_usage_trailer_live_tail.ndjson"),
    )
    .expect("read endpoint-owned live usage trailer fixture")
    .lines()
    .map(|frame| serde_json::from_str(frame).unwrap())
    .collect()
}

/// At the typed-capture transport boundary: the live tail, framed as SSE with
/// `[DONE]`, completes with both calls and the trailer's usage.
#[test]
fn chat_capture_accepts_the_live_zero_index_usage_trailer() {
    let frames = live_usage_trailer_tail();
    let config = aiperf_core::endpoints::RawEndpointConfig {
        streaming: true,
        ..Default::default()
    };
    let dispatch = capture_fixture(frames, capture_request(4096, 65536, 4096), "chat", config)
        .0
        .unwrap();
    assert_eq!(dispatch.outcome.terminal, ReplayTerminalStatus::Completed);
    assert!(dispatch.record().error.is_none());
    assert_eq!(dispatch.outcome.prompt_tokens, Some(811));
    assert_eq!(dispatch.outcome.completion_tokens, Some(225));
    let capture = dispatch.outcome.chat_capture.unwrap();
    assert_eq!(capture.failure, None);
    assert_eq!(
        capture.finish,
        Some(aiperf_core::model::exchange::measure::FinishReason::ToolCalls)
    );
    assert_eq!(capture.message.unwrap().tool_calls.len(), 2);
}

#[tokio::test]
async fn json_chat_capture_defaults_missing_completion_fields_and_preserves_usage_values() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let app = Router::new().route(
                "/v1/chat/completions",
                post(|| async {
                    axum::Json(
                        serde_json::json!({"choices":[{"message":{"content":"answer"}}],
                    "usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}}),
                    )
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let sink = collect_sink(&base);
            let endpoint: Arc<dyn PreparedEndpoint> =
                aiperf_core::endpoints::EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &EndpointId::new("chat").unwrap(),
                        aiperf_core::endpoints::RawEndpointConfig {
                            streaming: false,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                    .into();
            let mut request = capture_request(1, 4096, 4096);
            request.streaming = false;
            let collected = sink
                .collect_test_report(
                    request,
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
            assert_eq!(collected.outcome.prompt_tokens, Some(2));
            assert_eq!(collected.outcome.completion_tokens, Some(3));
            assert_eq!(collected.outcome.response_text, "answer");
            let capture = collected.outcome.chat_capture.unwrap();
            assert_eq!(capture.failure, None);
            assert_eq!(
                capture.finish,
                Some(aiperf_core::model::exchange::measure::FinishReason::Stop)
            );
            assert_eq!(capture.message.unwrap().content.as_deref(), Some("answer"));
            server.abort();
            let _ = server.await;
        })
        .await;
}

#[tokio::test]
async fn json_chat_capture_bounds_declared_and_chunked_bodies_before_retention() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for declared in [true, false] {
                let app = Router::new().route(
                    "/v1/chat/completions",
                    post(move || async move {
                        let body = if declared {
                            axum::body::Body::from("x".repeat(1024))
                        } else {
                            axum::body::Body::from_stream(futures::stream::iter([
                                Ok::<_, std::convert::Infallible>(Bytes::from_static(b"{")),
                                Ok(Bytes::from(vec![b'x'; 1024])),
                            ]))
                        };
                        axum::http::Response::builder()
                            .header("content-type", "application/json")
                            .body(body)
                            .unwrap()
                    }),
                );
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let base = format!("http://{}", listener.local_addr().unwrap());
                let server = tokio::spawn(async move {
                    axum::serve(listener, app).await.unwrap();
                });
                let sink = collect_sink(&base);
                let endpoint = prepared_streaming("chat");
                let mut request = capture_request(1, 64, 64);
                request.streaming = false;
                let collected = sink
                    .collect_test_report(
                        request,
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
                assert!(
                    collected.record().responses.is_empty(),
                    "over-limit JSON is never retained"
                );
                assert_eq!(
                    collected.outcome.chat_capture.unwrap().failure,
                    Some(DispatchFailure::CaptureOverflow {
                        kind: CaptureOverflowKind::ResponseBytes
                    })
                );
                server.abort();
                let _ = server.await;
            }
        })
        .await;
}

#[tokio::test]
async fn chat_capture_rejects_unfiltered_success_and_bounds_error_bodies() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (status, declared_length) in [
                (axum::http::StatusCode::OK, true),
                (axum::http::StatusCode::BAD_REQUEST, true),
                (axum::http::StatusCode::BAD_REQUEST, false),
            ] {
                let app = Router::new().route(
                    "/v1/chat/completions",
                    post(move || async move {
                        let body = if declared_length {
                            axum::body::Body::from("x".repeat(1024))
                        } else {
                            axum::body::Body::from_stream(futures::stream::iter([
                                Ok::<_, std::convert::Infallible>(Bytes::from(vec![b'x'; 32])),
                                Ok(Bytes::from(vec![b'x'; 1024])),
                            ]))
                        };
                        axum::http::Response::builder()
                            .status(status)
                            .header(axum::http::header::CONTENT_TYPE, "application/json")
                            .body(body)
                            .unwrap()
                    }),
                );
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let base = format!("http://{}", listener.local_addr().unwrap());
                let server = tokio::spawn(async move {
                    axum::serve(listener, app).await.unwrap();
                });
                let sink = collect_sink(&base);
                let endpoint = prepared_streaming("chat");
                let collected = sink
                    .collect_test_report(
                        capture_request(1, 64, 64),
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
                assert_eq!(collected.record().status, Some(status.as_u16()));
                assert_eq!(collected.outcome.terminal, ReplayTerminalStatus::Failed);
                assert_eq!(
                    collected.record().error.as_ref().unwrap().kind,
                    ErrorKind::Sse
                );
                assert!(
                    collected.record().responses.iter().all(|response| {
                        matches!(response, Response::Text(body) if body.body.len() <= 64)
                    }),
                    "native partial error evidence must retain the existing error-body bound"
                );
                assert_eq!(
                    collected.outcome.chat_capture.unwrap().failure,
                    Some(DispatchFailure::Transport {
                        kind: ErrorKind::Sse,
                        status: Some(status.as_u16())
                    })
                );
                let mut auto_request = capture_request(1, 64, 64);
                auto_request.response_capture = ResponseCapture::Auto;
                let ordinary = sink
                    .collect_test_report(
                        auto_request,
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
                if status.is_success() {
                    let Response::Text(body) = &ordinary.record().responses[0] else {
                        panic!("Auto keeps the ordinary body fallback")
                    };
                    assert!(body.body.len() >= 1024);
                } else {
                    let [Response::Text(body)] = ordinary.record().responses.as_slice() else {
                        panic!("native non-2xx wire evidence missing");
                    };
                    let error = ordinary.record().error.as_ref().unwrap();
                    assert_eq!(error.kind, ErrorKind::Http);
                    assert_eq!(error.code, Some(status.as_u16()));
                    assert_eq!(error.report_type(), "Bad Request");
                    let expected_body = if declared_length {
                        "x".repeat(1024)
                    } else {
                        "x".repeat(32 + 1024)
                    };
                    assert_eq!(error.message, expected_body);
                    assert_eq!(body.body.as_ref(), expected_body.as_bytes());
                    assert_eq!(body.text, expected_body);
                }
                assert!(ordinary.outcome.chat_capture.is_none());
                // A success status with an unparseable body is
                // the oracle's record-level invalid-result classification;
                // a non-success status keeps the transport HTTP error.
                assert_eq!(
                    ordinary.record().error.as_ref().map(|error| error.kind),
                    if status.is_success() {
                        Some(ErrorKind::InvalidInferenceResult)
                    } else {
                        Some(ErrorKind::Http)
                    }
                );
                server.abort();
                let _ = server.await;
            }
        })
        .await;
}

#[test]
fn chat_capture_refuses_unsupported_requests_before_connection_acquisition() {
    for (endpoint, streaming, extra, expected) in [
        (
            "responses",
            false,
            None,
            ChatCaptureValidationError::Streaming,
        ),
        (
            "completions",
            true,
            None,
            ChatCaptureValidationError::Dialect,
        ),
        (
            "chat",
            true,
            Some(serde_json::Map::from_iter([(
                "logprobs".to_owned(),
                serde_json::json!(true),
            )])),
            ChatCaptureValidationError::Logprobs,
        ),
        (
            "chat",
            true,
            Some(serde_json::Map::from_iter([(
                "top_logprobs".to_owned(),
                serde_json::json!(5),
            )])),
            ChatCaptureValidationError::Logprobs,
        ),
    ] {
        let mut request = capture_request(3, 4096, 4096);
        request.streaming = streaming;
        let (result, acquisitions) = capture_fixture(
            capture_frames(3, false, "m"),
            request,
            endpoint,
            aiperf_core::endpoints::RawEndpointConfig {
                streaming,
                extra,
                ..Default::default()
            },
        );
        assert_eq!(
            result
                .err()
                .unwrap()
                .downcast_ref::<ChatCaptureValidationError>(),
            Some(&expected)
        );
        assert_eq!(acquisitions, 0);
    }
}

#[test]
fn chat_capture_preserves_every_typed_transport_error_kind() {
    for kind in [
        ErrorKind::Http,
        ErrorKind::Sse,
        ErrorKind::SseDepthLimit,
        ErrorKind::Cancelled,
        ErrorKind::Connect,
        ErrorKind::Protocol,
        ErrorKind::Timeout,
        ErrorKind::SendTimeout,
        ErrorKind::Decode,
        ErrorKind::Other,
    ] {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        drive_sim_body(clock.clone(), async {
            let sink = TransportSink::new_multi_configured_with_connections(
                clock.clone(),
                0,
                &["http://duplex.invalid".to_owned()],
                "m",
                Default::default(),
                Rc::new(GoldenChatConnectionManager {
                    clock,
                    frames: None,
                    acquisitions: None,
                    transport_error: Some(ErrorDetails {
                        kind,
                        code: None,
                        message: "injected transport failure".to_owned(),
                        cause: None,
                        cause_chain: None,
                        response_observation: None,
                        timeout_deadline: None,
                        report_type_override: None,
                    }),
                    plain_json_body: None,
                }),
            )
            .unwrap();
            let result = sink
                .collect_test_report(
                    capture_request(2, 4096, 4096),
                    prepared_streaming("chat"),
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
            assert_eq!(result.record().error.as_ref().unwrap().kind, kind);
            assert_eq!(
                result.outcome.chat_capture.unwrap().failure,
                Some(DispatchFailure::Transport { kind, status: None })
            );
        });
    }
}

struct ScriptedHttpConnectionManager {
    clock: Rc<aiperf_core::clock::SimClock>,
    content_type: &'static str,
    chunks: Vec<(i64, Bytes)>,
    hold_open: bool,
}

#[async_trait::async_trait(?Send)]
impl aiperf_core::transport_http_wire::client::pool::ConnectionManager
    for ScriptedHttpConnectionManager
{
    async fn acquire(
        &self,
        _url: &url::Url,
        _cfg: &aiperf_core::transport_http_wire::config::ClientConfig,
        _clock: Rc<dyn Clock>,
        _reuse: aiperf_core::model::exchange::measure::ConnectionReuseStrategy,
        _correlation_id: Option<&str>,
        _trace: &mut aiperf_core::model::exchange::measure::TraceData,
    ) -> Result<
        aiperf_core::transport_http_wire::client::pool::ConnectionLease,
        aiperf_core::model::exchange::measure::ErrorDetails,
    > {
        use futures::StreamExt;

        let (client_io, server_io) = aiperf_core::transport_sdk::dial::DuplexDialer::pair();
        let clock = self.clock.clone();
        let chunks = self.chunks.clone();
        let content_type = self.content_type;
        let hold_open = self.hold_open;
        tokio::task::spawn_local(async move {
            let service = hyper::service::service_fn(move |_request| {
                let clock = clock.clone();
                let chunks = chunks.clone();
                async move {
                    let body = futures::stream::iter(chunks)
                        .then(move |(delay_ns, bytes)| {
                            let clock = clock.clone();
                            async move {
                                if delay_ns > 0 {
                                    clock.sleep(delay_ns).await;
                                }
                                Ok::<_, std::convert::Infallible>(hyper::body::Frame::data(bytes))
                            }
                        })
                        .chain(futures::stream::poll_fn(move |_| {
                            if hold_open {
                                Poll::Pending
                            } else {
                                Poll::Ready(None)
                            }
                        }));
                    hyper::Response::builder()
                        .header(header::CONTENT_TYPE, content_type)
                        .body(http_body_util::StreamBody::new(body))
                }
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(hyper_util::rt::TokioIo::new(server_io), service)
                .await;
        });
        let sender = aiperf_core::transport_http_wire::client::connection::handshake_over_stream(
            hyper_util::rt::TokioIo::new(client_io),
            false,
        )
        .await?;
        Ok(aiperf_core::transport_http_wire::client::pool::ConnectionLease::one_shot(sender))
    }

    fn release_session(&self, _correlation_id: &str) {}
}

struct GoldenChatConnectionManager {
    clock: Rc<aiperf_core::clock::SimClock>,
    frames: Option<Vec<Value>>,
    acquisitions: Option<Rc<Cell<usize>>>,
    transport_error: Option<ErrorDetails>,
    /// Answer `200 application/json` with this body instead of an SSE stream,
    /// modelling a server that ignores `stream: true` (or a 2xx JSON error
    /// envelope).
    plain_json_body: Option<Bytes>,
}

#[async_trait::async_trait(?Send)]
impl aiperf_core::transport_http_wire::client::pool::ConnectionManager
    for GoldenChatConnectionManager
{
    async fn acquire(
        &self,
        _url: &url::Url,
        _cfg: &aiperf_core::transport_http_wire::config::ClientConfig,
        _clock: Rc<dyn Clock>,
        _reuse: aiperf_core::model::exchange::measure::ConnectionReuseStrategy,
        _correlation_id: Option<&str>,
        _trace: &mut aiperf_core::model::exchange::measure::TraceData,
    ) -> Result<
        aiperf_core::transport_http_wire::client::pool::ConnectionLease,
        aiperf_core::model::exchange::measure::ErrorDetails,
    > {
        use futures::stream::{self, StreamExt};
        use http_body_util::StreamBody;
        use hyper::body::Frame;
        if let Some(error) = &self.transport_error {
            return Err(error.clone());
        }
        let (client_io, server_io) = aiperf_core::transport_sdk::dial::DuplexDialer::pair();
        let clock: Rc<dyn Clock> = self.clock.clone();
        let authored = self.frames.clone();
        let authored_plain = self.plain_json_body.clone();
        if let Some(count) = &self.acquisitions {
            count.set(count.get() + 1);
        }
        tokio::task::spawn_local(async move {
            let service = hyper::service::service_fn(move |_request| {
                let clock = clock.clone();
                let authored = authored.clone();
                let authored_plain = authored_plain.clone();
                async move {
                    let defaults = [
                        serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"}}]}),
                        serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hello","reasoning_content":"why"}}]}),
                        serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"bash","arguments":"{\"cmd\":"}}]}}]}),
                        serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"true\"}"}}]}}]}),
                        serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
                        serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":3}}),
                    ];
                    let (content_type, bytes) = match authored_plain {
                        // A 2xx non-SSE answer: one complete JSON body chunk.
                        Some(plain) => ("application/json", vec![plain]),
                        None => {
                            let frames = authored.unwrap_or_else(|| defaults.to_vec());
                            let mut bytes: Vec<_> = frames
                                .iter()
                                .map(|frame| Bytes::from(format!("data: {frame}\n\n")))
                                .collect();
                            bytes.push(Bytes::from_static(b"data: [DONE]\n\n"));
                            ("text/event-stream", bytes)
                        }
                    };
                    let body = stream::iter(bytes).then(move |bytes| {
                        let clock = clock.clone();
                        async move {
                            clock.sleep(1_000_000).await;
                            Ok::<_, std::convert::Infallible>(Frame::data(bytes))
                        }
                    });
                    hyper::Response::builder()
                        .header(header::CONTENT_TYPE, content_type)
                        .body(StreamBody::new(body))
                }
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(hyper_util::rt::TokioIo::new(server_io), service)
                .await;
        });
        let sender = aiperf_core::transport_http_wire::client::connection::handshake_over_stream(
            hyper_util::rt::TokioIo::new(client_io),
            false,
        )
        .await?;
        Ok(aiperf_core::transport_http_wire::client::pool::ConnectionLease::one_shot(sender))
    }
    fn release_session(&self, _correlation_id: &str) {}
}

/// The transport terminal (`end_ns`) trails the last content response by
/// the trailing usage-only chunk's delay, and request latency tracks the
/// content boundary rather than the terminal.
///
/// Client and server share one `SimClock`, so both timestamps come from the
/// same virtual timeline and the deltas are exact. Under `RealClock` over a
/// real socket this could only be asserted as a lower bound, and even that
/// raced client-side task scheduling: `last_content_ns` is stamped when the
/// SSE-parsing task is polled, so contention could stamp it late and
/// compress the measured gap below the server's delay.
#[test]
fn request_latency_ends_at_last_content_response_not_trailing_usage_chunk() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(sim_clock.clone(), async {
        {
            let base = "http://duplex.invalid".to_string();
            let clock: Rc<dyn Clock> = sim_clock.clone();
            let sink = TransportSink::new_multi_configured_with_connections(
                clock.clone(),
                clock.now_ns(),
                std::slice::from_ref(&base),
                "m",
                crate::transports::http::sink::TransportSinkConfig::default(),
                Rc::new(DuplexConnectionManager {
                    clock: sim_clock.clone(),
                }),
            )
            .unwrap();
            sink.set_retain_raw_responses(false);
            let endpoint = prepared_streaming("chat");
            let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
            let uuid = uuid::Uuid::new_v4();
            let mut request = collect_request(None, None);
            request.uuid = uuid;
            observer.register_metadata(
                uuid,
                aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
                    phase: Phase::Profiling,
                    ..aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata::default(
                    )
                },
            );
            observer.on_arrival(uuid, 0, 2, 2);
            let on_first_token = |_: i64| {};

            let dispatch = sink
                .collect_test_report(
                    request,
                    endpoint.clone(),
                    "m",
                    EndpointDispatchHooks::new(
                        &observer,
                        &on_first_token,
                        None,
                        TurnDataPolicy::ordinary(),
                    ),
                )
                .await
                .unwrap();

            assert_eq!(dispatch.outcome.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(
                dispatch.outcome.completion_error,
                aiperf_core::model::exchange::measure::observe::CompletionError::Absent
            );

            assert!(dispatch.record().responses.is_empty());

            // Mirrors `ThreadPerCoreExecutor::settle_turn`'s enrichment of the
            // observer-tracked record with transport-level facts: this test
            // exercises the transport layer directly rather than through the
            // scheduler, so it must feed `record_response` itself exactly as
            // that call site does.
            observer.record_response(
                uuid,
                aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata {
                    start_ns: Some(dispatch.outcome.start_ns),
                    end_ns: Some(dispatch.outcome.end_ns),
                    last_content_ns: dispatch.outcome.last_content_ns,
                    prompt_tokens: dispatch.outcome.prompt_tokens,
                    completion_tokens: dispatch.outcome.completion_tokens,
                    http: dispatch.outcome.http,
                    trace_data: dispatch.native_response.trace_data,
                    cancellation_ns: None,
                },
            );
            let record = observer.snapshot_record(uuid, 0).expect("terminal record");

            // One shared virtual clock leaves no real-world slack to
            // absorb, so these are exact rather than lower bounds: a
            // tolerance band here would mask a regression in the observer's
            // timestamp bookkeeping, which is what this test exists to
            // catch.
            assert_eq!(
                record.end_ns - record.start_ns,
                TRAILING_TERMINAL_DELAY_NS,
                "the transport terminal must include usage, DONE, and close delays"
            );
            let last_content_ns = record
                .last_content_ns
                .expect("a content-bearing response was observed");
            assert!(
                last_content_ns < record.end_ns,
                "last content response must precede the trailing usage-only terminal"
            );
            assert_eq!(
                record.end_ns - last_content_ns,
                TRAILING_TERMINAL_DELAY_NS,
                "the transport terminal must retain every trailing delay"
            );
            let last_raw_ns = record
                .http
                .last_response_ns
                .expect("DONE is a raw response");
            assert_eq!(
                last_raw_ns - last_content_ns,
                TRAILING_USAGE_DELAY_NS + TRAILING_DONE_DELAY_NS,
                "raw response metadata ends at DONE, not content or connection close"
            );
            assert_eq!(record.end_ns - last_raw_ns, TRAILING_CLOSE_DELAY_NS);
            assert_eq!(
                record.latency_ns(),
                last_content_ns - record.start_ns,
                "request latency must end at the last content response, not the \
                     trailing usage-only terminal"
            );
        }
    });
}

/// What one simulated chat dispatch reports for the sink tests.
struct AllowEmptyChatOutcome {
    start_ns: i64,
    ttft_ns: i64,
    ttfo_ns: i64,
    response_text: String,
    output_tokens: Option<u64>,
    first_content_chunk_tokens: Option<u64>,
    first_content_chunk_explicit_empty: bool,
    live_ttft_deltas: Vec<i64>,
}

/// Drive one streaming chat dispatch over authored `frames` on a shared
/// `SimClock` and return the record's timing and token facts.
///
/// The duplex server delays every authored frame by one millisecond, so
/// frame arrivals are exact and strictly ordered.
fn run_allow_empty_chat(
    frames: Vec<serde_json::Value>,
    allow_empty: bool,
    per_chunk_usage: bool,
) -> AllowEmptyChatOutcome {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(sim_clock.clone(), async {
        let clock: Rc<dyn Clock> = sim_clock.clone();
        let sink = TransportSink::new_multi_configured_with_connections(
            clock.clone(),
            0,
            &["http://duplex.invalid".to_string()],
            "m",
            crate::transports::http::sink::TransportSinkConfig::default(),
            Rc::new(GoldenChatConnectionManager {
                clock: sim_clock.clone(),
                frames: Some(frames),
                acquisitions: None,
                transport_error: None,
                plain_json_body: None,
            }),
        )
        .unwrap();
        let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
        let mut request = collect_request(None, None);
        request.uuid = uuid::Uuid::from_u128(3531);
        let uuid = request.uuid;
        observer.register_metadata(
            uuid,
            aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
                phase: Phase::Profiling,
                ..Default::default()
            },
        );
        observer.on_arrival(uuid, 0, 2, 2);
        let endpoint: Arc<dyn PreparedEndpoint> =
            aiperf_core::endpoints::EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
                    aiperf_core::endpoints::RawEndpointConfig {
                        streaming: true,
                        allow_empty_content: allow_empty,
                        // Per-chunk usage is only readable when the server's
                        // token counts are trusted; the endpoint rejects the
                        // combination otherwise.
                        use_server_token_count: per_chunk_usage,
                        per_chunk_usage,
                        ..aiperf_core::endpoints::RawEndpointConfig::default()
                    },
                )
                .unwrap()
                .into();
        let live_ttfts = Rc::new(std::cell::RefCell::new(Vec::new()));
        let sink_ttfts = Rc::clone(&live_ttfts);
        let on_first_token = move |ttft_ns: i64| sink_ttfts.borrow_mut().push(ttft_ns);
        let mut dispatch = sink
            .collect_test_report(
                request,
                endpoint.clone(),
                "m",
                EndpointDispatchHooks::new(
                    &observer,
                    &on_first_token,
                    None,
                    TurnDataPolicy::ordinary(),
                ),
            )
            .await
            .unwrap();
        assert_eq!(dispatch.outcome.terminal, ReplayTerminalStatus::Completed);
        observer.record_response(
            uuid,
            aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata {
                start_ns: Some(dispatch.outcome.start_ns),
                end_ns: Some(dispatch.outcome.end_ns),
                last_content_ns: dispatch.outcome.last_content_ns,
                prompt_tokens: dispatch.outcome.prompt_tokens,
                completion_tokens: dispatch.outcome.completion_tokens,
                http: dispatch.outcome.http,
                trace_data: dispatch.native_response.trace_data.take(),
                cancellation_ns: None,
            },
        );
        let record = observer.snapshot_record(uuid, 0).expect("terminal record");
        AllowEmptyChatOutcome {
            start_ns: record.start_ns,
            ttft_ns: record.first_token_ns.expect("a first token frame"),
            ttfo_ns: record
                .first_output_token_ns
                .expect("a first output token frame"),
            response_text: dispatch.outcome.response_text.clone(),
            output_tokens: record.tokens.output,
            first_content_chunk_tokens: record.tokens.first_content_chunk_tokens,
            first_content_chunk_explicit_empty: record.tokens.first_content_chunk_explicit_empty,
            live_ttft_deltas: live_ttfts.borrow().clone(),
        }
    })
}

/// At the client sink: the chat `allow_empty_content` opt-in
/// retains an explicit empty leading chunk as a zero-token content frame.
/// TTFT anchors on it, TTFO still waits for the first non-empty output
/// token, the token totals are unchanged, and the live first-token
/// callback fires on the empty frame rather than the first real token.
///
/// One shared `SimClock` makes the frame arrivals exact: the duplex server
/// delays every authored frame by one millisecond, so the empty frame
/// precedes the first real content frame deterministically.
#[test]
fn chat_allow_empty_content_anchors_ttft_without_changing_ttfo_or_tokens() {
    // The leading empty chunk carries no usage, so it takes the typed fast
    // path; the generic-path regressions below cover usage-bearing frames.
    let run = |allow_empty| {
        run_allow_empty_chat(
            vec![
                serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}),
                serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hello"}}]}),
                serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1}}),
            ],
            allow_empty,
            false,
        )
    };
    let off = run(false);
    assert_eq!(
        off.ttft_ns, off.ttfo_ns,
        "with the opt-in off the empty chunk is not a content frame, so TTFT is the first real token"
    );
    assert_eq!(
        off.live_ttft_deltas.len(),
        1,
        "the live first-token callback fires exactly once"
    );

    let on = run(true);
    assert!(
        on.ttft_ns < on.ttfo_ns,
        "the opt-in anchors TTFT on the empty chunk, strictly before the first output token"
    );
    assert_eq!(
        on.output_tokens, off.output_tokens,
        "the retained empty chunk adds no output tokens"
    );
    assert_eq!(
        on.live_ttft_deltas.len(),
        1,
        "the live first-token callback still fires exactly once"
    );
    // The live callback and the record share one dispatch start, so the
    // live delta is the record's TTFT delta; the empty frame precedes the
    // first real token by the duplex server's per-frame delay.
    assert!(
        on.live_ttft_deltas[0] < on.ttfo_ns - on.start_ns,
        "the live TTFT precedes the first output token, so it anchored on the empty frame"
    );
}

/// An empty delta whose `object` is absent or null must
/// not anchor TTFT even with `allow_empty_content` on. The oracle gates the
/// opt-in on the literal `chat.completion.chunk` object; the dispatch
/// compatibility shim synthesizes that discriminator for an object-less
/// `choices` envelope, so it must strip the synthesized empty content
/// (`parse_endpoint_response`) rather than let it reach the live
/// first-token latch or the record's timeline.
///
/// Two empty openers per discriminator cover both reduction paths: a
/// usage-free one (typed fast path for the record; the shared first-token
/// predicate, through the shim, for the live latch) and a usage-bearing one,
/// which the typed path skips so the generic path reduces it. Neither may
/// anchor TTFT or take the per-chunk usage latch.
#[test]
fn chat_allow_empty_content_ignores_an_object_less_empty_delta() {
    for object in [None, Some(Value::Null)] {
        let mut frames = vec![
            serde_json::json!({"id":"golden","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}),
            serde_json::json!({"id":"golden","choices":[{"index":0,"delta":{"content":""}}],"usage":{"prompt_tokens":2,"completion_tokens":0}}),
        ];
        if let Some(object) = &object {
            for frame in &mut frames {
                frame["object"] = object.clone();
            }
        }
        frames.extend([
            serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hello there"}}],"usage":{"prompt_tokens":2,"completion_tokens":2}}),
            serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
            serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":2}}),
        ]);
        let outcome = run_allow_empty_chat(frames, true, true);
        assert_eq!(
            outcome.ttft_ns, outcome.ttfo_ns,
            "an object-less empty delta is not an opted-in frame, so TTFT is the first real token; object: {object:?}"
        );
        assert_eq!(
            outcome.live_ttft_deltas,
            vec![outcome.ttfo_ns - outcome.start_ns],
            "the live first-token latch fires once, on the first real token; object: {object:?}"
        );
        assert_eq!(
            outcome.first_content_chunk_tokens,
            Some(2),
            "the object-less empty frame must not take the first-content-chunk usage latch; object: {object:?}"
        );
    }
}

#[test]
fn chat_objectless_delta_text_is_usage_independent() {
    for object in [
        None,
        Some(Value::Null),
        Some(Value::String("chat.completion.chunk".into())),
    ] {
        let run = |with_usage| {
            let mut content = serde_json::json!({
                "id": "golden",
                "choices": [{"index": 0, "delta": {"content": "hello"}}],
            });
            if let Some(object) = &object {
                content["object"] = object.clone();
            }
            if with_usage {
                content["usage"] = serde_json::json!({"prompt_tokens": 2, "completion_tokens": 1});
            }
            run_allow_empty_chat(
                vec![
                    content,
                    serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                    serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1}}),
                ],
                false,
                with_usage,
            )
        };

        let without_usage = run(false);
        let with_usage = run(true);
        assert_eq!(without_usage.response_text, "hello", "object: {object:?}");
        assert_eq!(
            with_usage.response_text, without_usage.response_text,
            "usage must not change delta extraction for object: {object:?}"
        );
    }
}

#[test]
fn chat_objectless_parser_matrix_preserves_delta_and_usage() {
    use aiperf_core::model::exchange::endpoint_models::ResponseData;

    let endpoint = prepared_streaming("chat");
    let adapter = WorkerPreparedEndpointAdapter(endpoint.clone());
    for object in [
        None,
        Some(Value::Null),
        Some(Value::String("chat.completion.chunk".into())),
    ] {
        for with_usage in [false, true] {
            let mut body = serde_json::json!({
                "choices": [{"index": 0, "delta": {"content": "hello"}}],
            });
            if let Some(object) = &object {
                body["object"] = object.clone();
            }
            if with_usage {
                body["usage"] = serde_json::json!({"prompt_tokens": 2, "completion_tokens": 1});
            }
            let parsed = parse_endpoint_response(&adapter, &ServerResponse::from_json(100, body))
                .unwrap()
                .expect("content or usage retains the response");
            assert_eq!(
                parsed.data,
                Some(ResponseData::Text {
                    text: "hello".into()
                }),
                "object: {object:?}, usage: {with_usage}"
            );
            assert_eq!(
                parsed.usage.is_some(),
                with_usage,
                "object: {object:?}, usage: {with_usage}"
            );
        }
    }
}

/// The generic reduction path: an explicit
/// `chat.completion.chunk` empty opener that also carries per-chunk usage
/// (vLLM `continuous_usage_stats`) is skipped by the typed fast path, so
/// only the generic path can record it. Under the opt-in it must anchor
/// the record's TTFT (the generic-path zero-token emission) and supply the
/// first-content-chunk usage (`capture_opted_in_empty_frame_usage`). That
/// latch retains `completion_tokens: 0`; the oracle's `_decode_token_count`
/// then overrides the count for an explicit empty first chunk and returns
/// the whole OSL, not the `osl - 1` fallback. With the opt-in off the empty
/// frame is not a content frame and the first real chunk's usage is latched
/// instead.
#[test]
fn chat_allow_empty_content_generic_path_anchors_ttft_and_latches_usage() {
    let run = |allow_empty| {
        run_allow_empty_chat(
            vec![
                serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""}}],"usage":{"prompt_tokens":2,"completion_tokens":0}}),
                serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hello there"}}],"usage":{"prompt_tokens":2,"completion_tokens":2}}),
                serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                serde_json::json!({"id":"golden","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":2}}),
            ],
            allow_empty,
            true,
        )
    };

    let off = run(false);
    assert_eq!(off.ttft_ns, off.ttfo_ns);
    assert!(!off.first_content_chunk_explicit_empty);
    assert_eq!(
        off.first_content_chunk_tokens,
        Some(2),
        "with the opt-in off the first real chunk supplies the per-chunk usage"
    );

    let on = run(true);
    assert!(
        on.ttft_ns < on.ttfo_ns,
        "the generic path records the usage-bearing empty frame, anchoring the record's TTFT before the first output token"
    );
    assert!(on.first_content_chunk_explicit_empty);
    assert_eq!(
        on.first_content_chunk_tokens,
        Some(0),
        "the generic path latches the empty frame's per-chunk usage, as the oracle does"
    );
    // The token-total claim is asserted by the typed-path test above, which
    // runs with `per_chunk_usage` off and so counts client tokens. Both runs
    // here read the server's usage, so comparing their totals would hold
    // whatever the empty frame did.
    assert_eq!(
        on.live_ttft_deltas,
        vec![on.ttft_ns - on.start_ns],
        "the live first-token latch fires once, on the empty frame"
    );
}

#[tokio::test]
async fn capture_off_omits_artifact_headers_without_omitting_wire_headers() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (base, mut received_headers) = spawn_header_capture_chat_mock().await;
            let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
            let sink = TransportSink::new_multi_configured(
                clock.clone(),
                clock.now_ns(),
                std::slice::from_ref(&base),
                "m",
                crate::transports::http::sink::TransportSinkConfig {
                    capture_raw: false,
                    ..fixture_sink_config()
                },
            )
            .unwrap();
            let endpoint = prepared_streaming("chat");
            let mut request = collect_request(None, None);
            request.headers.insert(
                "x-wire-sentinel".to_string(),
                "configured-header".to_string(),
            );
            let observer = SilentObserver;
            let on_first_token = |_: i64| {};

            let dispatch = sink
                .collect_test_report(
                    request,
                    endpoint.clone(),
                    "m",
                    EndpointDispatchHooks::new(
                        &observer,
                        &on_first_token,
                        None,
                        TurnDataPolicy::ordinary(),
                    ),
                )
                .await
                .unwrap();

            assert_eq!(dispatch.record().status, Some(200));
            assert!(dispatch.record().request_headers.is_empty());
            let headers = received_headers.recv().await.unwrap();
            assert_eq!(
                headers
                    .get("x-wire-sentinel")
                    .and_then(|value| value.to_str().ok()),
                Some("configured-header")
            );
        })
        .await;
}

/// Dispatch one streaming chat turn through the real endpoint-aware path at
/// the given artifact-capture flags, returning the canonical request payload
/// the sink handed back.
async fn dispatch_payload_at(base: &str, capture_raw: bool) -> Bytes {
    let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    let sink = TransportSink::new_multi_configured(
        clock.clone(),
        clock.now_ns(),
        std::slice::from_ref(&base.to_string()),
        "m",
        crate::transports::http::sink::TransportSinkConfig {
            capture_raw,
            ..fixture_sink_config()
        },
    )
    .unwrap();
    let endpoint = prepared_streaming("chat");
    let request = Request {
        uuid: uuid::Uuid::new_v4(),
        input_length: 2,
        max_output_tokens: 2,
        prompt_text: Some("hello world".to_string()),
        body: None,
        headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        streaming: true,
        x_correlation_id: None,
        is_final_turn: true,
        response_capture: ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        image_count: None,
        num_choices: None,
        recorded_api_time_ns: None,
        recorded_ttft_ns: None,
        current_turn_boundary: None,
        asks_for_one_token: false,
    };
    let observer = SilentObserver;
    let on_first_token = |_: i64| {};
    sink.collect_test_report(
        request,
        endpoint.clone(),
        "m",
        EndpointDispatchHooks::new(&observer, &on_first_token, None, TurnDataPolicy::ordinary()),
    )
    .await
    .unwrap()
    .request_payload()
    .clone()
}

#[test]
fn ordinary_dispatch_requires_typed_predecision_provider_origin() {
    let provider_errors = [
        ErrorDetails::http(429, "private-provider-error"),
        ErrorDetails::http(503, "private-provider-error"),
        ErrorDetails::from(std::io::Error::new(
            std::io::ErrorKind::ConnectionRefused,
            "private-provider-error",
        )),
        ErrorDetails::send_timeout(),
        ErrorDetails {
            kind: ErrorKind::Timeout,
            code: None,
            message: "private-provider-error".into(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        },
        ErrorDetails::sse("private-provider-error"),
    ];
    let mut record = RequestRecord::started(0);
    for error in provider_errors {
        record.error = Some(error);
        assert!(
            ordinary_provider_origin(&record, ReplayTerminalStatus::Failed, false, false).is_some()
        );
        assert!(
            ordinary_provider_origin(&record, ReplayTerminalStatus::Completed, false, false)
                .is_none()
        );
        assert!(
            ordinary_provider_origin(&record, ReplayTerminalStatus::Failed, true, false).is_none()
        );
        assert!(
            ordinary_provider_origin(&record, ReplayTerminalStatus::Failed, false, true).is_none()
        );
    }
    for error in [
        ErrorDetails::http(400, "private-local-error"),
        ErrorDetails::cancelled("private-local-error"),
        ErrorDetails::decode("private-local-error"),
        ErrorDetails {
            kind: ErrorKind::Protocol,
            code: None,
            message: "private-local-error".into(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        },
        ErrorDetails::other("private-local-error"),
    ] {
        record.error = Some(error);
        assert!(
            ordinary_provider_origin(&record, ReplayTerminalStatus::Failed, false, false).is_none()
        );
    }
    record.error = None;
    assert!(
        ordinary_provider_origin(&record, ReplayTerminalStatus::Failed, false, false).is_none()
    );
}

#[tokio::test]
async fn ordinary_http_status_retains_origin_without_exposing_diagnostics() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            for (status, is_provider) in [
                (axum::http::StatusCode::SERVICE_UNAVAILABLE, true),
                (axum::http::StatusCode::BAD_REQUEST, false),
            ] {
                let app = Router::new()
                    .route("/v1/chat/completions", post(move || async move { status }));
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("bind ordinary provider test server");
                let address = listener.local_addr().expect("provider test address");
                tokio::spawn(async move {
                    axum::serve(listener, app)
                        .await
                        .expect("serve ordinary provider response");
                });
                let sink = collect_sink(&format!("http://{address}"));
                let endpoint = prepared_streaming("chat");
                let collected = sink
                    .collect_test_report(
                        collect_request(None, None),
                        endpoint.clone(),
                        "m",
                        EndpointDispatchHooks::new(
                            &SilentObserver,
                            &|_| {},
                            None,
                            TurnDataPolicy::restricted_transient(),
                        ),
                    )
                    .await
                    .expect("ordinary HTTP status returns a terminal record");
                assert_eq!(collected.provider_origin.is_some(), is_provider);
                assert_eq!(collected.outcome.terminal, ReplayTerminalStatus::Failed);
                assert!(!format!("{:?}", collected.provider_origin).contains("127.0.0.1"));
            }
        })
        .await;
}

/// Pin BOTH directions of the canonical-payload gate at the seam that decides
/// it, which no product artifact can observe on its own.
///
/// A wrongly-CLOSED gate loses an artifact and is caught downstream
/// (`test_exact_fold_ab_parity`, `test_http_raw_capture`). A wrongly-OPEN one
/// is silent: the artifacts are identical and only the per-dispatch
/// allocation returns. `TransportSinkConfig::default()` deliberately opens the
/// gate, so any future construction site that forgets to stamp the run's
/// artifact selection reverts the saving with no other signal — this assertion
/// is that signal.
#[tokio::test]
async fn request_payload_is_taken_only_when_an_artifact_consumes_it() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let base = crate::kernel::test_util::spawn_mock().await;

            // Closed: the raw artifact is not selected, so nothing would read
            // the payload and no handle is taken.
            //
            // `inputs.json` is deliberately NOT a second leg here. It is
            // projected from the resident dataset at finalize
            // (`compose_sidecars::build_up_front_input_sessions`) and a run
            // that cannot be projected that way is rejected before any phase
            // runs, so no dispatched payload reaches it. Re-introducing a
            // payload-sourced `inputs.json` must reopen this gate — and this
            // assertion is what fails if it does not.
            assert!(
                dispatch_payload_at(&base, false).await.is_empty(),
                "no artifact consumes the canonical payload, so the gate must \
                     not take a handle on the assembled body"
            );

            // Open: the raw artifact reads the payload back verbatim.
            let raw = dispatch_payload_at(&base, true).await;
            assert!(
                !raw.is_empty(),
                "the raw artifact consumes the canonical payload, so the gate \
                     must capture it"
            );

            // And what is recorded is the canonical chat body actually sent.
            assert_eq!(
                serde_json::from_slice::<Value>(&raw).unwrap(),
                aiperf_core::endpoints::chat_request_body("m", &[("user", "hello world")], 2),
            );
        })
        .await;
}

/// Records the endpoint metrics one dispatch observed.
#[derive(Default)]
struct ImageObserver {
    num_images: Cell<Option<usize>>,
    input_tokens: RefCell<Vec<Option<usize>>>,
}

impl RequestObserver for ImageObserver {
    fn on_arrival(&self, _: uuid::Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: uuid::Uuid, _: i64, _: usize) {}
    fn on_token(&self, _: uuid::Uuid, _: i64) {}
    fn on_endpoint_metrics(&self, _: uuid::Uuid, metrics: ObservedEndpointMetrics) {
        self.num_images.set(metrics.num_images);
    }
    fn on_input_tokens(&self, _: uuid::Uuid, input_tokens: Option<usize>) {
        self.input_tokens.borrow_mut().push(input_tokens);
    }
    fn on_terminal(&self, _: uuid::Uuid, _: ReplayTerminalStatus) {}
}

fn image_payload(images: u32) -> Value {
    let mut content = vec![serde_json::json!({"type": "text", "text": "what is this"})];
    for _ in 0..images {
        content.push(serde_json::json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}));
    }
    serde_json::json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": content}]})
}

#[tokio::test]
async fn image_count_domain_agrees_between_composed_parse_and_listener_routes() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let base = crate::kernel::test_util::spawn_mock().await;
            let (sink, reference) = chat_sink_and_reference(&base);
            let endpoint = prepared_streaming("chat");
            for (images, expected) in [(None, None), (Some(0), None), (Some(2), Some(2))] {
                let (parsed, _) = dispatch_images_at(&base, None, images).await;
                let (composed, _) = dispatch_images_at(&base, images, images).await;
                assert_eq!(parsed, expected, "parse {images:?}");
                assert_eq!(composed, parsed, "composed {images:?}");
                let body = images.map(|count| serde_json::to_vec(&image_payload(count)).unwrap());
                let mut record = RequestRecord::started(0);
                record.end_ns = Some(10);
                record.status = Some(500);
                let observer = ImageObserver::default();
                let mut report = test_report(uuid::Uuid::new_v4());
                sink.replay_collected_record(
                    RecordReplayRequest {
                        uuid: report.uuid,
                        endpoint: &reference,
                        model: "m",
                        request_body: body.as_deref(),
                        request_path: "/v1/chat/completions",
                        record,
                    },
                    endpoint.clone(),
                    10,
                    &observer,
                    2,
                    &mut report,
                )
                .await
                .unwrap();
                assert_eq!(observer.num_images.get(), expected, "listener {images:?}");
            }
        })
        .await;
}

/// Ollama accounting reads only the dialect's actual input fields. The real
/// endpoint input counter uses a deterministic byte tokenizer here, and the
/// observer checks the same reduction's exported image metric.
#[tokio::test(flavor = "current_thread")]
async fn ollama_reduction_selects_dialect_inputs_and_omits_unknown_images() {
    let sink = collect_sink("http://127.0.0.1:1").with_optional_token_accounting(Some(
        crate::kernel::test_util::off_reactor_input_accounting(),
    ));
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    for (name, sent_body, expected_isl, expected_images) in [
        (
            "ollama_generate",
            &br#"{"prompt":"hello","system":"sys","messages":[{"role":"user","content":"wrong"}],"images":["a","b"]}"#[..],
            Some(9),
            Some(2),
        ),
        (
            "ollama_chat",
            &br#"{"messages":[{"role":"user","content":"hello","images":["a","b"]}],"input":[{"role":"user","content":"wrong"}]}"#[..],
            Some(5),
            Some(2),
        ),
        (
            "ollama_generate",
            &br#"{"prompt":"hello","images":["valid",7]}"#[..],
            Some(5),
            None,
        ),
        (
            "ollama_chat",
            &br#"{"messages":[{"role":"user","content":"hello","images":["valid",7]}]}"#[..],
            Some(5),
            None,
        ),
    ] {
        let endpoint: Arc<dyn PreparedEndpoint> = registry.prepare(&aiperf_core::registry::registry_id::RegistryId::new(name).unwrap(),
        aiperf_core::endpoints::RawEndpointConfig::default(),).unwrap().into();
        let adapter = WorkerPreparedEndpointAdapter(endpoint.clone());
        let binding =
            MetadataHttpEndpointBinding::from_prepared(endpoint.as_ref(), &sink.base_urls, "m");
        let observer = ImageObserver::default();
        let mut record = RequestRecord::started(0);
        record.end_ns = Some(10);
        record.status = Some(500);
        let uuid = uuid::Uuid::new_v4();
        let mut report = test_report(uuid);
        let reduced = sink
            .reduce_test_report(
                RecordReduction {
                    projected_json: None,
                    uuid,
                    input_length: 999,
                    sent_body: CanonicalSentBody::Bytes(sent_body),
                    image_count_known: false,
                    endpoint: &adapter,
                    binding: &binding,
                    observer: &observer,
                    first_token_released: &Cell::new(false),
                    on_first_token: &|_| {},
                    data_policy: TurnDataPolicy::ordinary(),
                    captures_turn: false,
                    asks_for_one_token: false,
                    chat_assembler: &mut None,
                    store_requested: false,
                    endpoint_metrics: ObservedEndpointMetrics::default(),
                    streamed: None,
                    request_url: "http://127.0.0.1:1",
                    source: RecordSource::ListenerReplay,
                },
                &record,
                &mut report,
            )
            .unwrap();
        assert_eq!(reduced.terminal, ReplayTerminalStatus::Failed);
        emit_test_report(&observer, &mut report).await;
        assert_eq!(*observer.input_tokens.borrow(), vec![expected_isl], "{name}");
        assert_eq!(observer.num_images.get(), expected_images, "{name}");
    }
}

/// Dispatch one multimodal chat body, optionally handing dispatch the image
/// count composition already established, and report what was observed.
async fn dispatch_images_at(
    base: &str,
    known: Option<u32>,
    wire_images: Option<u32>,
) -> (Option<usize>, u64) {
    let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    let sink = TransportSink::new_multi_configured(
        clock.clone(),
        clock.now_ns(),
        std::slice::from_ref(&base.to_string()),
        "m",
        fixture_sink_config(),
    )
    .unwrap();
    let endpoint = prepared_streaming("chat");
    let body = wire_images.map(|count| serde_json::to_vec(&image_payload(count)).unwrap());
    let request = Request {
        uuid: uuid::Uuid::new_v4(),
        input_length: 2,
        max_output_tokens: 2,
        // The no-image case authors an empty text prompt, not absent content.
        prompt_text: wire_images.is_none().then(String::new),
        body: body.map(|body| {
            aiperf_core::segment_store::body_plan::RequestBody::wire(Bytes::from(body))
        }),
        headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        streaming: true,
        x_correlation_id: None,
        is_final_turn: true,
        response_capture: ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        image_count: known,
        // The fixture body carries no `n`, so the compiled program fixes the
        // count at one and dispatch need not decode it.
        num_choices: Some(1),
        recorded_api_time_ns: None,
        recorded_ttft_ns: None,
        current_turn_boundary: None,
        asks_for_one_token: false,
    };
    let observer = ImageObserver::default();
    let on_first_token = |_: i64| {};
    let before = BODY_PARSE_SKIPS.get();
    sink.collect_test_report(
        request,
        endpoint.clone(),
        "m",
        EndpointDispatchHooks::new(&observer, &on_first_token, None, TurnDataPolicy::ordinary()),
    )
    .await
    .unwrap();
    (observer.num_images.get(), BODY_PARSE_SKIPS.get() - before)
}

/// Pin that a composed image count actually replaces the body re-parse, and
/// that it answers what the parse would have.
///
/// Only the second half is observable from any artifact: both paths report the
/// same `num_images`, so a build that stopped trusting the composed count
/// would export identical output and silently pay this gate's body deserialize
/// on every timed dispatch. The skip count is the only signal.
#[tokio::test]
async fn a_composed_image_count_replaces_the_body_reparse() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let base = crate::kernel::test_util::spawn_mock().await;

            let (parsed_images, parsed_skips) = dispatch_images_at(&base, None, Some(2)).await;
            assert_eq!(parsed_skips, 0, "an unknown count must parse the body");

            let (known_images, known_skips) = dispatch_images_at(&base, Some(2), Some(2)).await;
            assert_eq!(
                known_skips, 1,
                "an established count must skip the body parse"
            );

            assert_eq!(
                known_images, parsed_images,
                "the composed count must equal what parsing the same body reports"
            );
            assert_eq!(known_images, Some(2));
        })
        .await;
}

/// A chat body carrying `images` image parts and an explicit `n`.
fn chat_payload_with_n(n: u64, images: u32) -> Value {
    let mut payload = image_payload(images);
    payload
        .as_object_mut()
        .expect("the chat fixture is an object")
        .insert("n".to_owned(), serde_json::json!(n));
    payload
}

/// Dispatch one chat body with the facts composition already established, and
/// report what the dispatch did with them: the observed image count, how many
/// eager pre-send body decodes ran, how many were skipped, and the
/// single-choice attribution it prepared.
async fn dispatch_chat_facts_at(
    base: &str,
    known_images: Option<u32>,
    num_choices: Option<u64>,
    body: Value,
) -> (Option<usize>, u64, u64, Option<bool>) {
    dispatch_chat_facts_at_with_request_id(base, known_images, num_choices, body, None).await
}

async fn dispatch_chat_facts_at_with_request_id(
    base: &str,
    known_images: Option<u32>,
    num_choices: Option<u64>,
    body: Value,
    request_id_field: Option<&'static str>,
) -> (Option<usize>, u64, u64, Option<bool>) {
    let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    let mut sink = TransportSink::new_multi_configured(
        clock.clone(),
        clock.now_ns(),
        std::slice::from_ref(&base.to_string()),
        "m",
        fixture_sink_config(),
    )
    .unwrap();
    sink.request_id_field = request_id_field;
    let endpoint = prepared_streaming("chat");
    let request = Request {
        uuid: uuid::Uuid::new_v4(),
        input_length: 2,
        max_output_tokens: 2,
        prompt_text: None,
        body: Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
            Bytes::from(serde_json::to_vec(&body).unwrap()),
        )),
        headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        streaming: true,
        x_correlation_id: None,
        is_final_turn: true,
        response_capture: ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        image_count: known_images,
        num_choices,
        recorded_api_time_ns: None,
        recorded_ttft_ns: None,
        current_turn_boundary: None,
        asks_for_one_token: false,
    };
    let observer = ImageObserver::default();
    let on_first_token = |_: i64| {};
    let skips_before = BODY_PARSE_SKIPS.get();
    let decodes_before = EAGER_BODY_DECODES.get();
    let collected = Box::pin(sink.collect_test_report(
        request,
        endpoint.clone(),
        "m",
        EndpointDispatchHooks::new(&observer, &on_first_token, None, TurnDataPolicy::ordinary()),
    ))
    .await
    .unwrap();
    let prepared_single_choice = match &collected.exchange {
        TestExchange::Pending(report) => report.prepared_single_choice(),
        TestExchange::Ready(_) => panic!("a collected report keeps its pending report"),
    };
    (
        observer.num_images.get(),
        BODY_PARSE_SKIPS.get() - skips_before,
        EAGER_BODY_DECODES.get() - decodes_before,
        prepared_single_choice,
    )
}

/// The eager pre-send decode must not run when the compiled program already
/// fixes `n` and composition already fixed the image count.
///
/// This is the defect the composed-image-count test above cannot see on its
/// own: on a build where the chat arm always decoded, that test still observes
/// the same `num_images` and the same single-choice attribution. Asserting this
/// gate's decode counter is zero is what makes the skip observable, and
/// asserting the same dispatch decodes when `n` is unknown is what makes the
/// zero meaningful. The counter observes this gate only: these fixtures use the
/// default `TransportSinkConfig` with no accounting, so it is also the only
/// decode in the test, but a default production run decodes the body once more
/// for the client ISL count.
#[tokio::test]
async fn a_known_sequence_count_and_image_count_skip_the_eager_body_decode() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let base = crate::kernel::test_util::spawn_mock().await;

            let (images, skips, decodes, single_choice) =
                dispatch_chat_facts_at(&base, Some(2), Some(1), chat_payload_with_n(1, 2)).await;
            assert_eq!(decodes, 0, "the eager decode must not run");
            assert_eq!(skips, 1, "the dispatch must record the skip");
            assert_eq!(images, Some(2));
            assert_eq!(single_choice, Some(true));

            // The same body with `n` unknown still needs the decode. Without
            // this arm a build that never decoded at all would pass above.
            let (_, skips, decodes, single_choice) =
                dispatch_chat_facts_at(&base, Some(2), None, chat_payload_with_n(1, 2)).await;
            assert_eq!(decodes, 1, "an unknown `n` must decode the body");
            assert_eq!(skips, 0);
            assert_eq!(single_choice, Some(true));
        })
        .await;
}

/// The single-choice attribution the spec-decode acceptance contract depends on
/// is derived from the compiled `n` when the decode is skipped.
///
/// `prepared_single_choice` decides whether per-request acceptance is
/// attributable, so a wrong value silently changes an exported metric. Both directions are asserted: an
/// inverted comparison would otherwise pass on the `n = 1` case alone.
#[tokio::test]
async fn a_known_sequence_count_sets_prepared_single_choice() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let base = crate::kernel::test_util::spawn_mock().await;

            let (_, _, decodes, single_choice) =
                dispatch_chat_facts_at(&base, Some(0), Some(1), chat_payload_with_n(1, 0)).await;
            assert_eq!(decodes, 0, "the eager decode must not run");
            assert_eq!(single_choice, Some(true), "n = 1 is single-choice");

            let (_, _, decodes, single_choice) =
                dispatch_chat_facts_at(&base, Some(0), Some(2), chat_payload_with_n(2, 0)).await;
            assert_eq!(decodes, 0, "the eager decode must not run");
            assert_eq!(single_choice, Some(false), "n = 2 is not single-choice");
        })
        .await;
}

/// The field name is unrestricted, so projection can replace a semantic member
/// that composition already counted. Both `n` directions prove the final body is
/// decoded: `n = 1` detects a skipped recompute through the counters and `n = 2`
/// detects the stale multi-choice attribution that would result.
#[tokio::test]
async fn request_id_projection_recomputes_prepared_choice_and_image_facts() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let base = crate::kernel::test_util::spawn_mock().await;
            for authored_choices in [1, 2] {
                let (_, skips, decodes, single_choice) = dispatch_chat_facts_at_with_request_id(
                    &base,
                    Some(0),
                    Some(authored_choices),
                    chat_payload_with_n(authored_choices, 0),
                    Some("n"),
                )
                .await;
                assert_eq!(decodes, 1, "projected n={authored_choices} is re-read");
                assert_eq!(skips, 0);
                assert_eq!(
                    single_choice,
                    Some(true),
                    "a string request ID in n defaults to one choice"
                );
            }

            let (images, skips, decodes, single_choice) = dispatch_chat_facts_at_with_request_id(
                &base,
                Some(2),
                Some(1),
                chat_payload_with_n(1, 2),
                Some("messages"),
            )
            .await;
            assert_eq!(decodes, 1, "projected messages are re-read");
            assert_eq!(skips, 0);
            assert_eq!(
                images, None,
                "no image parts survive the messages overwrite"
            );
            assert_eq!(single_choice, Some(true));
        })
        .await;
}

#[tokio::test]
async fn request_id_projection_preserves_deep_body_facts() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let base = crate::kernel::test_util::spawn_mock().await;
            let mut empty_at_128 = Value::Array(Vec::new());
            for _ in 0..126 {
                empty_at_128 = Value::Array(vec![empty_at_128]);
            }
            let mut deep_at_200 = Value::Object(serde_json::Map::from_iter([(
                "n".to_owned(),
                Value::from(1),
            )]));
            for _ in 0..197 {
                deep_at_200 = Value::Array(vec![deep_at_200]);
            }
            for deep in [empty_at_128, deep_at_200] {
                let mut body = chat_payload_with_n(2, 2);
                body["metadata"] = deep;
                for (field, expected_images, expected_single_choice) in [
                    ("rid", Some(2), Some(false)),
                    ("messages", None, Some(false)),
                ] {
                    let (images, skips, decodes, single_choice) =
                        dispatch_chat_facts_at_with_request_id(
                            &base,
                            Some(2),
                            Some(2),
                            body.clone(),
                            Some(field),
                        )
                        .await;
                    assert_eq!(decodes, 1, "deep projected {field} is re-read");
                    assert_eq!(skips, 0);
                    assert_eq!(images, expected_images, "deep projected {field}");
                    assert_eq!(
                        single_choice, expected_single_choice,
                        "deep projected {field} must not default to one choice"
                    );
                }

                let (images, skips, decodes, single_choice) =
                    dispatch_chat_facts_at_with_request_id(&base, Some(2), Some(2), body, None)
                        .await;
                assert_eq!(images, Some(2));
                assert_eq!(single_choice, Some(false));
                assert_eq!(decodes, 0);
                assert_eq!(skips, 1);
            }
        })
        .await;
}

#[test]
fn endpoint_sse_filter_uses_the_selected_dialect() {
    let tgi = SseMessage::parse(r#"data: {"token":{"text":"hello"}}"#, 10);
    let tgi_endpoint = prepared_streaming("huggingface_generate");
    let tgi_adapter = WorkerPreparedEndpointAdapter(tgi_endpoint.clone());
    assert!(meaningful_endpoint_response(
        &tgi_adapter,
        &decode_sse_response(&tgi).unwrap()
    ));

    let image = SseMessage::parse(r#"data: {"b64_json":"AA=="}"#, 11);
    let image_endpoint = prepared_streaming("image_generation");
    let image_adapter = WorkerPreparedEndpointAdapter(image_endpoint.clone());
    assert!(!meaningful_endpoint_response(
        &image_adapter,
        &decode_sse_response(&image).unwrap()
    ));

    let chat_without_object =
        SseMessage::parse(r#"data: {"choices":[{"delta":{"content":"compat"}}]}"#, 12);
    let chat_endpoint = prepared_streaming("chat");
    let chat_adapter = WorkerPreparedEndpointAdapter(chat_endpoint.clone());
    assert!(meaningful_endpoint_response(
        &chat_adapter,
        &decode_sse_response(&chat_without_object).unwrap()
    ));
}

#[test]
fn usage_aliases_and_second_conversion_are_bounded() {
    let parsed = ParsedResponse {
        perf_ns: 1,
        data: None,
        usage: Some(serde_json::json!({"input_tokens":3,"output_tokens":5})),
        sources: None,
        ..Default::default()
    };
    let mut observed = ObservedUsage::default();
    absorb_usage(&parsed, &mut observed);
    assert_eq!(observed.prompt_tokens, Some(3));
    assert_eq!(observed.completion_tokens, Some(5));

    let parsed = ParsedResponse {
        perf_ns: 2,
        data: None,
        usage: Some(serde_json::json!({
            "input_tokens": 3,
            "cache_read_input_tokens": 7,
            "cache_creation_input_tokens": 2,
            "output_tokens": 5
        })),
        sources: None,
        ..Default::default()
    };
    absorb_usage(&parsed, &mut observed);
    assert_eq!(observed.prompt_tokens, Some(12));
    assert_eq!(observed.prompt_cache_read_tokens, Some(7));
    assert_eq!(observed.prompt_cache_write_tokens, Some(2));

    let parsed = ParsedResponse {
        perf_ns: 3,
        data: None,
        usage: Some(serde_json::json!({
            "prompt_tokens_details": {"audio_tokens": 11},
            "completion_tokens_details": {
                "audio_tokens": 13,
                "accepted_prediction_tokens": 17,
                "rejected_prediction_tokens": 19
            },
            "toolUsePromptTokenCount": 23,
            "prompt_audio_seconds": 2.5
        })),
        sources: None,
        ..Default::default()
    };
    absorb_usage(&parsed, &mut observed);
    assert_eq!(observed.prompt_audio_tokens, Some(11));
    assert_eq!(observed.completion_audio_tokens, Some(13));
    assert_eq!(observed.accepted_prediction_tokens, Some(17));
    assert_eq!(observed.rejected_prediction_tokens, Some(19));
    assert_eq!(observed.tool_use_prompt_tokens, Some(23));
    assert_eq!(observed.prompt_audio_seconds, Some(2.5));
}

#[test]
fn rich_trace_redacts_headers_and_honors_restricted_policy() {
    use aiperf_core::model::exchange::redact::REDACTED_VALUE;

    let record = RequestRecord {
        trace: Some(aiperf_core::model::exchange::measure::TraceData {
            request_send_start_ns: Some(10),
            ..aiperf_core::model::exchange::measure::TraceData::default()
        }),
        request_headers: std::collections::BTreeMap::from([
            ("authorization".to_string(), "sk-secret".to_string()),
            ("x-trace-id".to_string(), "abc".to_string()),
        ]),
        response_headers: std::collections::BTreeMap::from([
            ("x-api-key".to_string(), "secret".to_string()),
            ("content-type".to_string(), "text/event-stream".to_string()),
        ]),
        ..RequestRecord::default()
    };

    let rich = rich_trace(&record, TurnDataPolicy::ordinary()).expect("trace retained");
    let request_headers = rich.request_headers.as_ref().unwrap();
    assert_eq!(request_headers["authorization"], REDACTED_VALUE);
    assert_eq!(request_headers["x-trace-id"], "abc");
    let response_headers = rich.response_headers.as_ref().unwrap();
    assert_eq!(response_headers["x-api-key"], REDACTED_VALUE);
    assert_eq!(response_headers["content-type"], "text/event-stream");
    assert_eq!(rich.trace.request_send_start_ns, Some(10));

    let restricted =
        rich_trace(&record, TurnDataPolicy::restricted_transient()).expect("trace retained");
    assert!(restricted.request_headers.is_none());
    assert!(restricted.response_headers.is_none());
    assert_eq!(restricted.trace.request_send_start_ns, Some(10));

    let bare = RequestRecord::default();
    assert!(rich_trace(&bare, TurnDataPolicy::ordinary()).is_none());
}

/// A finished incomplete generation is distinct from a provider failure.
#[test]
fn responses_failure_detection_rejects_only_explicit_failure_statuses() {
    assert!(
        responses_response_indicates_failure(&serde_json::json!({"status": "failed"})),
        "explicit failed status must be detected"
    );
    for body in [
        serde_json::json!({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}),
        serde_json::json!({"status": "completed"}),
        serde_json::json!({"status": "queued"}),
        serde_json::json!({"status": "in_progress"}),
        serde_json::json!({"id": "resp-1"}),
    ] {
        assert!(
            !responses_response_indicates_failure(&body),
            "non-failure body {body} must not be detected as a failure"
        );
    }
    for event in ["response.failed", "response.error", "error"] {
        assert!(
            responses_response_indicates_failure(&serde_json::json!({"type": event})),
            "stream-end failure event {event:?} must be detected"
        );
    }
    for event_type in ["response.incomplete", "response.completed"] {
        for reason in ["max_output_tokens", "content_filter"] {
            let body = serde_json::json!({"type": event_type, "response": {"id": "resp-capped", "status": "incomplete", "store": true, "incomplete_details": {"reason": reason}}});
            assert!(!responses_response_indicates_failure(&body));
            assert!(responses_stream_finished_event(&body));
            assert_eq!(responses_continuation_response_id(&body, false), None);
            assert_eq!(responses_continuation_response_id(&body, true), None);
        }
    }
    assert!(!responses_stream_finished_event(
        &serde_json::json!({"type": "response.output_text.delta"})
    ));
    assert!(
        !responses_response_indicates_failure(&serde_json::json!({
            "type": "response.completed",
            "response": {"status": "completed"},
        })),
        "a completed terminal event is not a failure"
    );
    assert!(
        responses_response_indicates_failure(&serde_json::json!({
            "type": "response.completed",
            "response": {"status": "failed"},
        })),
        "a completed event carrying an explicit failure status fails closed"
    );
}

/// Hold the response until the test establishes a nonzero logical timestamp.
async fn gated_chat_handler(
    State((received, release)): State<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
) -> AxumResponse {
    received.notify_one();
    release.notified().await;
    let frames: Vec<String> = std::iter::once(
            r#"{"id":"c","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#.to_string(),
        )
        .chain(["alpha", " beta", " gamma", " delta"].into_iter().map(|token| {
            format!(r#"{{"id":"c","choices":[{{"index":0,"delta":{{"content":"{token}"}}}}]}}"#)
        }))
        .chain(std::iter::once(
            r#"{"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}"#
                .to_string(),
        ))
        .chain(std::iter::once("[DONE]".to_string()))
        .collect();
    let stream = futures::stream::unfold(frames.into_iter(), |mut frames| async move {
        let frame = frames.next()?;
        tokio::task::yield_now().await;
        Some((
            Ok::<_, std::convert::Infallible>(Bytes::from(format!("data: {frame}\n\n"))),
            frames,
        ))
    });
    (
        [(header::CONTENT_TYPE, "text/event-stream")],
        axum::body::Body::from_stream(stream),
    )
        .into_response()
}

#[tokio::test]
async fn agent_provider_split_utf8_sse_retains_fields_and_measures_only_deltas() {
    tokio::task::LocalSet::new().run_until(async {
            for (dialect, frames) in [
                ("responses", vec![
                    (1, serde_json::json!({"type":"response.created","response":{"status":"in_progress"}})),
                    (10, serde_json::json!({"type":"response.output_text.delta","text":"hé"})),
                    (15, serde_json::json!({"type":"response.output_text.delta","delta":"llo"})),
                    (20, serde_json::json!({"type":"response.output_text.done","text":"héllo"})),
                    (25, serde_json::json!({"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}})),
                ]),
                ("messages", vec![
                    (1, serde_json::json!({"type":"message_start","message":{"usage":{"input_tokens":3}}})),
                    (10, serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hé"}})),
                    (12, serde_json::json!({"type":"ping"})),
                    (15, serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"llo"}})),
                    (20, serde_json::json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}})),
                    (25, serde_json::json!({"type":"message_stop"})),
                ]),
            ] {
                let wire = frames.iter().map(|(_, value)| format!("event: {}\r\ndata: {value}\r\n\r\n", value["type"].as_str().unwrap())).collect::<String>();
                // Every byte is a separate transport chunk, splitting UTF-8,
                // field prefixes, JSON and CRLF frame delimiters deterministically.
                let stream = futures::stream::iter(wire.as_bytes().iter().map(|byte| Ok(Bytes::copy_from_slice(&[*byte]))).collect::<Vec<Result<Bytes, ErrorDetails>>>());
                let mut messages = Vec::new();
                aiperf_core::transport_http_wire::sse::read_sse(stream, aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(), aiperf_core::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes, |message| messages.push(message)).await.unwrap();
                assert_eq!(messages.len(), frames.len());
                let cap = std::num::NonZeroU32::new(8192).unwrap();
                let mut assembler = ChatToolCallAssembler::for_capture(cap, cap, None, false);
                let mut responses = Vec::new();
                for (mut message, (ns, value)) in messages.into_iter().zip(frames) {
                    message.perf_ns = ns;
                    assert!(message.packets.iter().any(|field| field.name == aiperf_core::model::exchange::measure::SseFieldName::Event));
                    assert_eq!(serde_json::from_str::<Value>(&message.data().unwrap()).unwrap(), value);
                    assembler.push_provider_frame(dialect, &value).unwrap();
                    responses.push(Response::Sse(message));
                }
                let capture = assembler.finish_capture();
                assert!(capture.failure.is_none(), "{capture:?}");
                assert_eq!(capture.message.unwrap().content.as_deref(), Some("héllo"));
                let ingest = replay_server_error_input(prepared_streaming(dialect), RequestRecord {
                    status:Some(200), end_ns:Some(30), responses, ..RequestRecord::started(0)
                }).await;
                assert!(!ingest.errored);
                assert_eq!(ingest.first_token_ns, Some(10));
                // Responses' deduplicated done frame is a zero-token trace
                // emission under the shared contract; usage is not.
                assert_eq!(ingest.gaps_ns, if dialect == "responses" { vec![5, 5] } else { vec![5] });
                assert_eq!(ingest.usage.prompt_tokens, Some(3));
                assert_eq!(ingest.usage.completion_tokens, Some(2));
            }
        }).await;
}

/// The full-corpus regression shape (django__django-11848 /
/// sympy__sympy-23262): a 200 `text/event-stream` Messages response whose
/// frames are all well-formed but whose stream reaches a clean transport
/// end without `content_block_stop`/`message_delta`/`message_stop`. The
/// reader must deliver every received frame (no client framing loss), the
/// capture must finalize `StreamTruncated` — not a capture-envelope or
/// frame-validation failure — and the record diagnostic must name the
/// missing provider terminal event instead of the bounded capture.
#[tokio::test]
async fn messages_clean_eof_before_terminal_is_truncated_not_a_capture_failure() {
    tokio::task::LocalSet::new().run_until(async {
            let terminated = [
                serde_json::json!({"type":"message_start","message":{"usage":{"input_tokens":3,"output_tokens":1}}}),
                serde_json::json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
            ];
            // The final frame carries non-ASCII text and NO trailing
            // delimiter: the reader's end-of-stream flush must still deliver
            // it, so nothing the provider sent is lost by client framing.
            let tail =
                serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"héllo"}});
            let mut wire = terminated
                .iter()
                .map(|value| {
                    format!("event: {}\r\ndata: {value}\r\n\r\n", value["type"].as_str().unwrap())
                })
                .collect::<String>();
            wire.push_str(&format!("event: content_block_delta\r\ndata: {tail}"));
            let frame_count = terminated.len() + 1;
            // Byte-at-a-time chunks split UTF-8, field prefixes, and frame
            // delimiters deterministically across transport reads.
            let stream = futures::stream::iter(wire.as_bytes().iter().map(|byte| Ok(Bytes::copy_from_slice(&[*byte]))).collect::<Vec<Result<Bytes, ErrorDetails>>>());
            let mut messages = Vec::new();
            aiperf_core::transport_http_wire::sse::read_sse(stream, aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(), aiperf_core::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes, |message| messages.push(message)).await.unwrap();
            assert_eq!(
                messages.len(),
                frame_count,
                "every received frame is delivered, including the unterminated tail"
            );
            assert_eq!(
                serde_json::from_str::<Value>(&messages.last().unwrap().data().unwrap()).unwrap(),
                tail
            );
            let cap = std::num::NonZeroU32::new(8192).unwrap();
            let mut assembler = ChatToolCallAssembler::for_capture(cap, cap, None, false);
            assembler.expect_provider_terminal("messages");
            for value in terminated.iter().chain(std::iter::once(&tail)) {
                assembler.push_provider_frame("messages", value).unwrap();
            }
            let capture = assembler.finish_capture();
            assert_eq!(capture.failure, Some(DispatchFailure::StreamTruncated));
            assert!(capture.message.is_none(), "a partial stream is never promoted");
            assert!(capture.canonical_output_observed);
        }).await;
}

/// The same truncation through the full record-plane dispatch (the
/// scripted connection owns its own runtime, so this stays a sync test).
#[test]
fn messages_clean_eof_dispatches_failed_with_faithful_record_error() {
    let frames = vec![
        serde_json::json!({"type":"message_start","message":{"usage":{"input_tokens":3,"output_tokens":1}}}),
        serde_json::json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}),
    ];
    let config = aiperf_core::endpoints::RawEndpointConfig {
        streaming: true,
        ..Default::default()
    };
    let dispatch = capture_fixture(frames, capture_request(64, 65536, 8192), "messages", config)
        .0
        .unwrap();
    assert_eq!(dispatch.outcome.terminal, ReplayTerminalStatus::Failed);
    let capture = dispatch.outcome.chat_capture.clone().unwrap();
    assert_eq!(capture.failure, Some(DispatchFailure::StreamTruncated));
    assert!(capture.canonical_output_observed);
    let error = dispatch
        .record()
        .error
        .as_ref()
        .expect("the truncation is recorded");
    assert!(
        error
            .message
            .contains("provider stream ended before its terminal lifecycle event"),
        "{:?}",
        error.message
    );
    assert!(
        !error.message.contains("bounded canonical capture"),
        "the diagnostic must not blame the capture envelope: {:?}",
        error.message
    );
}

fn case_run_capabilities(case: &Value) -> aiperf_core::model::metrics::capabilities::Capabilities {
    use aiperf_core::model::metrics::capabilities::Capabilities;
    let endpoint: Arc<dyn PreparedEndpoint> = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: case["streaming"].as_bool().unwrap(),
                ..Default::default()
            },
        )
        .unwrap()
        .into();
    let descriptor = endpoint.descriptor();
    let mut caps = Capabilities::empty();
    if case["streaming"].as_bool().unwrap() {
        caps |= Capabilities::STREAMING;
    }
    if descriptor.tokenizes_input || descriptor.requires_raw_token_ids {
        caps |= Capabilities::TOKENIZES_INPUT;
    }
    if descriptor.produces_tokens {
        caps |= Capabilities::OUTPUT_TOKENS | Capabilities::REASONING;
    }
    if descriptor
        .input_modalities
        .contains(&aiperf_core::endpoints::Modality::Audio)
    {
        caps |= Capabilities::AUDIO_INPUT;
    }
    if descriptor
        .input_modalities
        .contains(&aiperf_core::endpoints::Modality::Image)
    {
        caps |= Capabilities::IMAGE_INPUT;
    }
    if descriptor
        .output_modalities
        .contains(&aiperf_core::endpoints::Modality::Video)
    {
        caps |= Capabilities::VIDEO_OUTPUT;
    }
    caps
}

mod agentx_error_component_capture {
    //! Optional sealed capture for the existing always-executed component test.
    include!("../agentx_error_component_capture.rs");
}

fn assert_all_error_csv_metric_presence(
    native: &[u8],
    selected: &[u8],
    completed_requests: u64,
    reference_row: &str,
) {
    // Native retains these totals, but pinned AgentX requires the absent
    // successful-request count. The selected contract alone carries the
    // reference effective-latency row; the Native output never does.
    // Every other CSV byte must stay unchanged.
    let mut expected = std::str::from_utf8(native).unwrap().to_owned();
    assert!(
        !expected.contains("Effective Latency (CO-aware)"),
        "the reference row is selected-only in these error populations"
    );
    let mut selected = std::str::from_utf8(selected).unwrap().to_owned();
    assert_eq!(
        selected.matches(reference_row).count(),
        1,
        "selected reference row: {reference_row:?}"
    );
    selected = selected.replacen(reference_row, "", 1);
    for row in [
        format!("Completed Requests (Success + Error),{completed_requests}.00\r\n"),
        "Request Error Rate (%),100.00\r\n".to_owned(),
    ] {
        assert_eq!(expected.matches(&row).count(), 1, "native row: {row:?}");
        expected = expected.replacen(&row, "", 1);
    }
    assert_eq!(selected, expected);
}

#[tokio::test]
async fn agentx_pinned_error_components_reach_actual_record_and_summary_exports() {
    use aiperf_core::model::report::export_config::ExportConfig;
    use aiperf_results::export::genai_perf::GenaiPerfV1Exporter;
    use aiperf_results::metrics::MetricsAccumulator;
    use aiperf_results::report::model::exporter::Exporter;
    use {
        aiperf_core::model::metrics::ExportContext, aiperf_core::model::metrics::NativeReport,
        aiperf_core::model::metrics::Phase,
    };
    use {
        aiperf_core::model::metrics::captured::CapturedModelOutput,
        aiperf_core::model::metrics::captured::CapturedRecord,
        aiperf_results::records::writers::OutputsWallClock,
        aiperf_results::records::writers::group_record_errors,
        aiperf_results::records::writers::record_json_value,
    };

    tokio::task::LocalSet::new().run_until(async {
            let fixture: Value = serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"), "/tests/transports/fixtures/agentx_error_components.json"
            ))).unwrap();
            assert_eq!(fixture["schema"], "agentx-error-components-v1");
            let cases = fixture["cases"].as_array().unwrap();
            assert_eq!(cases.len(), 14);
            let mut capture = agentx_error_component_capture::Capture::optional(&fixture);
            let wall_clock = capture.as_ref().map_or(OutputsWallClock::Virtual, |capture| capture.wall_clock());
            let config = MetricsConfig { use_server_token_count: true, ..Default::default() };
            let mut case_run_caps = std::collections::BTreeMap::new();
            let mut observed = Vec::new();
            for phase in [Phase::Profiling, Phase::Warmup] {
                for case in cases {
                    let uuid = uuid::Uuid::from_u128(observed.len() as u128 + 1);
                    let ingest = replay_agentx_error_component(case, phase, uuid, capture.as_ref()).await;
                    // Each case replays the endpoint configuration its pinned
                    // input was captured under; the shared populations below
                    // mix streaming and non-streaming cases, so row projection
                    // and summary ingest gate on the case's own run-level
                    // capabilities, never the harness-wide default.
                    let run_caps = case_run_capabilities(case);
                    case_run_caps.insert(case["id"].as_str().unwrap().to_owned(), run_caps);
                    let case_config = MetricsConfig {
                        run_capabilities: run_caps,
                        ..config.clone()
                    };
                    if let Some(success) = case["native_success"].as_bool() {
                        assert_eq!(aiperf_core::model::metrics::outcome::Outcome::of_record(&ingest).is_success(), success, "{}", case["id"]);
                        assert_eq!(ingest.tokens.server_error_input, case["native_error_isl"].as_u64(), "{}", case["id"]);
                    }
                    // Timestamp-only cancellations are observation controls, not
                    // invented promises about producer terminal classification.
                    let captured = CapturedRecord {
                        uuid,
                        x_correlation_id: case["id"].as_str().unwrap().to_owned(),
                        output: CapturedModelOutput::default(), raw: None, ingest: ingest.clone(),
                    };
                    let row = record_json_value(&captured, &case_config, false, &wall_clock).unwrap();
                    if case["native_success"] == false {
                        for tag in ["request_latency", "time_to_first_token", "inter_chunk_latency", "input_sequence_length", "output_sequence_length", "usage_prompt_tokens"] {
                            assert!(row["metrics"].get(tag).is_none(), "{}: {tag}: {row}", case["id"]);
                        }
                        assert_eq!(row["metrics"].get("error_isl").and_then(|metric| metric["value"].as_f64()), case["native_error_isl"].as_f64());
                    }
                    if let Some(capture) = capture.as_mut() {
                        capture.record(case["id"].as_str().unwrap(), phase, uuid, &row, &ingest);
                    }
                    observed.push((phase, case["id"].as_str().unwrap().to_owned(), uuid, ingest.clone()));
                    println!("AGENTX_ERROR_COMPONENT_RECORD {}", serde_json::json!({
                        "case": case["id"], "phase": format!("{phase:?}"),
                        "ingest": ingest, "exported_record": row,
                    }));
                }
            }
            for (name, members) in fixture["populations"].as_object().unwrap() {
                let mut accumulator = MetricsAccumulator::with_config(config.clone());
                let mut phase_reports = Vec::new();
                for (_, id, _, ingest) in &observed {
                    if members.as_array().unwrap().iter().any(|member| member.as_str() == Some(id.as_str())) {
                        // Each independent replay observer assigns local slot zero;
                        // append these fixture records without reusing that slot.
                        accumulator.process_record_unindexed_with_run_capabilities(
                            ingest,
                            case_run_caps[id.as_str()],
                        );
                    }
                }
                for phase in [Phase::Profiling, Phase::Warmup] {
                    let summary = accumulator.export_results(&ExportContext {
                        start_ns: Some(990_000_000), end_ns: Some(1_100_000_000),
                        ..ExportContext::phase(phase)
                    });
                    if let Some(capture) = capture.as_mut() { capture.summary(name, phase, &summary); }
                    let mut report = NativeReport::new(&summary, None);
                    let selected = observed.iter().filter(|(record_phase, id, _, _)| {
                        *record_phase == phase && members.as_array().unwrap().iter().any(|member| member.as_str() == Some(id.as_str()))
                    }).map(|(_, id, uuid, ingest)| CapturedRecord {
                        uuid: *uuid, x_correlation_id: id.clone(),
                        output: CapturedModelOutput::default(), raw: None, ingest: ingest.clone(),
                    }).collect::<Vec<_>>();
                    report.errors = group_record_errors(&selected);
                    let directory = tempfile::tempdir().unwrap();
                    let mut export = ExportConfig::default();
                    export.genai_perf.enabled = true;
                    export.genai_perf.json = true;
                    export.genai_perf.csv = false;
                    GenaiPerfV1Exporter.export(&report, directory.path(), &export).unwrap();
                    let artifact: Value = serde_json::from_slice(&std::fs::read(directory.path().join("profile_export_aiperf.json")).unwrap()).unwrap();
                    match name.as_str() {
                        "success-only" => {
                            assert_eq!(artifact["request_count"]["avg"].as_f64(), Some(2.0));
                            assert!(artifact.get("error_request_count").is_none());
                            assert!(artifact.get("error_isl").is_none());
                            assert!(artifact.get("adj_request_latency").is_none());
                        }
                        "mixed-no-error-input" => {
                            assert_eq!(artifact["request_count"]["avg"].as_f64(), Some(1.0));
                            assert_eq!(artifact["error_request_count"]["avg"].as_f64(), Some(2.0));
                            assert!(artifact.get("error_isl").is_none());
                            assert!(artifact.get("total_error_isl").is_none());
                            assert_eq!(artifact["adj_request_latency"]["count"].as_f64(), Some(3.0));
                            assert!(artifact["adj_request_latency"].as_object().unwrap().contains_key("p99"));
                            assert!(artifact["adj_request_latency"]["p99"].is_null());
                        }
                        "mixed-error-input" | "all-error-input" => {
                            assert_eq!(artifact["error_isl"]["count"].as_f64(), Some(2.0));
                            assert_eq!(artifact["error_isl"]["avg"].as_f64(), Some(2.5));
                            assert_eq!(artifact["error_isl"]["min"].as_f64(), Some(0.0));
                            assert_eq!(artifact["error_isl"]["max"].as_f64(), Some(5.0));
                            assert_eq!(artifact["total_error_isl"]["avg"].as_f64(), Some(5.0));
                            assert_eq!(artifact["error_request_count"]["avg"].as_f64(), Some(if name == "mixed-error-input" { 3.0 } else { 2.0 }));
                            if name == "all-error-input" {
                                assert!(artifact.get("request_count").is_none());
                                assert!(artifact.get("request_latency").is_none());
                            }
                        }
                        "cancellation-validity" => {}
                        other => panic!("unreviewed population {other}"),
                    }
                    println!("AGENTX_ERROR_COMPONENT_SUMMARY {}", serde_json::json!({
                        "population": name, "phase": format!("{phase:?}"), "artifact": artifact,
                        "scope": "actual ingest/accumulator/record/export components, not transport or CLI proof",
                    }));
                    phase_reports.push(report);
                }
                if name == "all-error-input" {
                    let warmup = phase_reports[1].metrics.clone();
                    let report = &mut phase_reports[0];
                    report.warmup_metrics = Some(warmup);
                    let native_directory = tempfile::tempdir().unwrap();
                    let selected_directory = tempfile::tempdir().unwrap();
                    let mut export = ExportConfig::default();
                    export.genai_perf.enabled = true;
                    export.genai_perf.json = true;
                    export.genai_perf.csv = true;
                    GenaiPerfV1Exporter.export(report, native_directory.path(), &export).unwrap();
                    export.genai_perf.envelope.profile_contract = aiperf_core::model::report::profile_contract::ProfileArtifactContract::AgentX1_0_12;
                    GenaiPerfV1Exporter.export(report, selected_directory.path(), &export).unwrap();
                    let read = |directory: &std::path::Path| -> Value {
                        serde_json::from_slice(&std::fs::read(directory.join("profile_export_aiperf.json")).unwrap()).unwrap()
                    };
                    let native = read(native_directory.path());
                    let selected = read(selected_directory.path());
                    assert_all_error_csv_metric_presence(
                        &std::fs::read(native_directory.path().join("profile_export_aiperf.csv")).unwrap(),
                        &std::fs::read(selected_directory.path().join("profile_export_aiperf.csv")).unwrap(),
                        2,
                        "Effective Latency (CO-aware) (ms),25.00,25.00,25.00,50.00,25.00,25.00,25.00,25.00,25.00,25.00,25.00,25.00,25.00,0.00\r\n",
                    );
                    for (native, selected) in [(&native, &selected), (&native["warmup_metrics"], &selected["warmup_metrics"])] {
                        assert_eq!(selected["effective_concurrency"], native["effective_concurrency"]);
                        for (tag, unit) in [
                            ("effective_decode_concurrency", "requests"),
                            ("effective_decode_throughput", "tokens/sec"),
                            ("effective_decode_throughput_per_user", "tokens/sec/user"),
                            ("effective_prefill_concurrency", "requests"),
                            ("effective_prefill_throughput", "tokens/sec"),
                            ("effective_prefill_throughput_per_user", "tokens/sec/user"),
                            ("effective_total_throughput", "tokens/sec"),
                            ("tokens_in_flight", "tokens"),
                            ("active_decode_throughput", "tokens/sec"),
                            ("active_decode_throughput_per_user", "tokens/sec/user"),
                            ("active_prefill_throughput", "tokens/sec"),
                            ("active_prefill_throughput_per_user", "tokens/sec/user"),
                            ("active_total_throughput", "tokens/sec"),
                        ] {
                            assert!(native.get(tag).is_none(), "native {tag}");
                            assert_eq!(selected[tag], serde_json::json!({
                                "unit": unit, "avg": 0.0, "p50": 0.0, "p90": 0.0,
                                "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0, "std": 0.0,
                            }), "selected {tag}");
                        }
                        let keys = selected.as_object().unwrap().keys().collect::<Vec<_>>();
                        let position = |tag: &str| keys.iter().position(|key| key.as_str() == tag).unwrap();
                        assert!(position("effective_concurrency") < position("effective_decode_concurrency"));
                        assert!(position("active_total_throughput") < position("credit_to_start_latency"));
                    }
                    println!("AGENTX_ERROR_COMPONENT_SELECTED_SUMMARY {}", serde_json::json!({
                        "population": name, "artifact": selected,
                        "scope": "actual replay/accumulator/selected JSON and dependency-gated CSV; not live wire parity",
                    }));
                    report.warmup_metrics = None;
                }
                if let Some(capture) = capture.as_mut() {
                    capture.population(name, members, &phase_reports[0], &phase_reports[1]);
                }
            }
            // Reaching this receipt requires all original assertions above;
            // absence of an explicit capture request never skips normal controls.
            if let Some(capture) = capture { capture.finish(); }
        }).await;
}

/// Uses retained oracle record evidence, not a synthesized oracle summary.
/// The parser-inclusive aggregate remains a separately gated live proof.
#[tokio::test]
async fn selected_parser_integer_projection_splits_mixed_native_group_without_changing_native_facts()
 {
    use aiperf_core::model::exchange::measure::error::ResponseErrorObservation;
    use aiperf_core::model::report::export_config::ExportConfig;
    use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
    use aiperf_results::export::genai_perf::GenaiPerfV1Exporter;
    use aiperf_results::metrics::MetricsAccumulator;
    use aiperf_results::report::model::exporter::Exporter;
    use {
        aiperf_core::model::metrics::ExportContext, aiperf_core::model::metrics::NativeReport,
        aiperf_core::model::metrics::Phase,
    };
    use {
        aiperf_core::model::metrics::captured::CapturedModelOutput,
        aiperf_core::model::metrics::captured::CapturedRecord,
        aiperf_results::records::writers::group_record_errors_by_phase,
    };

    tokio::task::LocalSet::new()
            .run_until(async {
                let fixture: Value = serde_json::from_str(include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/transports/fixtures/agentx_error_components.json"
                )))
                .unwrap();
                let oracle: Value = serde_json::from_str(include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/transports/fixtures/agentx_parser_integer_observation.json"
                )))
                .unwrap();
                let case = fixture["cases"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|case| case["id"] == "parser-exception")
                    .unwrap();
                for phase in [Phase::Profiling, Phase::Warmup] {
                    let mut records = Vec::new();
                    for (index, choice) in [
                        serde_json::json!("unobserved"),
                        serde_json::json!(1),
                        serde_json::json!(1),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let mut case = case.clone();
                        let frame = case["frames"][0].as_str().unwrap();
                        let mut body: Value =
                            serde_json::from_str(frame.strip_prefix("data: ").unwrap_or(frame))
                                .unwrap();
                        body["choices"][0] = choice;
                        case["frames"][0] = if case["streaming"] == true {
                            format!("data: {body}")
                        } else {
                            body.to_string()
                        }
                        .into();
                        let mut ingest = replay_agentx_error_component(
                            &case,
                            phase,
                            uuid::Uuid::from_u128(index as u128 + 1),
                            None,
                        )
                        .await;
                        assert!(ingest.errored);
                        assert_eq!(ingest.tokens.server_error_input, None);
                        assert_eq!(
                            ingest.error_details.as_ref().unwrap().response_observation,
                            Some(if index == 0 {
                                ResponseErrorObservation::NoParsedContentResponses
                            } else {
                                ResponseErrorObservation::ChatFirstChoiceInteger
                            })
                        );
                        ingest.phase_index = Some(0);
                        ingest.end_ns += index as i64;
                        records.push(CapturedRecord {
                            uuid: uuid::Uuid::from_u128(index as u128 + 1),
                            x_correlation_id: format!("parser-{index}"),
                            output: CapturedModelOutput::default(),
                            raw: None,
                            ingest,
                        });
                    }
                    let mut accumulator = MetricsAccumulator::default();
                    for record in &records {
                        accumulator.process_record_unindexed(&record.ingest);
                    }
                    let summary = accumulator.export_results(&ExportContext::phase(phase));
                    let mut report = NativeReport::new(&summary, None);
                    report.errors = group_record_errors_by_phase(&records).remove(&0).unwrap();
                    assert_eq!(report.errors.len(), 1);
                    assert_eq!(report.errors[0].count, 3);
                    assert_eq!(report.errors[0].error_type, "InvalidInferenceResultError");
                    let mut unobserved = records.clone();
                    for record in &mut unobserved {
                        record
                            .ingest
                            .error_details
                            .as_mut()
                            .unwrap()
                            .response_observation = None;
                    }
                    let mut native_control = report.clone();
                    native_control.errors = group_record_errors_by_phase(&unobserved)
                        .remove(&0)
                        .unwrap();
                    assert_eq!(
                        serde_json::to_vec(&report).unwrap(),
                        serde_json::to_vec(&native_control).unwrap()
                    );
                    let directory = tempfile::tempdir().unwrap();
                    let control_directory = tempfile::tempdir().unwrap();
                    let mut export = ExportConfig::default();
                    export.genai_perf.enabled = true;
                    export.genai_perf.json = true;
                    export.genai_perf.csv = true;
                    GenaiPerfV1Exporter
                        .export(&report, directory.path(), &export)
                        .unwrap();
                    GenaiPerfV1Exporter
                        .export(&native_control, control_directory.path(), &export)
                        .unwrap();
                    for leaf in ["profile_export_aiperf.json", "profile_export_aiperf.csv"] {
                        assert_eq!(
                            std::fs::read(directory.path().join(leaf)).unwrap(),
                            std::fs::read(control_directory.path().join(leaf)).unwrap()
                        );
                    }
                    let native: Value = serde_json::from_slice(
                        &std::fs::read(directory.path().join("profile_export_aiperf.json"))
                            .unwrap(),
                    )
                    .unwrap();
                    let native_csv =
                        std::fs::read(directory.path().join("profile_export_aiperf.csv")).unwrap();
                    export.genai_perf.envelope.profile_contract =
                        ProfileArtifactContract::AgentX1_0_12;
                    GenaiPerfV1Exporter
                        .export(&report, directory.path(), &export)
                        .unwrap();
                    let selected: Value = serde_json::from_slice(
                        &std::fs::read(directory.path().join("profile_export_aiperf.json"))
                            .unwrap(),
                    )
                    .unwrap();
                    assert_eq!(selected["schema_version"], "1.4");
                    assert_eq!(selected["error_summary"].as_array().unwrap().len(), 2);
                    assert_eq!(selected["error_summary"][0]["count"], 1);
                    assert_eq!(
                        selected["error_summary"][0]["error_details"]["message"],
                        "InvalidInferenceResultError('Invalid inference result: No responses with actual content were received from the server (only usage/metadata, null/empty data, or [DONE] markers)')"
                    );
                    assert!(
                        native["error_summary"][0]["error_details"]["message"]
                            .as_str()
                            .unwrap()
                            .contains("No parsed content responses")
                    );
                    assert_eq!(
                        selected["error_summary"][1],
                        serde_json::json!({
                            "error_details": oracle["exported_record"]["error"], "count": 2
                        })
                    );
                    let provenance = &selected["metadata"]["aiperf_native"];
                    assert_eq!(provenance["error_summary_native"], native["error_summary"]);
                    let mut native_counts =
                        vec![0u64; native["error_summary"].as_array().unwrap().len()];
                    let mut selected_counts =
                        vec![0u64; selected["error_summary"].as_array().unwrap().len()];
                    for entry in provenance["error_summary_derivations"].as_array().unwrap() {
                        let pointer = entry["pointer"].as_str().unwrap();
                        let native_pointer = entry["native_pointer"].as_str().unwrap();
                        let native_index: usize =
                            native_pointer.rsplit('/').next().unwrap().parse().unwrap();
                        let selected_index: usize =
                            pointer.rsplit('/').next().unwrap().parse().unwrap();
                        assert!(selected.pointer(native_pointer).is_some());
                        assert_eq!(
                            selected.pointer(pointer).unwrap()["error_details"],
                            entry["projected"]
                        );
                        native_counts[native_index] += entry["count"].as_u64().unwrap();
                        selected_counts[selected_index] += entry["count"].as_u64().unwrap();
                    }
                    assert_eq!(native_counts, vec![3]);
                    assert_eq!(selected_counts, vec![1, 2]);
                    assert_all_error_csv_metric_presence(
                        &native_csv,
                        &std::fs::read(directory.path().join("profile_export_aiperf.csv")).unwrap(),
                        3,
                        "Effective Latency (CO-aware) (ms),15.00,15.00,15.00,45.00,15.00,15.00,15.00,15.00,15.00,15.00,15.00,15.00,15.00,0.00\r\n",
                    );
                    assert_eq!(selected.get("error_isl"), native.get("error_isl"));
                    assert_eq!(
                        selected.get("total_error_isl"),
                        native.get("total_error_isl")
                    );
                }
            })
            .await;
}

#[tokio::test]
async fn parser_integer_provenance_is_not_synthesized_but_no_content_fallback_is_recorded() {
    use aiperf_core::model::exchange::measure::error::ResponseErrorObservation;

    tokio::task::LocalSet::new().run_until(async {
            for object in [Some("chat.completion"), Some("chat.completion.chunk"), Some("unknown"), None] {
                for choice in [serde_json::json!(1), serde_json::json!("int"), serde_json::json!(false), serde_json::json!([]), Value::Null, serde_json::json!(1.5)] {
                    for streaming in [false, true] {
                        let mut body = serde_json::json!({"choices": [choice], "usage": {"prompt_tokens": 0, "completion_tokens": 7}});
                        if let Some(object) = object { body["object"] = object.into(); }
                        let frame = if streaming { format!("data: {body}") } else { body.to_string() };
                        let case = serde_json::json!({"streaming": streaming, "status": 200, "frames": [frame], "cancelled": false, "error": null});
                        let ingest = replay_agentx_error_component(&case, aiperf_core::model::metrics::Phase::Profiling, uuid::Uuid::from_u128(1), None).await;
                        let observation = ingest.error_details.as_ref().and_then(|error| error.response_observation);
                        let expected = if object.is_some_and(|object| matches!(object, "chat.completion" | "chat.completion.chunk"))
                            && body["choices"][0].is_i64() {
                            ResponseErrorObservation::ChatFirstChoiceInteger
                        } else {
                            ResponseErrorObservation::NoParsedContentResponses
                        };
                        assert_eq!(observation, Some(expected), "{case}");
                        if expected == ResponseErrorObservation::ChatFirstChoiceInteger { assert_eq!(ingest.tokens.server_error_input, None); }
                        if object == Some("unknown") { assert_eq!(ingest.tokens.server_error_input, Some(0)); }
                    }
                }
            }
            for endpoint in ["completions", "responses"] {
                let record = RequestRecord {
                    status: Some(200), end_ns: Some(30),
                    responses: vec![Response::Sse(SseMessage::parse(
                        "data: {\"object\":\"chat.completion.chunk\",\"choices\":[1]}", 10,
                    ))],
                    ..RequestRecord::started(0)
                };
                let ingest = replay_server_error_input(prepared_streaming(endpoint), record).await;
                assert_eq!(
                    ingest.error_details.as_ref().and_then(|error| error.response_observation),
                    Some(ResponseErrorObservation::NoParsedContentResponses)
                );
            }
            let case = serde_json::json!({"streaming": true, "status": 200, "cancelled": false, "error": null,
                "frames": [
                    "data: {\"object\":\"chat.completion.chunk\",\"choices\":[\"unobserved\"]}",
                    "data: {\"object\":\"chat.completion.chunk\",\"choices\":[1]}"
                ]});
            let ingest = replay_agentx_error_component(&case, aiperf_core::model::metrics::Phase::Profiling, uuid::Uuid::from_u128(1), None).await;
            assert_eq!(
                ingest.error_details.as_ref().and_then(|error| error.response_observation),
                Some(ResponseErrorObservation::NoParsedContentResponses)
            );
        }).await;
}

/// Compare the newly captured phase populations, not the older mixed-kind
/// control or a synthesized oracle aggregate. This remains component proof.
#[tokio::test]
async fn selected_parser_inclusive_populations_match_actual_pinned_phase_groups() {
    use aiperf_core::model::report::export_config::ExportConfig;
    use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
    use aiperf_results::export::genai_perf::GenaiPerfV1Exporter;
    use aiperf_results::metrics::MetricsAccumulator;
    use aiperf_results::report::model::exporter::Exporter;
    use sha2::{Digest, Sha256};
    use {
        aiperf_core::model::metrics::ExportContext, aiperf_core::model::metrics::NativeReport,
        aiperf_core::model::metrics::Phase,
    };
    use {
        aiperf_core::model::metrics::captured::CapturedModelOutput,
        aiperf_core::model::metrics::captured::CapturedRecord,
        aiperf_results::records::writers::OutputsWallClock,
        aiperf_results::records::writers::group_record_errors_by_phase,
        aiperf_results::records::writers::record_json_value,
        aiperf_results::records::writers::write_raw_records_jsonl,
    };

    tokio::task::LocalSet::new().run_until(async {
            let provenance: Value = serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"), "/tests/transports/fixtures/agentx_parser_inclusive_7f5/provenance.json"
            ))).unwrap();
            assert_eq!(provenance["oracle_pin"], "e4bb2f835ffedbbe6b76252ea5c93caec68c5faf");
            assert_eq!(provenance["retained_witness"]["files"], 139);
            let read_fixture = |name: &str, bytes: &[u8]| -> Value {
                assert_eq!(bytes.len() as u64, provenance["files"][name]["bytes"].as_u64().unwrap());
                assert_eq!(format!("{:x}", Sha256::digest(bytes)), provenance["files"][name]["sha256"].as_str().unwrap());
                serde_json::from_slice(bytes).unwrap()
            };
            let primitive_bytes = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/transports/fixtures/agentx_error_components.json"));
            assert_eq!(format!("{:x}", Sha256::digest(primitive_bytes)), provenance["source_seal"]["files"]["crates/engine/runtime/tests/fixtures/agentx_error_components.json"].as_str().unwrap());
            let primitives: Value = serde_json::from_slice(primitive_bytes).unwrap();
            type PhasePopulationFixture<'a> = (Phase, &'a str, &'a [u8], &'a str, &'a [u8]);
            let roles: [PhasePopulationFixture<'_>; 2] = [
                (Phase::Profiling, "profiling.summary.json", include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/transports/fixtures/agentx_parser_inclusive_7f5/profiling.summary.json")),
                    "profiling.observation.json", include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/transports/fixtures/agentx_parser_inclusive_7f5/profiling.observation.json"))),
                (Phase::Warmup, "warmup.summary.json", include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/transports/fixtures/agentx_parser_inclusive_7f5/warmup.summary.json")),
                    "warmup.observation.json", include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/transports/fixtures/agentx_parser_inclusive_7f5/warmup.observation.json"))),
            ];
            for (phase, summary_name, summary_bytes, observation_name, observation_bytes) in roles {
                let oracle = read_fixture(summary_name, summary_bytes);
                let observation = read_fixture(observation_name, observation_bytes);
                assert!(observation["phase_index"].is_null());
                assert_eq!(observation["artifact_sha256"], provenance["files"][summary_name]["sha256"]);
                let metrics = MetricsConfig { use_server_token_count: true, ..Default::default() };
                let mut case_run_caps = std::collections::BTreeMap::new();
                let mut records = Vec::new();
                for (index, member) in observation["record_order"].as_array().unwrap().iter().enumerate() {
                    let id = member.as_str().unwrap();
                    let primitive_id = match id {
                        "parser-exception-profiling-repeat-1" | "parser-exception-warmup-repeat-1" | "parser-exception-warmup-repeat-2" => "parser-exception",
                        "parser-exception" | "success-usage" | "usage-only-zero" => id,
                        other => panic!("uncaptured parser population member {other}"),
                    };
                    let mut case = primitives["cases"].as_array().unwrap().iter()
                        .find(|case| case["id"] == primitive_id).unwrap().clone();
                    case["id"] = id.into();
                    // Gate row projection and summary ingest with the primitive
                    // case's own run-level capabilities (its authored streaming
                    // flag survives the id remap), as its retained oracle run
                    // was configured.
                    let run_caps = case_run_capabilities(&case);
                    case_run_caps.insert(id.to_owned(), run_caps);
                    let case_metrics = MetricsConfig {
                        run_capabilities: run_caps,
                        ..metrics.clone()
                    };
                    // Every membership is independently replayed through the real
                    // parser/observer path, never a cloned MetricRecord/ingest.
                    let mut ingest = replay_agentx_error_component(&case, phase, uuid::Uuid::from_u128(index as u128 + 1), None).await;
                    // Native authored-phase grouping needs an index; the oracle
                    // envelope is explicitly unindexed. Only credit-phase group
                    // semantics are compared, not planner/index equivalence.
                    ingest.phase_index = Some(0);
                    ingest.global_dispatch_index = Some(index);
                    if primitive_id == "parser-exception" {
                        assert!(ingest.errored);
                        assert_eq!(ingest.tokens.server_error_input, None);
                    } else if primitive_id == "usage-only-zero" {
                        assert!(ingest.errored);
                        assert_eq!(ingest.tokens.server_error_input, Some(0));
                    } else {
                        assert!(aiperf_core::model::metrics::outcome::Outcome::of_record(&ingest).is_success());
                    }
                    let captured = CapturedRecord {
                        uuid: uuid::Uuid::from_u128(index as u128 + 1),
                        x_correlation_id: id.to_owned(), output: CapturedModelOutput::default(),
                        raw: None, ingest,
                    };
                    let row = record_json_value(&captured, &case_metrics, false, &OutputsWallClock::Virtual).unwrap();
                    if primitive_id == "parser-exception" {
                        assert!(row["metrics"].get("error_isl").is_none());
                    } else if primitive_id == "usage-only-zero" {
                        assert_eq!(row["metrics"]["error_isl"]["value"].as_f64(), Some(0.0));
                    }
                    records.push(captured);
                }
                let mut accumulator = MetricsAccumulator::with_config(metrics);
                for record in &records {
                    accumulator.process_record_unindexed_with_run_capabilities(
                        &record.ingest,
                        case_run_caps[record.x_correlation_id.as_str()],
                    );
                }
                let summary = accumulator.export_results(&ExportContext::phase(phase));
                let mut report = NativeReport::new(&summary, None);
                report.errors = group_record_errors_by_phase(&records).remove(&0).unwrap();
                // Preserve the actual native grouping, whatever it is. The
                // oracle fixture is not permission to force native coalescing.
                let mut native_records = records.clone();
                for record in &mut native_records {
                    if let Some(error) = record.ingest.error_details.as_mut() { error.response_observation = None; }
                }
                let mut control = report.clone();
                control.errors = group_record_errors_by_phase(&native_records).remove(&0).unwrap();
                assert_eq!(serde_json::to_vec(&report).unwrap(), serde_json::to_vec(&control).unwrap());
                let directory = tempfile::tempdir().unwrap();
                let control_directory = tempfile::tempdir().unwrap();
                let mut export = ExportConfig::default();
                export.genai_perf.enabled = true;
                export.genai_perf.json = true;
                export.genai_perf.csv = true;
                GenaiPerfV1Exporter.export(&report, directory.path(), &export).unwrap();
                GenaiPerfV1Exporter.export(&control, control_directory.path(), &export).unwrap();
                // No request/frame payload is fabricated for a raw artifact:
                // these metadata-only captures retain their real absence.
                // The selected directory writes raw rows under the explicit
                // AgentX 1.0.12 projection contract; the native control stays
                // on the default Native contract. These fixtures carry
                // `raw: None` so both projections stay byte-identical here;
                // non-2xx body omission for the selected contract is covered
                // by the records unit test.
                write_raw_records_jsonl(
                    &directory.path().join("raw.jsonl"),
                    &records,
                    ProfileArtifactContract::AgentX1_0_12,
                    &aiperf_results::records::OutputsWallClock::Virtual,
                )
                .unwrap();
                write_raw_records_jsonl(
                    &control_directory.path().join("raw.jsonl"),
                    &native_records,
                    ProfileArtifactContract::Native,
                    &aiperf_results::records::OutputsWallClock::Virtual,
                )
                .unwrap();
                for leaf in ["profile_export_aiperf.json", "profile_export_aiperf.csv", "raw.jsonl"] {
                    assert_eq!(std::fs::read(directory.path().join(leaf)).unwrap(), std::fs::read(control_directory.path().join(leaf)).unwrap());
                }
                let native: Value = serde_json::from_slice(&std::fs::read(directory.path().join("profile_export_aiperf.json")).unwrap()).unwrap();
                export.genai_perf.envelope.profile_contract = ProfileArtifactContract::AgentX1_0_12;
                GenaiPerfV1Exporter.export(&report, directory.path(), &export).unwrap();
                let selected: Value = serde_json::from_slice(&std::fs::read(directory.path().join("profile_export_aiperf.json")).unwrap()).unwrap();
                assert_eq!(selected["error_summary"], oracle["error_summary"]);
                for tag in ["request_count", "error_request_count", "request_error_rate"] {
                    assert_eq!(selected[tag]["avg"].as_f64(), oracle[tag]["avg"].as_f64(), "{summary_name}: {tag}");
                }
                assert_eq!(selected["request_count"]["avg"].as_f64(), observation["successes"].as_f64());
                assert_eq!(selected["error_request_count"]["avg"].as_f64(), observation["errors"].as_f64());
                for tag in ["error_isl", "total_error_isl"] {
                    assert_eq!(selected.get(tag), oracle.get(tag), "{summary_name}: {tag}");
                    assert_eq!(selected.get(tag), native.get(tag));
                }
                let provenance = &selected["metadata"]["aiperf_native"];
                assert_eq!(provenance["error_summary_native"], native["error_summary"]);
                let mut native_counts = vec![0u64; native["error_summary"].as_array().unwrap().len()];
                let mut selected_counts = vec![0u64; selected["error_summary"].as_array().unwrap().len()];
                for entry in provenance["error_summary_derivations"].as_array().unwrap() {
                    let source = entry["native_pointer"].as_str().unwrap();
                    let target = entry["pointer"].as_str().unwrap();
                    let source_index: usize = source.rsplit('/').next().unwrap().parse().unwrap();
                    let target_index: usize = target.rsplit('/').next().unwrap().parse().unwrap();
                    assert_eq!(selected.pointer(source).unwrap(), &native["error_summary"][source_index]);
                    assert_eq!(selected.pointer(target).unwrap()["error_details"], entry["projected"]);
                    native_counts[source_index] += entry["count"].as_u64().unwrap();
                    selected_counts[target_index] += entry["count"].as_u64().unwrap();
                }
                assert_eq!(native_counts, native["error_summary"].as_array().unwrap().iter().map(|group| group["count"].as_u64().unwrap()).collect::<Vec<_>>());
                assert_eq!(selected_counts, selected["error_summary"].as_array().unwrap().iter().map(|group| group["count"].as_u64().unwrap()).collect::<Vec<_>>());
                for leaf in ["profile_export_aiperf.csv", "raw.jsonl"] {
                    let selected_bytes = std::fs::read(directory.path().join(leaf)).unwrap();
                    let control_bytes = std::fs::read(control_directory.path().join(leaf)).unwrap();
                    if leaf != "profile_export_aiperf.csv" {
                        assert_eq!(selected_bytes, control_bytes);
                        continue;
                    }
                    // The selected contract carries exactly one reference
                    // effective-latency row in place of the Native
                    // effective/adjusted pair; every other byte is unchanged.
                    let selected_csv = std::str::from_utf8(&selected_bytes).unwrap();
                    let control_csv = std::str::from_utf8(&control_bytes).unwrap();
                    let reference_row = match phase {
                        Phase::Profiling => "Effective Latency (CO-aware) (ms),17.50,15.00,25.00,70.00,15.00,15.00,15.00,15.00,15.00,17.50,22.00,23.50,24.70,4.33\r\n",
                        Phase::Warmup => "Effective Latency (CO-aware) (ms),17.00,15.00,25.00,85.00,15.00,15.00,15.00,15.00,15.00,15.00,21.00,23.00,24.60,4.00\r\n",
                    };
                    assert_eq!(
                        selected_csv.matches(reference_row).count(),
                        1,
                        "selected reference row: {reference_row:?}"
                    );
                    let normalized_selected = selected_csv.replacen(reference_row, "", 1);
                    let mut normalized_control = control_csv.to_owned();
                    for prefix in ["adj_effective_latency (ms),", "Effective Latency (CO-aware) (ms),"] {
                        let row = normalized_control
                            .split_inclusive("\r\n")
                            .find(|line| line.starts_with(prefix))
                            .unwrap_or_else(|| panic!("native row with prefix {prefix:?}"))
                            .to_owned();
                        normalized_control = normalized_control.replacen(&row, "", 1);
                    }
                    assert_eq!(normalized_selected, normalized_control);
                }
                println!("AGENTX_PARSER_POPULATION_COMPARISON {}", serde_json::json!({
                    "phase": observation["phase"], "record_order": observation["record_order"],
                    "oracle_summary_sha256": format!("{:x}", Sha256::digest(summary_bytes)),
                    "native": native, "selected": selected,
                    "scope": "actual component populations; native authored index0 vs oracle unindexed; not CLI or full-summary equality"
                }));
            }
        }).await;
}

#[tokio::test]
async fn replayed_cancellation_observation_is_independent_of_raw_retention() {
    for raw in [false, true] {
        for observed in [None, Some(0), Some(17), Some(140)] {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            clock.advance_to(140);
            let endpoint: Arc<dyn PreparedEndpoint> =
                aiperf_core::endpoints::EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &EndpointId::new("chat").unwrap(),
                        aiperf_core::endpoints::RawEndpointConfig::default(),
                    )
                    .unwrap()
                    .into();
            let mut table = PreparedEndpointTable::new();
            let reference = PreparedEndpointReference {
                key: table.push(endpoint).unwrap(),
                endpoint_id: EndpointId::new("chat").unwrap(),
            };
            let sink = TransportSink::new(clock.clone(), 17, "http://unused.invalid", "m", false)
                .with_prepared_endpoints(Rc::new(table));
            sink.set_retain_raw_responses(raw);
            let observer = NativeMetricsObserver::new(clock, 17, MetricsConfig::default());
            let uuid = uuid::Uuid::from_u128(3155);
            let mut report = PendingRequestReport::new(
                uuid,
                ReportDemand {
                    ingest: IngestDemand::Consume,
                    raw_exchange: raw,
                    response_capture: false,
                },
                test_control_policy(),
            );
            let context = MeasuredContext {
                credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                arrival_ns: 83,
                input_length: 3,
                requested_output_length: 2,
                metadata: Default::default(),
                report: report.demand,
                control_policy: test_control_policy(),
            };
            aiperf_core::request_execution::measure::begin_measured_request(
                &observer, uuid, &context,
            );
            let mut record = RequestRecord::started(100);
            record.status = Some(200);
            record.end_ns = Some(140);
            record.cancellation_ns = observed;
            let text = r#"{"choices":[{"message":{"content":"answer"}}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;
            record.responses.push(Response::Text(
                aiperf_core::model::exchange::measure::TextResponse {
                    perf_ns: 120,
                    content_type: Some("application/json".into()),
                    body: Bytes::from_static(text.as_bytes()),
                    text: text.into(),
                },
            ));
            let result = sink
                .replay_record(
                    &observer,
                    RecordReplayRequest {
                        uuid,
                        endpoint: &reference,
                        model: "m",
                        request_body: None,
                        request_path: "/fixture",
                        record,
                    },
                    3,
                    &mut report,
                )
                .await
                .unwrap();
            assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(
                report.native_response.as_ref().unwrap().cancellation_ns,
                observed
            );
            let settlement = report.settlement.unwrap();
            sink.finalize_dispatch_report(&mut report, settlement)
                .unwrap();
            aiperf_core::request_execution::measure::freeze_request_report(
                &observer,
                &mut report,
                settlement,
            )
            .unwrap();
            let ready = aiperf_core::request_execution::measure::complete_request_report(
                &observer,
                &mut report,
            )
            .await
            .unwrap();
            assert_eq!(ready.exchange.is_some(), raw);
            if let Some(exchange) = ready.exchange {
                assert_eq!(exchange.record.cancellation_ns, observed);
            }
            let ingest = ready.ingest.unwrap();
            assert_eq!(ingest.cancellation_observed_ns, observed.map(|at| at - 17));
            assert!(!ingest.canceled && !ingest.errored);
            assert!(ingest.error_details.is_none());
            assert_eq!(ingest.end_ns, 123);
            assert!(observer.snapshot_record(uuid, 0).is_none());
            assert!(observer.finish_with_records().records.is_empty());
        }
    }
}

/// Actual endpoint replay must preserve the observation without creating a
/// cancellation error or changing the successful/invalid content population.
#[tokio::test]
async fn agentx_observed_cancellation_reaches_record_metadata() {
    use {
        aiperf_core::model::metrics::captured::CapturedModelOutput,
        aiperf_core::model::metrics::captured::CapturedRecord,
        aiperf_results::records::writers::OutputsWallClock,
        aiperf_results::records::writers::record_json_value,
    };
    let fixture: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/transports/fixtures/agentx_error_components.json"
    )))
    .unwrap();
    tokio::task::LocalSet::new().run_until(async {
            for id in ["cancel-after-content-no-error", "cancel-after-usage-no-error"] {
                let case = fixture["cases"].as_array().unwrap().iter().find(|case| case["id"] == id).unwrap();
                let mut control_case = case.clone();
                control_case["cancelled"] = false.into();
                for phase in [Phase::Profiling, Phase::Warmup] {
                    let ingest = replay_agentx_error_component(
                        case,
                        phase,
                        uuid::Uuid::from_u128(1),
                        None,
                    )
                    .await;
                    let control = replay_agentx_error_component(
                        &control_case,
                        phase,
                        uuid::Uuid::from_u128(2),
                        None,
                    )
                    .await;
                    assert_eq!(ingest.cancellation_observed_ns, Some(1_030_000_011));
                    assert_eq!(control.cancellation_observed_ns, None);
                    assert!(!ingest.canceled);
                    assert_eq!(ingest.canceled, control.canceled);
                    assert_eq!(ingest.errored, control.errored);
                    assert_eq!(ingest.error_details, control.error_details);
                    let success = aiperf_core::model::metrics::outcome::Outcome::of_record(&ingest).is_success();
                    assert_eq!(success, id == "cancel-after-content-no-error");
                    let config = MetricsConfig { use_server_token_count: true, ..Default::default() };
                    let captured = |ingest| CapturedRecord {
                        uuid: uuid::Uuid::from_u128(1), x_correlation_id: id.into(),
                        output: CapturedModelOutput::default(), raw: None, ingest,
                    };
                    let row = record_json_value(&captured(ingest.clone()), &config, false, &OutputsWallClock::Virtual).unwrap();
                    let original = record_json_value(&captured(control.clone()), &config, false, &OutputsWallClock::Virtual).unwrap();
                    assert_eq!(row["metadata"]["was_cancelled"], true);
                    assert_eq!(row["metadata"]["cancellation_time_monotonic_ns"], 1_030_000_011_i64);
                    assert_eq!(row.get("error"), original.get("error"));
                    if success { assert!(row.get("error").is_none()); }
                    assert_eq!(serde_json::to_vec(&row["metrics"]).unwrap(), serde_json::to_vec(&original["metrics"]).unwrap());
                    let summarize = |record: &aiperf_core::model::metrics::ingest::RecordIngest| {
                        let mut accumulator = aiperf_results::metrics::MetricsAccumulator::with_config(config.clone());
                        accumulator.process_record_unindexed(record);
                        serde_json::to_value(accumulator.summarize()).unwrap()["results"].clone()
                    };
                    assert_eq!(summarize(&ingest), summarize(&control));
                    println!("OBSERVED_CANCELLATION_METADATA {}", serde_json::json!({"case":id,"phase":format!("{phase:?}"),"success":success,"row":row}));
                }
            }
        }).await;
}

/// Exact response/end table through the real endpoint replay, observer,
/// record writer and accumulator. These are authored fixture clocks, not
/// timing expectations for the separate real-HTTP CLI control.
#[tokio::test]
async fn agentx_sweep_response_end_table_reaches_actual_record_and_summary() {
    use aiperf_core::model::report::units::Unit;
    use aiperf_results::metrics::MetricsAccumulator;
    use {aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::Phase};
    use {
        aiperf_core::model::metrics::captured::CapturedModelOutput,
        aiperf_core::model::metrics::captured::CapturedRecord,
        aiperf_results::records::writers::OutputsWallClock,
        aiperf_results::records::writers::record_json_value,
    };
    // Keep exact assertions in the owning unit conversion's operation order.
    let display_ms = |value_ns: f64| {
        let value = Unit::Nanosecond
            .convert_value(value_ns, Unit::Millisecond)
            .unwrap();
        assert!(value.is_finite());
        value
    };
    let usage = serde_json::json!({"prompt_tokens":8,"completion_tokens":4,"total_tokens":12});
    let flat = serde_json::json!({"object":"chat.completion","choices":[{"message":{"role":"assistant","content":"X"},"finish_reason":"stop"}],"usage":usage});
    let content = serde_json::json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"X"}}]});
    let usage_frame =
        serde_json::json!({"object":"chat.completion.chunk","choices":[],"usage":usage});
    let cases = [
        (false, vec![flat.to_string()], 1_010_000_003_i64),
        (
            true,
            vec![
                format!("data: {content}\n\n"),
                format!("data: {usage_frame}\n\n"),
                "data: [DONE]\n\n".to_owned(),
            ],
            1_030_000_009_i64,
        ),
    ];
    tokio::task::LocalSet::new().run_until(async {
            for (phase_index, phase) in [Phase::Profiling, Phase::Warmup].into_iter().enumerate() {
                for (index, (streaming, frames, expected_response_end)) in cases.iter().enumerate() {
                    let case = serde_json::json!({"id":format!("sweep-table-{index}"),"streaming":streaming,"status":200,"cancelled":false,"error":null,"frames":frames});
                    let uuid = uuid::Uuid::from_u128((phase_index * cases.len() + index) as u128 + 901);
                    let ingest = replay_agentx_error_component(&case, phase, uuid, None).await;
                    let (start, first, content_end, terminal) = (1_000_000_000, 1_010_000_003, 1_010_000_003, 1_030_000_011);
                    // Existing replay helper owns these exact constants and its
                    // per-frame +10_000_003ns progression. No end is fitted.
                    assert_eq!(ingest.start_ns, start);
                    assert_eq!(ingest.first_token_ns, Some(first));
                    assert_eq!(ingest.last_content_ns, Some(content_end));
                    assert_eq!(ingest.end_ns, terminal);
                    assert_eq!(ingest.last_response_end_ns(), *expected_response_end);
                    assert_eq!(ingest.http.last_response_ns, Some(*expected_response_end - start));
                    assert!(!ingest.errored && !ingest.canceled);
                    let caps = case_run_capabilities(&case);
                    let config = MetricsConfig { use_server_token_count: true, run_capabilities: caps, ..Default::default() };
                    let captured = CapturedRecord { uuid, x_correlation_id: format!("sweep-table-{index}"), output: CapturedModelOutput::default(), raw: None, ingest: ingest.clone() };
                    let row = record_json_value(&captured, &config, false, &OutputsWallClock::Virtual).unwrap();
                    let mut accumulator = MetricsAccumulator::with_config(config);
                    accumulator.process_record_unindexed_with_run_capabilities(&ingest, caps);
                    let summary = serde_json::to_value(accumulator.summarize()).unwrap();
                    let latency_ns = (content_end - start) as f64;
                    let ttft_ns = (first - start) as f64;
                    // The kernel subtracts raw-ns columns before display conversion;
                    // wall duration and sweep endpoints use f64 absolute columns.
                    let wall_ns = terminal as f64 - start as f64;
                    let generation_start_ns = start as f64 + ttft_ns;
                    assert_eq!(row["metrics"]["request_latency"]["value"].as_f64(), Some(display_ms(latency_ns)));
                    if *streaming {
                        assert_eq!(row["metrics"]["decode_duration"]["value"].as_f64(), Some(display_ms(latency_ns - ttft_ns)));
                        assert_eq!(row["metrics"]["full_decode_duration"]["value"].as_f64(), Some(display_ms(wall_ns - ttft_ns)));
                        let expected_max = ((4.0 - 1.0) / (*expected_response_end as f64 - generation_start_ns)) * 1_000_000_000.0;
                        assert_eq!(summary["results"]["active_decode_throughput"]["stats"]["max"].as_f64(), Some(expected_max));
                    } else {
                        assert!(row["metrics"].get("time_to_first_token").is_none());
                        assert!(row["metrics"].get("full_decode_duration").is_none());
                        assert_eq!(summary["results"]["active_decode_throughput"]["stats"]["max"].as_f64(), Some(0.0));
                    }
                    println!("SWEEP_FIXED_TRANSPORT_RESPONSE_END_TABLE {}", serde_json::json!({"uuid":uuid,"phase":format!("{phase:?}"),"streaming":streaming,"start":start,"raw_first":first,"content":content_end,"response_end":expected_response_end,"terminal":terminal,"row":row,"summary":summary}));
                }
            }
        }).await;
}
async fn replay_agentx_error_component(
    case: &Value,
    phase: aiperf_core::model::metrics::Phase,
    uuid: uuid::Uuid,
    capture: Option<&agentx_error_component_capture::Capture>,
) -> aiperf_core::model::metrics::ingest::RecordIngest {
    let endpoint: Arc<dyn PreparedEndpoint> = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: case["streaming"].as_bool().unwrap(),
                ..Default::default()
            },
        )
        .unwrap()
        .into();
    let endpoint_id = EndpointId::new(endpoint.descriptor().id).unwrap();
    let mut endpoints = PreparedEndpointTable::new();
    let reference = PreparedEndpointReference {
        key: endpoints.push(endpoint).unwrap(),
        endpoint_id,
    };
    let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    let sink = TransportSink::new_multi_configured(
        clock.clone(),
        0,
        &["http://127.0.0.1:1".into()],
        "fixture-model",
        crate::transports::http::sink::TransportSinkConfig::default(),
    )
    .unwrap()
    .with_prepared_endpoints(Rc::new(endpoints));
    sink.set_run_origin(0);
    let observer = NativeMetricsObserver::new(
        clock,
        0,
        MetricsConfig {
            use_server_token_count: true,
            ..Default::default()
        },
    );
    let mut record = RequestRecord::started(1_000_000_000);
    record.status = Some(case["status"].as_u64().unwrap() as u16);
    record.end_ns = Some(1_030_000_011);
    record.cancellation_ns = case["cancelled"]
        .as_bool()
        .unwrap()
        .then_some(1_030_000_011);
    record.error = match case["error"].as_str() {
        None => None,
        Some("http") => {
            let body = case
                .get("http_error_body")
                .and_then(Value::as_str)
                .unwrap_or("http");
            Some(
                match capture.and_then(|capture| capture.pinned_transport_reason(case, phase)) {
                    // Capture replay reproduces the transport-observed
                    // status-line reason the live client records
                    // (`http_client.rs` non-2xx override), sourced from the
                    // pinned input — never a guessed or canonical-table string.
                    // Without a capture binding the plain constructor keeps the
                    // native `HttpError` vocabulary the normal tests assert.
                    Some(reason) => ErrorDetails::http_with_reason(500, reason, body),
                    None => ErrorDetails::http(500, body),
                },
            )
        }
        Some("decode") => Some(ErrorDetails::decode("decode")),
        Some("cancelled") => Some(ErrorDetails::cancelled("cancelled")),
        other => panic!("unreviewed error {other:?}"),
    };
    for (index, frame) in case["frames"].as_array().unwrap().iter().enumerate() {
        let text = frame.as_str().unwrap().to_owned();
        let at = 1_000_000_000 + (index as i64 + 1) * 10_000_003;
        record.responses.push(if case["streaming"] == true {
            Response::Sse(SseMessage::parse(&text, at))
        } else {
            Response::Text(aiperf_core::model::exchange::measure::TextResponse {
                perf_ns: at,
                body: Bytes::from(text.clone()),
                text,
                content_type: Some("application/json".into()),
            })
        });
    }
    let credit_phase = match phase {
        aiperf_core::model::metrics::Phase::Warmup => {
            aiperf_core::model::exchange::credit::CreditPhase::Warmup
        }
        aiperf_core::model::metrics::Phase::Profiling => {
            aiperf_core::model::exchange::credit::CreditPhase::Profiling
        }
    };
    let mut metadata = aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
        phase,
        has_credit_timestamp: true,
        // The pinned 068 inputs omit max_tokens (or carry null). The
        // requested_output_length below is a sizing hint, not authored OSL.
        requested_output_tokens_authored: false,
        conversation_id: case.get("id").and_then(Value::as_str).map(str::to_owned),
        ..Default::default()
    };
    metadata.dimensions.model = Some("fixture-model".into());
    let context = MeasuredContext {
        credit_phase,
        arrival_ns: 995_000_001,
        input_length: 3,
        requested_output_length: 2,
        metadata,
        report: ReportDemand {
            ingest: IngestDemand::None,
            raw_exchange: true,
            response_capture: false,
        },
        control_policy: test_control_policy(),
    };
    if let Some(capture) = capture {
        capture.validate_input(case, phase, uuid, &record, &context);
    }
    let replayed = sink
        .replay_test_report(
            &observer,
            RecordReplayRequest {
                uuid,
                endpoint: &reference,
                model: "fixture-model",
                request_body: None,
                request_path: "/fixture",
                record: record.clone(),
            },
            &context,
        )
        .await
        .unwrap();
    assert_eq!(replayed.record().responses, record.responses);
    let ingest = observer.snapshot_record(uuid, 0).unwrap();
    assert_eq!(ingest.error_details, replayed.record().error);
    assert_eq!(ingest.admit_ns, Some(995_000_001));
    assert_eq!(ingest.phase, phase);
    let collection = observer.finish_with_records();
    assert_eq!(collection.records.len(), 1);
    assert_eq!(collection.records[0].1.error_details, ingest.error_details);
    ingest
}

async fn replay_server_error_input(
    endpoint: impl Into<Arc<dyn PreparedEndpoint>>,
    record: RequestRecord,
) -> aiperf_core::model::metrics::ingest::RecordIngest {
    replay_server_error_input_with_body(endpoint, record, None).await
}

async fn replay_server_error_input_with_body(
    endpoint: impl Into<Arc<dyn PreparedEndpoint>>,
    record: RequestRecord,
    request_body: Option<&[u8]>,
) -> aiperf_core::model::metrics::ingest::RecordIngest {
    let endpoint: Arc<dyn PreparedEndpoint> = endpoint.into();
    let endpoint_id = EndpointId::new(endpoint.descriptor().id).unwrap();
    let mut endpoints = PreparedEndpointTable::new();
    let reference = PreparedEndpointReference {
        key: endpoints.push(endpoint).unwrap(),
        endpoint_id,
    };
    let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    let sink = TransportSink::new_multi_configured(
        clock.clone(),
        0,
        &["http://127.0.0.1:1".into()],
        "m",
        crate::transports::http::sink::TransportSinkConfig::default(),
    )
    .unwrap()
    .with_prepared_endpoints(Rc::new(endpoints));
    sink.set_run_origin(0);
    let observer = NativeMetricsObserver::new(
        clock,
        0,
        MetricsConfig {
            use_server_token_count: true,
            ..MetricsConfig::default()
        },
    );
    let uuid = uuid::Uuid::new_v4();
    let context = MeasuredContext {
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        arrival_ns: 0,
        input_length: 3,
        requested_output_length: 2,
        metadata: aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata::default(),
        report: ReportDemand {
            ingest: IngestDemand::None,
            raw_exchange: true,
            response_capture: false,
        },
        control_policy: test_control_policy(),
    };
    let replayed = Box::pin(sink.replay_test_report(
        &observer,
        RecordReplayRequest {
            uuid,
            endpoint: &reference,
            model: "m",
            request_body,
            request_path: "/fixture",
            record: record.clone(),
        },
        &context,
    ))
    .await
    .unwrap();
    assert_eq!(replayed.record().responses, record.responses);
    let ingest = observer.snapshot_record(uuid, 0).unwrap();
    assert_eq!(ingest.error_details, replayed.record().error);
    let collection = observer.finish_with_records();
    assert_eq!(collection.records[0].1.error_details, ingest.error_details);
    ingest
}

#[tokio::test]
async fn ordinary_chat_first_choice_controls_usage_after_typed_fallback() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for prompt_tokens in [0_u64, 5] {
                let valid = serde_json::json!({"index": 0, "delta": {"content": "ok"}});
                for (choices, successful, usage, error_input) in [
                    (
                        vec![valid.clone(), serde_json::json!(1)],
                        true,
                        Some(prompt_tokens),
                        None,
                    ),
                    (vec![serde_json::json!(1), valid], false, None, None),
                    (vec![], false, Some(prompt_tokens), Some(prompt_tokens)),
                ] {
                    let body = serde_json::json!({
                        "object": "chat.completion.chunk", "choices": choices,
                        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 7}
                    });
                    let record = RequestRecord {
                        status: Some(200),
                        end_ns: Some(30),
                        responses: vec![
                            Response::Sse(SseMessage::parse(&format!("data: {body}"), 10)),
                            Response::Sse(SseMessage::parse("data: [DONE]", 20)),
                        ],
                        ..RequestRecord::started(0)
                    };
                    let ingest =
                        replay_server_error_input(prepared_streaming("chat"), record).await;
                    assert_eq!(!ingest.errored && !ingest.canceled, successful, "{body}");
                    assert_eq!(ingest.tokens.client_input, None, "{body}");
                    assert_eq!(ingest.tokens.input, usage, "{body}");
                    assert_eq!(ingest.usage.prompt_tokens, usage, "{body}");
                    assert_eq!(ingest.tokens.server_error_input, error_input, "{body}");
                    assert_eq!(ingest.tokens.output, usage.map(|_| 7), "{body}");
                    assert_eq!(ingest.first_token_ns, successful.then_some(10), "{body}");
                    assert_eq!(ingest.last_content_ns, successful.then_some(10), "{body}");
                }
            }
        })
        .await;
}

#[tokio::test]
async fn server_error_input_distinguishes_content_validation_from_transport_failures() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for endpoint_name in ["chat", "completions"] {
                for prompt_tokens in [0, 5] {
                    let body =
                        serde_json::json!({"choices":[],"usage":{"prompt_tokens":prompt_tokens}});
                    let record = RequestRecord {
                        status: Some(200),
                        end_ns: Some(30),
                        responses: vec![
                            Response::Sse(SseMessage::parse(&format!("data: {body}"), 10)),
                            Response::Sse(SseMessage::parse("data: [DONE]", 20)),
                        ],
                        ..RequestRecord::started(0)
                    };
                    let ingest = replay_server_error_input(
                        prepared_streaming(endpoint_name),
                        record.clone(),
                    )
                    .await;
                    assert!(ingest.errored);
                    assert_eq!(ingest.tokens.server_error_input, Some(prompt_tokens));
                    assert_eq!(ingest.tokens.input, Some(prompt_tokens));
                    assert_eq!(ingest.usage.prompt_tokens, Some(prompt_tokens));
                    assert_eq!(ingest.tokens.client_input, None);
                    for error in [
                        ErrorDetails::other("socket abort"),
                        ErrorDetails::decode("body decode"),
                        ErrorDetails::sse("provider error"),
                        ErrorDetails::cancelled("cancelled"),
                    ] {
                        let mut failed = record.clone();
                        failed.error = Some(error);
                        let ingest =
                            replay_server_error_input(prepared_streaming(endpoint_name), failed)
                                .await;
                        assert!(ingest.errored || ingest.canceled);
                        assert_eq!(ingest.tokens.server_error_input, None);
                        assert_eq!(ingest.tokens.input, Some(prompt_tokens));
                        assert_eq!(ingest.usage.prompt_tokens, Some(prompt_tokens));
                    }
                    let mut refused = record;
                    refused.status = Some(500);
                    refused.error = Some(ErrorDetails::http(500, "refused"));
                    let ingest =
                        replay_server_error_input(prepared_streaming(endpoint_name), refused).await;
                    assert_eq!(ingest.tokens.server_error_input, None);
                    assert_eq!(ingest.usage.prompt_tokens, None);
                }
            }
        })
        .await;
}

#[tokio::test]
async fn server_error_input_excludes_responses_lifecycle_failures() {
    tokio::task::LocalSet::new().run_until(async {
            for (streaming, body, eligible) in [
                (true, serde_json::json!({"type":"response.completed","response":{"status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":0}}}), true),
                (true, serde_json::json!({"object":"response","status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":0}}), false),
                (true, serde_json::json!({"type":"response.completed","response":{"status":"failed","output":[],"usage":{"input_tokens":5,"output_tokens":0}}}), false),
                (false, serde_json::json!({"object":"response","status":"cancelled","output":[],"usage":{"input_tokens":5,"output_tokens":0}}), false),
                (false, serde_json::json!({"object":"response","status":"canceled","output":[],"usage":{"input_tokens":5,"output_tokens":0}}), false),
                (false, serde_json::json!({"object":"response","status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":0}}), true),
            ] {
                let endpoint: Arc<dyn PreparedEndpoint> = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap().prepare(&aiperf_core::registry::registry_id::RegistryId::new("responses").unwrap(),
                aiperf_core::endpoints::RawEndpointConfig { streaming, ..Default::default() },).unwrap().into();
                let text = body.to_string();
                let response = if streaming {
                    Response::Sse(SseMessage::parse(&format!("data: {text}"), 10))
                } else {
                    Response::Text(aiperf_core::model::exchange::measure::TextResponse {
                        perf_ns: 10, body: Bytes::from(text.clone()), text,
                        content_type: Some("application/json".into()),
                    })
                };
                let record = RequestRecord {
                    status: Some(200), end_ns: Some(20), responses: vec![response],
                    ..RequestRecord::started(0)
                };
                let ingest = replay_server_error_input(endpoint, record).await;
                assert!(ingest.errored, "{body}");
                assert_eq!(ingest.tokens.input, Some(5), "retained usage: {body}");
                assert_eq!(ingest.usage.prompt_tokens, Some(5), "{body}");
                assert_eq!(ingest.tokens.server_error_input, eligible.then_some(5), "{body}");
            }
        }).await;
}

#[tokio::test]
async fn server_error_input_http_token_native_content_is_still_successful() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let endpoint: Arc<dyn PreparedEndpoint> =
                aiperf_core::endpoints::EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &aiperf_core::registry::registry_id::RegistryId::new("vllm_generate")
                            .unwrap(),
                        aiperf_core::endpoints::RawEndpointConfig::default(),
                    )
                    .unwrap()
                    .into();
            let text = serde_json::json!({"choices":[{"index":0,"text":"","token_ids":[17,18]}]})
                .to_string();
            let ingest = replay_server_error_input(
                endpoint,
                RequestRecord {
                    status: Some(200),
                    end_ns: Some(20),
                    responses: vec![Response::Text(
                        aiperf_core::model::exchange::measure::TextResponse {
                            perf_ns: 10,
                            body: Bytes::from(text.clone()),
                            text,
                            content_type: Some("application/json".into()),
                        },
                    )],
                    ..RequestRecord::started(0)
                },
            )
            .await;
            assert!(!ingest.errored && !ingest.canceled);
            assert_eq!(ingest.first_token_ns, Some(10));
            assert_eq!(ingest.last_content_ns, Some(10));
            assert_eq!(ingest.tokens.output, Some(2));
            assert_eq!(ingest.tokens.server_error_input, None);
        })
        .await;
}

/// A 2xx audio-transcription body that states no transcript parses to no
/// content, so the record classifies as an error -- not a retained empty
/// success. This pins the record-level half of that contract,
/// which the parse-stage unit tests cannot observe: if a change set
/// content markers from transport arrival for this endpoint, an empty
/// transcript would count as a success again and no parse test would fail.
#[tokio::test]
async fn an_empty_audio_transcript_classifies_as_a_contentless_error() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for text in [r#"{"text":""}"#.to_owned(), String::new()] {
                let endpoint: Arc<dyn PreparedEndpoint> =
                    aiperf_core::endpoints::EndpointRegistry::builtin()
                        .unwrap()
                        .prepare(
                            &aiperf_core::registry::registry_id::RegistryId::new(
                                "audio_transcription",
                            )
                            .unwrap(),
                            aiperf_core::endpoints::RawEndpointConfig::default(),
                        )
                        .unwrap()
                        .into();
                let ingest = replay_server_error_input(
                    endpoint,
                    RequestRecord {
                        status: Some(200),
                        end_ns: Some(20),
                        responses: vec![Response::Text(
                            aiperf_core::model::exchange::measure::TextResponse {
                                perf_ns: 10,
                                body: Bytes::from(text.clone()),
                                text: text.clone(),
                                content_type: Some("application/json".into()),
                            },
                        )],
                        ..RequestRecord::started(0)
                    },
                )
                .await;
                assert!(ingest.errored, "{text:?} is a contentless 2xx failure");
                assert!(!ingest.canceled, "{text:?}");
                assert_eq!(ingest.first_token_ns, None, "{text:?}");
                assert_eq!(ingest.last_content_ns, None, "{text:?}");
                assert!(
                    !aiperf_core::model::metrics::outcome::Outcome::of_record(&ingest).is_success(),
                    "{text:?} must not count as a success"
                );
            }
        })
        .await;
}

#[tokio::test]
async fn server_error_input_never_uses_synthesized_token_native_input() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for use_server_token_count in [false, true] {
                for (request_body, client_input) in [
                    (None, None),
                    (
                        Some(br#"{"token_ids":[11,12,13,14,15]}"#.as_slice()),
                        Some(5),
                    ),
                ] {
                    let endpoint: Arc<dyn PreparedEndpoint> =
                        aiperf_core::endpoints::EndpointRegistry::builtin()
                            .unwrap()
                            .prepare(
                                &aiperf_core::registry::registry_id::RegistryId::new(
                                    "vllm_generate",
                                )
                                .unwrap(),
                                aiperf_core::endpoints::RawEndpointConfig {
                                    use_server_token_count,
                                    ..Default::default()
                                },
                            )
                            .unwrap()
                            .into();
                    let ingest = replay_server_error_input_with_body(
                        endpoint,
                        RequestRecord {
                            status: Some(200),
                            end_ns: Some(20),
                            ..RequestRecord::started(0)
                        },
                        request_body,
                    )
                    .await;
                    // Endpoint client-mode synthesis counts transmitted IDs,
                    // not the helper's input_length=3 hint. The observer stays
                    // in server mode to expose that usage in tokens.input and
                    // test that it never authorizes server-error ISL.
                    let input = if use_server_token_count {
                        None
                    } else {
                        client_input
                    };
                    assert!(ingest.errored);
                    assert_eq!(ingest.tokens.input, input);
                    assert_eq!(ingest.usage.prompt_tokens, input);
                    // Parsed token-native frames (even empty IDs) count as
                    // content, so only an unparsed/no-response failure can
                    // exercise this endpoint's error-input absence.
                    assert_eq!(ingest.tokens.server_error_input, None);
                }
            }
        })
        .await;
}

#[test]
fn diagnostic_http_classification_preserves_token_native_contracts() {
    let token_native = ParsedResponse {
        data: Some(
            aiperf_core::model::exchange::endpoint_models::ResponseData::TokenIds {
                token_ids: vec![7],
            },
        ),
        ..ParsedResponse::default()
    };
    for id in [
        "chat",
        "completions",
        "vllm_generate",
        "sglang_generate",
        "sglang_runtime_v1",
    ] {
        assert_eq!(
            http_content_frame_kind(id, &token_native, FrameKind::TokenEmission),
            FrameKind::TokenEmission
        );
    }
    let data_less_ids = ParsedResponse {
        output_token_ids: Some(vec![7]),
        ..ParsedResponse::default()
    };
    for id in [
        "vllm_grpc_generate",
        "vllm_generate",
        "sglang_generate",
        "sglang_runtime_v1",
    ] {
        assert_eq!(
            http_content_frame_kind(id, &data_less_ids, FrameKind::TokenEmission),
            FrameKind::TokenEmission
        );
    }
}

/// Signed captured frames and an equivalent positive timeline use the
/// same reduction, including the generic content-with-usage branch.
#[tokio::test]
async fn listener_replay_preserves_signed_frame_stamps_in_both_http_paths() {
    const MS: i64 = 1_000_000;
    let local = tokio::task::LocalSet::new();
    local.run_until(async {
            for with_usage in [false, true] {
                let mut equivalent = Vec::new();
                for start_ns in [-7 * MS, 13 * MS] {
                    let (sink, reference) = chat_sink_and_reference("http://127.0.0.1:1");
                    sink.set_run_origin(0);
                    let observer = NativeMetricsObserver::new(
                        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(), 0, MetricsConfig::default(),
                    );
                    let mut record = RequestRecord::started(start_ns);
                    record.status = Some(200);
                    record.end_ns = Some(start_ns + 8 * MS);
                    record.responses.push(Response::Sse(SseMessage::parse(
                        r#"data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}"#,
                        start_ns + 2 * MS,
                    )));
                    for index in 0..4 {
                        let mut body = serde_json::json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"x"}}]});
                        if with_usage {
                            body["usage"] = serde_json::json!({"prompt_tokens":3,"completion_tokens":4,"total_tokens":7});
                        }
                        record.responses.push(Response::Sse(SseMessage::parse(
                            &format!("data: {body}"), start_ns + (index + 3) * MS,
                        )));
                    }
                    record.responses.push(Response::Sse(SseMessage::parse(
                        r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}"#,
                        start_ns + 7 * MS,
                    )));
                    record.responses.push(Response::Sse(SseMessage::parse("data: [DONE]", start_ns + 8 * MS)));
                    let uuid = uuid::Uuid::new_v4();
                    let context = MeasuredContext {
                        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                        arrival_ns: start_ns, input_length: 3, requested_output_length: 4,
                        metadata: aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata::default(),
                        report: ReportDemand { ingest: IngestDemand::None, raw_exchange: true, response_capture: false }, control_policy: test_control_policy(),
                    };
                    let replayed = Box::pin(sink.replay_test_report(&observer, RecordReplayRequest {
                        uuid, endpoint: &reference, model: "m", request_body: None,
                        request_path: "/v1/chat/completions", record: record.clone(),
                    }, &context)).await.expect("signed replay succeeds");
                    assert_eq!(replayed.record().responses, record.responses, "recorded frames stay unchanged");
                    assert_eq!(replayed.record().start_ns, record.start_ns);
                    assert_eq!(replayed.record().end_ns, record.end_ns);
                    let ingest = observer.snapshot_record(uuid, 0).expect("record");
                    assert_eq!(ingest.first_token_ns, Some(start_ns + 3 * MS));
                    assert_eq!(ingest.last_content_ns, Some(start_ns + 6 * MS));
                    assert_eq!(ingest.first_token_ns.unwrap() - ingest.start_ns, 3 * MS);
                    assert_eq!(ingest.latency_ns(), 6 * MS);
                    assert_eq!(ingest.gaps_ns, vec![MS; 3]);
                    assert_eq!(ingest.token_frame_count, 4);
                    assert!(!ingest.errored);
                    equivalent.push((ingest.latency_ns(), ingest.gaps_ns, ingest.tokens, ingest.usage));
                }
                assert_eq!(equivalent[0], equivalent[1], "positive timeline semantics unchanged");
            }
        }).await;
}

/// The executed proof that listener replay is the client plane: a live
/// measured dispatch and the replay of that dispatch's own record run the
/// one reduction (in that order) and yield the same `RecordIngest`
/// timing, token, and terminal facts.
#[tokio::test]
async fn listener_replay_of_a_live_record_reduces_to_the_same_record_ingest() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let received = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(tokio::sync::Notify::new());
            let app = Router::new()
                .route("/v1/chat/completions", post(gated_chat_handler))
                .with_state((received.clone(), release.clone()));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let (sink, reference) =
                chat_sink_and_reference_with_clock(&format!("http://{address}"), clock.clone());
            let origin_ns = 0;
            sink.set_run_origin(origin_ns);
            let live =
                NativeMetricsObserver::new(clock.clone(), origin_ns, MetricsConfig::default());
            let replayed =
                NativeMetricsObserver::new(clock.clone(), origin_ns, MetricsConfig::default());
            let context = MeasuredContext {
                credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                arrival_ns: 0,
                input_length: 3,
                requested_output_length: 8,
                metadata:
                    aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata::default(),
                report: ReportDemand {
                    ingest: IngestDemand::None,
                    raw_exchange: true,
                    response_capture: false,
                },
                control_policy: test_control_policy(),
            };
            REDUCTION_SOURCES.with(|sources| sources.borrow_mut().clear());
            let turn = chat_capture_turn(reference.clone(), "replay", true, ResponseCapture::Auto);
            let uuid = turn.request.uuid;
            // Boxed: the measured dispatch future is too large for the
            // debug-build test thread's stack.
            let on_first_token = |_| {};
            let dispatch =
                Box::pin(sink.measured_test_report(&live, turn, &context, &on_first_token, None));
            tokio::pin!(dispatch);
            let release_response = async {
                received.notified().await;
                clock.advance_to(4_000_000);
                release.notify_one();
            };
            let dispatched = tokio::select! {
                biased;
                _ = &mut dispatch => panic!("held response ended before release"),
                () = release_response => dispatch.await.unwrap(),
            };
            assert_eq!(dispatched.outcome.terminal, ReplayTerminalStatus::Completed);
            assert!(!dispatched.record().responses.is_empty());
            let replay = Box::pin(sink.replay_test_report(
                &replayed,
                RecordReplayRequest {
                    uuid,
                    endpoint: &reference,
                    model: "m",
                    request_body: Some(dispatched.request_payload()),
                    request_path: "/v1/chat/completions",
                    record: dispatched.record().clone(),
                },
                &context,
            ))
            .await
            .unwrap();
            assert_eq!(replay.outcome.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(
                REDUCTION_SOURCES.with(|sources| sources.borrow().clone()),
                vec![RecordSource::ClientPlane, RecordSource::ListenerReplay]
            );

            let live = live.snapshot_record(uuid, 0).expect("live record");
            let replayed = replayed.snapshot_record(uuid, 0).expect("replayed record");
            assert_eq!(replayed.start_ns, live.start_ns);
            assert_eq!(replayed.end_ns, live.end_ns);
            assert_eq!(replayed.last_content_ns, live.last_content_ns);
            assert_eq!(replayed.first_token_ns, live.first_token_ns);
            assert_eq!(replayed.second_token_ns, live.second_token_ns);
            assert_eq!(replayed.first_output_token_ns, live.first_output_token_ns);
            assert_eq!(replayed.last_token_ns, live.last_token_ns);
            assert_eq!(replayed.token_frame_count, live.token_frame_count);
            assert_eq!(replayed.gaps_ns, live.gaps_ns);
            assert_eq!(replayed.tokens, live.tokens);
            assert_eq!(replayed.usage, live.usage);
            assert_eq!(replayed.errored, live.errored);
            assert_eq!(replayed.http.stream_setup_ns, live.http.stream_setup_ns);
            // All live frames share the released timestamp, as coalesced
            // socket reads may do. The signed-stamp replay test separately
            // pins positive gaps; both paths must preserve legitimate zeros.
            assert_eq!(live.token_frame_count, 4);
            assert_eq!(live.start_ns, 0);
            assert_eq!(live.first_token_ns, Some(4_000_000));
            assert_eq!(live.gaps_ns, vec![0; 3]);
        })
        .await;
}

/// A streaming fold must produce exactly the reduction the retained frames do.
///
/// The same chat SSE stream is reduced twice: once from a record that retains
/// every frame, and once from a [`ReduceState`] accumulated frame by frame the
/// way the transport's streaming fold accumulates it. Every metric-bearing
/// output and every observer event must match.
#[test]
fn streaming_fold_matches_the_retained_frame_reduction() {
    use aiperf_core::model::exchange::transport::body_views::WireBody;

    let sink = collect_sink("http://127.0.0.1:1");
    let endpoint = prepared_streaming("chat");
    let adapter = WorkerPreparedEndpointAdapter(endpoint.clone());
    let binding =
        MetadataHttpEndpointBinding::from_prepared(endpoint.as_ref(), &sink.base_urls, "m");

    let mut raw = String::from(
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}",
    );
    for index in 0..8 {
        raw.push_str(&format!(
            "\n\ndata: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"t{index}\"}},\"finish_reason\":null}}]}}"
        ));
    }
    raw.push_str("\n\ndata: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}");
    raw.push_str("\n\ndata: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":8}}");
    raw.push_str("\n\ndata: [DONE]");
    let messages: Vec<SseMessage> = raw
        .split("\n\n")
        .filter(|frame| !frame.is_empty())
        .enumerate()
        .map(|(index, frame)| SseMessage::parse(frame, 10 + index as i64))
        .collect();
    let record = RequestRecord {
        status: Some(200),
        end_ns: Some(1_000),
        responses: messages.iter().cloned().map(Response::Sse).collect(),
        ..RequestRecord::started(0)
    };
    let wire = WireBody::Contiguous(Bytes::from_static(
        b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}",
    ));
    let uuid = uuid::Uuid::from_u128(0x0f01d);

    let retained_observer = TerminalObserver::new();
    let mut no_assembler: Option<ChatToolCallAssembler> = None;
    let retained = sink
        .reduce_test_report(
            RecordReduction {
                projected_json: None,
                uuid,
                input_length: 1,
                sent_body: CanonicalSentBody::Wire(&wire),
                image_count_known: true,
                endpoint: &adapter,
                binding: &binding,
                observer: &retained_observer,
                first_token_released: &Cell::new(false),
                on_first_token: &|_| {},
                data_policy: TurnDataPolicy::ordinary(),
                captures_turn: false,
                asks_for_one_token: false,
                chat_assembler: &mut no_assembler,
                store_requested: false,
                endpoint_metrics: ObservedEndpointMetrics::default(),
                streamed: None,
                request_url: "/v1/chat/completions",
                source: RecordSource::ClientPlane,
            },
            &record,
            &mut test_report(uuid),
        )
        .unwrap();

    // Fold the same frames the transport would otherwise have retained.
    let folded_observer = TerminalObserver::new();
    let mut state = ReduceState::new(false);
    let mut metrics = ObservedEndpointMetrics::default();
    let mut no_assembler: Option<ChatToolCallAssembler> = None;
    let mut projected = None;
    let to_relative = |ns: i64| ns;
    let first_token_released = Cell::new(false);
    {
        let mut ctx = FrameContext {
            endpoint: &adapter,
            binding: &binding,
            endpoint_id: "chat",
            uuid,
            obs: &folded_observer,
            to_relative_ns: &to_relative,
            first_token_released: &first_token_released,
            on_first_token: &|_| {},
            start_ns: 0,
            produces_tokens: true,
            captures_turn: false,
            observes_responses_lifecycle: false,
            captures_spec_decode: true,
            store_requested: false,
            data_policy: TurnDataPolicy::ordinary(),
            secrets: &record.secret_values,
            chat_assembler: &mut no_assembler,
            projected_json: &mut projected,
        };
        for message in &messages {
            absorb_frame(&mut state, &mut metrics, &mut ctx, FrameRef::Sse(message)).unwrap();
        }
    }
    assert_eq!(state.frame_count, messages.len());
    let folded = sink
        .reduce_test_report(
            RecordReduction {
                projected_json: None,
                uuid,
                input_length: 1,
                sent_body: CanonicalSentBody::Wire(&wire),
                image_count_known: true,
                endpoint: &adapter,
                binding: &binding,
                observer: &folded_observer,
                first_token_released: &first_token_released,
                on_first_token: &|_| {},
                data_policy: TurnDataPolicy::ordinary(),
                captures_turn: false,
                asks_for_one_token: false,
                chat_assembler: &mut no_assembler,
                store_requested: false,
                endpoint_metrics: metrics,
                streamed: Some(state),
                request_url: "/v1/chat/completions",
                source: RecordSource::ClientPlane,
            },
            &record,
            &mut test_report(uuid),
        )
        .unwrap();

    assert_eq!(retained.response_text, folded.response_text);
    assert_eq!(retained.model_response, folded.model_response);
    assert_eq!(retained.observed_usage, folded.observed_usage);
    assert_eq!(retained.last_content_ns, folded.last_content_ns);
    assert_eq!(retained.terminal, folded.terminal);
    assert_eq!(
        retained.continuation_response_id,
        folded.continuation_response_id
    );
    assert_eq!(
        retained.chat_capture.is_some(),
        folded.chat_capture.is_some()
    );
    assert_eq!(
        retained.invalid_result_error.is_some(),
        folded.invalid_result_error.is_some()
    );
    assert_eq!(
        retained_observer.tokens.borrow().as_slice(),
        folded_observer.tokens.borrow().as_slice(),
        "token arrival sequence must be identical"
    );
    assert_eq!(
        retained_observer.usages.borrow().as_slice(),
        folded_observer.usages.borrow().as_slice()
    );
    assert_eq!(
        retained_observer.terminals.borrow().as_slice(),
        folded_observer.terminals.borrow().as_slice()
    );
}

/// The live transport must fold a streaming chat stream instead of retaining
/// every frame, and the folded reduction must match the retained one.
#[test]
fn streaming_chat_dispatch_folds_frames_instead_of_retaining_them() {
    let frames = capture_frames(6, false, "org/m");
    let run = |retain_raw: bool| -> (TestCollectedReport, usize) {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let acquisitions = Rc::new(Cell::new(0));
        let output = drive_sim_body(clock.clone(), async {
            let sink = TransportSink::new_multi_configured_with_connections(
                clock.clone(),
                0,
                &["http://duplex.invalid".to_owned()],
                "m",
                Default::default(),
                Rc::new(GoldenChatConnectionManager {
                    clock,
                    frames: Some(frames.clone()),
                    acquisitions: Some(acquisitions.clone()),
                    transport_error: None,
                    plain_json_body: None,
                }),
            )
            .unwrap();
            sink.set_retain_raw_responses(retain_raw);
            let endpoint: Arc<dyn PreparedEndpoint> =
                aiperf_core::endpoints::EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &EndpointId::new("chat").unwrap(),
                        aiperf_core::endpoints::RawEndpointConfig {
                            streaming: true,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                    .into();
            sink.collect_test_report(
                collect_request(None, None),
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
        });
        (output.unwrap(), acquisitions.get())
    };

    let (retained, retained_acquisitions) = run(true);
    let (folded, folded_acquisitions) = run(false);
    assert_eq!(retained_acquisitions, folded_acquisitions);
    assert!(
        !retained.record().responses.is_empty(),
        "raw retention must keep the frames"
    );
    assert!(
        folded.record().responses.is_empty(),
        "the streaming fold must not retain frames"
    );
    assert_eq!(
        folded.record().folded_response_count,
        retained.record().responses.len(),
        "every retained frame must have been folded"
    );
    assert_eq!(folded.outcome.response_text, retained.outcome.response_text);
    assert_eq!(
        folded.outcome.model_response,
        retained.outcome.model_response
    );
    assert_eq!(folded.outcome.prompt_tokens, retained.outcome.prompt_tokens);
    assert_eq!(
        folded.outcome.completion_tokens,
        retained.outcome.completion_tokens
    );
    assert_eq!(
        folded.outcome.last_content_ns,
        retained.outcome.last_content_ns
    );
    assert_eq!(folded.outcome.terminal, retained.outcome.terminal);
}

/// A streaming chat dispatch answered `200 application/json` must still decode
/// that body.
///
/// `stream: true` only asks for SSE. A server may ignore it and return a
/// complete `chat.completion` object, or answer 2xx with a JSON error envelope.
/// That body is retained as `Response::Text` and never reaches the SSE filter,
/// so the fold absorbs no frame; handing the reduction that empty state made it
/// skip its frame loop and left the body undecoded, turning a success into a
/// content parse miss and losing the text, the usage and the server's error.
#[test]
fn streaming_chat_dispatch_decodes_a_plain_json_2xx_body() {
    let body = Bytes::from_static(
        br#"{"id":"plain","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":1}}"#,
    );
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let output = drive_sim_body(clock.clone(), async {
        let sink = TransportSink::new_multi_configured_with_connections(
            clock.clone(),
            0,
            &["http://duplex.invalid".to_owned()],
            "m",
            Default::default(),
            Rc::new(GoldenChatConnectionManager {
                clock,
                frames: None,
                acquisitions: None,
                transport_error: None,
                plain_json_body: Some(body),
            }),
        )
        .unwrap();
        // Raw retention off is the default, and the configuration that folds.
        sink.set_retain_raw_responses(false);
        let endpoint: Arc<dyn PreparedEndpoint> =
            aiperf_core::endpoints::EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &EndpointId::new("chat").unwrap(),
                    aiperf_core::endpoints::RawEndpointConfig {
                        streaming: true,
                        ..Default::default()
                    },
                )
                .unwrap()
                .into();
        sink.collect_test_report(
            collect_request(None, None),
            endpoint.clone(),
            "m",
            EndpointDispatchHooks::new(&SilentObserver, &|_| {}, None, TurnDataPolicy::ordinary()),
        )
        .await
    })
    .unwrap();

    assert_eq!(
        output.record().folded_response_count,
        0,
        "no SSE frame was folded, so the reduction must replay the retained body"
    );
    assert_eq!(output.outcome.response_text, "hello");
    assert_eq!(output.outcome.prompt_tokens, Some(2));
    assert_eq!(output.outcome.completion_tokens, Some(1));
    assert_eq!(output.outcome.terminal, ReplayTerminalStatus::Completed);
}

/// Server observations distinguish a completed empty request from no request.
#[derive(Debug, Default)]
struct RawBodyWireEvidence {
    request_head_received: Cell<bool>,
    declared_length: Cell<Option<u64>>,
    request_body_eos: Cell<bool>,
    request_data_chunks: Cell<usize>,
    request_body_bytes: Cell<usize>,
    response_write_calls: Cell<usize>,
    response_wire: RefCell<Vec<u8>>,
}

/// Record bytes actually accepted by the server's stream, not merely queued by
/// its service. Write-call counts are not HTTP chunked-framing counts.
struct RawBodyServerStream {
    io: tokio::io::DuplexStream,
    evidence: Rc<RawBodyWireEvidence>,
}

impl tokio::io::AsyncRead for RawBodyServerStream {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buffer: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::pin::Pin::new(&mut self.io).poll_read(cx, buffer)
    }
}

impl tokio::io::AsyncWrite for RawBodyServerStream {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buffer: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        let result = std::pin::Pin::new(&mut self.io).poll_write(cx, buffer);
        if let std::task::Poll::Ready(Ok(written)) = &result
            && *written > 0
        {
            let mut wire = self.evidence.response_wire.borrow_mut();
            assert!(wire.len() + written <= 4096, "bounded fixture response");
            wire.extend_from_slice(&buffer[..*written]);
            self.evidence
                .response_write_calls
                .set(self.evidence.response_write_calls.get() + 1);
        }
        result
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::pin::Pin::new(&mut self.io).poll_flush(cx)
    }

    fn poll_shutdown(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::pin::Pin::new(&mut self.io).poll_shutdown(cx)
    }
}

/// Captures the body after the real HTTP client encodes it onto a duplex stream.
/// Count at acquisition entry, not after a successful handshake or request.
#[derive(Default)]
struct RawBodyConnectionManager {
    acquisitions: Cell<usize>,
    captured: Rc<RefCell<Vec<(u64, Bytes)>>>,
    exchanges: RefCell<Vec<Rc<RawBodyWireEvidence>>>,
    /// Multipart fixtures need a complete JSON response instead of chat SSE.
    json_response: bool,
}

#[async_trait::async_trait(?Send)]
impl aiperf_core::transport_http_wire::client::pool::ConnectionManager
    for RawBodyConnectionManager
{
    async fn acquire(
        &self,
        _url: &url::Url,
        _cfg: &aiperf_core::transport_http_wire::config::ClientConfig,
        _clock: Rc<dyn Clock>,
        _reuse: aiperf_core::model::exchange::measure::ConnectionReuseStrategy,
        _correlation_id: Option<&str>,
        _trace: &mut aiperf_core::model::exchange::measure::TraceData,
    ) -> Result<
        aiperf_core::transport_http_wire::client::pool::ConnectionLease,
        aiperf_core::model::exchange::measure::ErrorDetails,
    > {
        use http_body_util::BodyExt;

        self.acquisitions.set(self.acquisitions.get() + 1);
        let (client_io, server_io) = aiperf_core::transport_sdk::dial::DuplexDialer::pair();
        let evidence = Rc::new(RawBodyWireEvidence::default());
        self.exchanges.borrow_mut().push(evidence.clone());
        let server_io = RawBodyServerStream {
            io: server_io,
            evidence: evidence.clone(),
        };
        let captured = self.captured.clone();
        let json_response = self.json_response;
        tokio::task::spawn_local(async move {
            let service = hyper::service::service_fn(
                move |request: hyper::Request<hyper::body::Incoming>| {
                    let captured = captured.clone();
                    let evidence = evidence.clone();
                    async move {
                        // Hyper invokes the service only after parsing a complete head.
                        evidence.request_head_received.set(true);
                        // Hyper may omit Content-Length for an empty body.
                        // A present malformed header must still fail, and the
                        // received-byte comparison below verifies any absent zero.
                        let length = request.headers().get(header::CONTENT_LENGTH).map(|value| {
                            value
                                .to_str()
                                .expect("content-length is ASCII")
                                .parse::<u64>()
                                .expect("content-length is numeric")
                        });
                        evidence.declared_length.set(length);
                        let mut incoming =
                            http_body_util::Limited::new(request.into_body(), 256 * 1024);
                        let mut body = bytes::BytesMut::new();
                        while let Some(frame) = incoming.frame().await {
                            let frame = frame.expect("the bounded wire body is valid");
                            if let Ok(data) = frame.into_data() {
                                evidence
                                    .request_data_chunks
                                    .set(evidence.request_data_chunks.get() + 1);
                                evidence
                                    .request_body_bytes
                                    .set(evidence.request_body_bytes.get() + data.len());
                                body.extend_from_slice(&data);
                            }
                        }
                        // None from frame(), including on a head-framed empty body,
                        // proves body EOS; zero data chunks alone does not.
                        evidence.request_body_eos.set(true);
                        captured
                            .borrow_mut()
                            .push((length.unwrap_or(0), body.freeze()));
                        // Chat fixtures answer in their native SSE dialect;
                        // multipart image edit requires a complete JSON body.
                        let (content_type, body) = if json_response {
                            (
                                "application/json",
                                Bytes::from_static(b"{\"data\":[{\"b64_json\":\"AA==\"}]}"),
                            )
                        } else {
                            (
                                "text/event-stream",
                                Bytes::from_static(b"data: {\"id\":\"raw\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n"),
                            )
                        };
                        let response = hyper::Response::builder()
                            .header(header::CONTENT_TYPE, content_type)
                            .body(http_body_util::Full::new(body))
                            .expect("the fixture response builds");
                        Ok::<_, std::convert::Infallible>(response)
                    }
                },
            );
            hyper::server::conn::http1::Builder::new()
                .serve_connection(hyper_util::rt::TokioIo::new(server_io), service)
                .await
                .expect("the fixture HTTP connection completes");
        });
        let sender = aiperf_core::transport_http_wire::client::connection::handshake_over_stream(
            hyper_util::rt::TokioIo::new(client_io),
            false,
        )
        .await?;
        Ok(aiperf_core::transport_http_wire::client::pool::ConnectionLease::one_shot(sender))
    }

    fn release_session(&self, _correlation_id: &str) {}
}

fn raw_body_sink_and_reference(
    clock: Rc<dyn Clock>,
    connections: Rc<RawBodyConnectionManager>,
) -> (TransportSink, PreparedEndpointReference) {
    let mut endpoints = PreparedEndpointTable::new();
    let key = endpoints
        .push(prepared_streaming("chat"))
        .expect("chat endpoint is prepared");
    let sink = TransportSink::new_multi_configured_with_connections(
        clock,
        0,
        &["http://duplex.invalid".to_string()],
        "m",
        fixture_sink_config(),
        connections,
    )
    .expect("the injected HTTP sink builds")
    .with_prepared_endpoints(Rc::new(endpoints));
    (
        sink,
        PreparedEndpointReference {
            key,
            endpoint_id: EndpointId::new("chat").expect("chat endpoint id"),
        },
    )
}

/// Exercise the public PreparedTurn dispatch seam, not only HTTP body lowering.
#[test]
fn prepared_raw_body_reaches_http_wire_byte_for_byte() {
    use aiperf_core::segment_store::body_plan::RequestBody;

    let mut large = Vec::new();
    for index in 0..20_000_u32 {
        large.extend_from_slice(&index.to_le_bytes());
        large.extend_from_slice("é多".as_bytes());
    }
    large.extend_from_slice(b"\xff\x00tail");
    let bodies = [
        Bytes::from_static(b" \r\n{\"z\":1, \"a\":\"\\u00e9\", \"z\":2}\t\r\n"),
        Bytes::from_static(b"\x00\xff\xfe not-json \x80 \x7f tail\r\n"),
        Bytes::from(large),
        // Empty content is authored content, not absence.
        Bytes::new(),
    ];
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(clock.clone(), async {
        let connections = Rc::new(RawBodyConnectionManager::default());
        let (sink, endpoint) = raw_body_sink_and_reference(clock, connections.clone());
        for (index, body) in bodies.iter().enumerate() {
            let mut turn =
                chat_capture_turn(endpoint.clone(), "raw-body", true, ResponseCapture::Auto);
            turn.request.uuid = uuid::Uuid::from_u128(index as u128 + 1);
            turn.request.prompt_text = None;
            turn.request.body = Some(RequestBody::wire(body.clone()));
            let mut report = test_report(turn.request.uuid);
            let result = sink
                .dispatch_collect_streaming(turn, &SilentObserver, &|_| {}, None, &mut report)
                .await
                .expect("raw content dispatches");
            let ReportPayload::Captured(exchange) = report.exchange() else {
                panic!("raw exchange must be captured: {:?}", result.outcome);
            };
            assert_eq!(
                result.outcome.terminal,
                ReplayTerminalStatus::Completed,
                "raw body case {index}: outcome={:?}, transport error={:?}",
                result.outcome,
                exchange.record.error
            );
            assert_eq!(exchange.request_payload, *body);
            assert_eq!(
                exchange
                    .record
                    .trace
                    .as_ref()
                    .expect("the raw exchange retains its transport trace")
                    .request_bytes_total,
                body.len() as u64
            );
            let evidence = connections.exchanges.borrow()[index].clone();
            assert!(
                evidence.request_head_received.get(),
                "complete request head"
            );
            assert!(evidence.request_body_eos.get(), "request body reached EOS");
            assert_eq!(evidence.request_body_bytes.get(), body.len());
            if body.is_empty() {
                assert_eq!(evidence.request_data_chunks.get(), 0);
            }
            assert!(evidence.response_write_calls.get() > 0);
            let response = evidence.response_wire.borrow();
            assert!(response.starts_with(b"HTTP/1.1 200"));
            assert!(response.windows(4).any(|bytes| bytes == b"\r\n\r\n"));
            assert!(
                response
                    .windows(b"data: [DONE]".len())
                    .any(|bytes| bytes == b"data: [DONE]"),
                "the fixture actually wrote its complete SSE response"
            );
            assert_eq!(result.outcome.response_text, "ok");
            eprintln!(
                "raw body case {index}: head={} declared_length={:?} body_eos={} request_data_chunks={} request_body_bytes={} response_write_calls={} response_wire_bytes={} terminal={:?}",
                evidence.request_head_received.get(),
                evidence.declared_length.get(),
                evidence.request_body_eos.get(),
                evidence.request_data_chunks.get(),
                evidence.request_body_bytes.get(),
                evidence.response_write_calls.get(),
                response.len(),
                result.outcome.terminal,
            );
        }
        assert_eq!(connections.acquisitions.get(), bodies.len());
        let captured = connections.captured.borrow();
        assert_eq!(captured.len(), bodies.len());
        for ((length, received), expected) in captured.iter().zip(&bodies) {
            assert_eq!(*length, expected.len() as u64);
            assert_eq!(
                received, expected,
                "the server received the exact authored bytes"
            );
        }
    });
}

#[tokio::test(flavor = "current_thread")]
async fn request_id_depth_failure_preserves_raw_body_and_prepares_input_counts() {
    use aiperf_core::segment_store::body_plan::RequestBody;

    let local = tokio::task::LocalSet::new();
    local.run_until(async {
        let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
        let connections = Rc::new(RawBodyConnectionManager::default());
        let (mut sink, endpoint) = raw_body_sink_and_reference(clock, connections.clone());
        sink.request_id_field = Some("rid");
        let sink = sink.with_optional_token_accounting(Some(
            crate::kernel::test_util::off_reactor_input_accounting(),
        ));
        let deep_parameters = format!(
            "{{\"outer\":{}{{\"n\":1}}{}}}",
            "[".repeat(253),
            "]".repeat(253),
        );
        let plain_body = Bytes::from(format!(
            "{{\"outer\":{}{{\"n\":1}}{},\"messages\":[{{\"role\":\"user\",\"content\":\"hello\"}}]}}",
            "[".repeat(253),
            "]".repeat(253),
        ));
        let tool_body = Bytes::from(
            String::from(
                r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"deep","arguments":"hello"},"metadata":"#,
            ) + &deep_parameters
                + r#"}]}],"tools":[{"function":{"name":"deep","parameters":"#
                + &deep_parameters
                + r#"}}]}"#,
        );
        for (body, expected_tokens) in [(plain_body, 5), (tool_body, 15)] {
            let mut turn = chat_capture_turn(endpoint.clone(), "too-deep", true, ResponseCapture::Auto);
            turn.request.prompt_text = None;
            turn.request.body = Some(RequestBody::wire(body.clone()));
            let observer = TerminalObserver::new();
            let mut report = test_report(turn.request.uuid);
            let error = Box::pin(
                sink.dispatch_collect_streaming(turn, &observer, &|_| {}, None, &mut report),
            )
            .await
            .expect_err("the oracle's dump-depth limit rejects before send");
            assert!(error.to_string().contains("254-level"), "{error}");
            assert_eq!(
                connections.acquisitions.get(),
                0,
                "depth rejection precedes connection acquisition"
            );
            assert_eq!(
                report
                    .settlement
                    .as_ref()
                    .map(|settlement| settlement.terminal),
                Some(ReplayTerminalStatus::Failed)
            );
            let ReportPayload::Captured(exchange) = report.exchange() else {
                panic!("failed projection retains its attempted exchange");
            };
            assert_eq!(exchange.request_payload, body);
            emit_test_report(&observer, &mut report).await;
            assert_eq!(
                *observer.input_tokens.borrow(),
                vec![Some(expected_tokens)],
                "the pre-projection body is tokenized without deep caller-side work"
            );
        }
    })
    .await;
}

#[test]
fn request_id_field_covers_formatted_preencoded_and_planned_bodies() {
    use aiperf_core::segment_store::body_plan::{BodyPlan, RequestBody};

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(clock.clone(), async {
        let connections = Rc::new(RawBodyConnectionManager::default());
        let (mut sink, endpoint) = raw_body_sink_and_reference(clock, connections.clone());
        sink.request_id_field = Some("rid");
        let shared =
            Bytes::from_static(br#"{ "rid" : "stale", "model" : "m", "n" : 2, "ratio" : 1e20 }"#);
        let plan = BodyPlan::from_object(
            serde_json::json!({"model":"m","messages":[]})
                .as_object()
                .expect("fixture object"),
        )
        .expect("fixture plan");
        let planned = RequestBody::planned(std::sync::Arc::new(plan)).expect("store-free plan");
        let bodies = [
            None,
            Some(RequestBody::wire(shared.clone())),
            Some(planned),
            Some(RequestBody::wire(shared.clone())),
        ];
        let mut expected_ids = Vec::new();
        for (index, body) in bodies.into_iter().enumerate() {
            let mut turn = chat_capture_turn(
                endpoint.clone(),
                "request-id-body",
                true,
                ResponseCapture::Auto,
            );
            turn.request.uuid = uuid::Uuid::from_u128(index as u128 + 501);
            turn.request.body = body;
            let request_id = turn.request.uuid.to_string();
            expected_ids.push(request_id.clone());
            let mut report = test_report(turn.request.uuid);
            let result = Box::pin(sink.dispatch_collect_streaming(
                turn,
                &SilentObserver,
                &|_| {},
                None,
                &mut report,
            ))
            .await
            .expect("request-ID body dispatches");
            assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(
                report.prepared_single_choice(),
                Some(!matches!(index, 1 | 3)),
                "choice accounting is recomputed from the projected body"
            );
            let ReportPayload::Captured(exchange) = report.exchange() else {
                panic!("request-ID exchange must be captured");
            };
            let received = &connections.captured.borrow()[index].1;
            assert_eq!(
                received, &exchange.request_payload,
                "raw export equals wire"
            );
            let payload: Value = serde_json::from_slice(received).expect("injected JSON object");
            assert_eq!(payload["rid"], request_id, "body ID equals exported UUID");
        }
        assert_eq!(
            shared,
            Bytes::from_static(br#"{ "rid" : "stale", "model" : "m", "n" : 2, "ratio" : 1e20 }"#,)
        );
        let first_replay: Value =
            serde_json::from_slice(&connections.captured.borrow()[1].1).expect("first replay body");
        assert_eq!(first_replay["n"], 2, "choice count is read after injection");
        assert_eq!(first_replay["rid"], expected_ids[1]);
        assert!(
            connections.captured.borrow()[1]
                .1
                .windows(b"1e+20".len())
                .any(|window| window == b"1e+20")
        );
        let second_replay: Value = serde_json::from_slice(&connections.captured.borrow()[3].1)
            .expect("second replay body");
        assert_eq!(second_replay["rid"], expected_ids[3]);
        assert_ne!(first_replay["rid"], second_replay["rid"]);
    });
}

#[test]
fn request_id_field_leaves_enabled_multipart_dispatch_unchanged() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::request_id_field_leaves_enabled_multipart_dispatch_unchanged"
        ),
        &[],
    ) {
        return;
    }
    use aiperf_core::segment_store::body_plan::RequestBody;

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(clock.clone(), async {
        let connections = Rc::new(RawBodyConnectionManager {
            json_response: true,
            ..RawBodyConnectionManager::default()
        });
        let mut endpoints = PreparedEndpointTable::new();
        let registry =
            aiperf_core::endpoints::EndpointRegistry::builtin().expect("builtin registry");
        let key = endpoints
            .push(
                registry
                    .prepare(
                        &aiperf_core::registry::registry_id::RegistryId::new("image_edit")
                            .expect("image edit id"),
                        aiperf_core::endpoints::RawEndpointConfig::default(),
                    )
                    .expect("image edit is prepared"),
            )
            .expect("first multipart binding");
        endpoints
            .push(
                registry
                    .prepare(
                        &aiperf_core::registry::registry_id::RegistryId::new("image_edit")
                            .expect("image edit id"),
                        aiperf_core::endpoints::RawEndpointConfig::default(),
                    )
                    .expect("second image edit is prepared"),
            )
            .expect("second multipart binding");
        let mut sink = TransportSink::new_multi_configured_with_connections(
            clock,
            0,
            &["http://duplex.invalid".to_string()],
            "m",
            fixture_sink_config(),
            connections.clone(),
        )
        .expect("the injected HTTP sink builds");
        sink.request_id_field = Some("rid");
        let (sink, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            sink.with_prepared_endpoints(Rc::new(endpoints))
        });
        assert_eq!(
            logs.matches("AIPERF_ENDPOINT_REQUEST_ID_FIELD is ignored")
                .count(),
            1,
            "two multipart bindings warn once per worker: {logs}"
        );
        let endpoint = PreparedEndpointReference {
            key,
            endpoint_id: EndpointId::new("image_edit").expect("image edit endpoint id"),
        };
        let body = Bytes::from_static(
            br#"{"prompt":"edit","image":{"b64_data":"aGVsbG8=","filename":"in.txt","content_type":"text/plain"}}"#,
        );
        let mut turn = chat_capture_turn(endpoint, "multipart", true, ResponseCapture::Auto);
        turn.request.uuid = uuid::Uuid::from_u128(777);
        turn.request.streaming = false;
        turn.request.prompt_text = None;
        turn.request.body = Some(RequestBody::wire(body.clone()));
        let request_id = turn.request.uuid.to_string();
        let mut report = test_report(turn.request.uuid);
        let result = Box::pin(sink.dispatch_collect_streaming(
            turn,
            &SilentObserver,
            &|_| {},
            None,
            &mut report,
        ))
        .await
        .expect("multipart dispatch succeeds");
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
        assert!(
            result.outcome.last_content_ns.is_some(),
            "the complete image response is parsed"
        );
        let ReportPayload::Captured(exchange) = report.exchange() else {
            panic!("multipart exchange must be captured");
        };
        assert_eq!(
            exchange.request_payload, body,
            "the retained logical JSON is not projected"
        );
        let captured = connections.captured.borrow();
        let wire = String::from_utf8_lossy(&captured[0].1);
        assert!(wire.contains("name=\"prompt\"") && wire.contains("edit"));
        assert!(wire.contains("name=\"image\"") && wire.contains("hello"));
        assert!(
            !wire.contains("name=\"rid\"") && !wire.contains(&request_id),
            "multipart fields and the per-request ID stay unprojected: {wire}"
        );
    });
}

#[test]
fn prepared_absent_content_is_refused_before_connection_acquisition() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(clock.clone(), async {
        let connections = Rc::new(RawBodyConnectionManager::default());
        let (sink, endpoint) = raw_body_sink_and_reference(clock, connections.clone());
        let mut turn = chat_capture_turn(endpoint.clone(), "absent", true, ResponseCapture::Auto);
        turn.request.uuid = uuid::Uuid::from_u128(100);
        turn.request.prompt_text = None;
        turn.request.body = None;
        let mut report = test_report(turn.request.uuid);
        let result = sink
            .dispatch_collect_streaming(turn, &SilentObserver, &|_| {}, None, &mut report)
            .await;
        assert_eq!(
            connections.acquisitions.get(),
            0,
            "absence must not attempt a connection"
        );
        assert!(connections.captured.borrow().is_empty());
        assert!(connections.exchanges.borrow().is_empty());
        assert_eq!(
            result
                .expect_err("authored absence is not an empty prompt")
                .to_string(),
            "HTTP endpoint \"chat\" cannot dispatch absent request content"
        );
        assert!(matches!(report.exchange(), ReportPayload::Unresolved));
        assert_eq!(
            report.settlement.as_ref().unwrap().terminal,
            ReplayTerminalStatus::Failed
        );

        // Positive control: the same manager must count an acquisition for an
        // explicitly authored empty synthetic prompt, which remains supported.
        let mut turn = chat_capture_turn(endpoint, "empty-prompt", true, ResponseCapture::Auto);
        turn.request.uuid = uuid::Uuid::from_u128(101);
        turn.request.prompt_text = Some(String::new());
        let mut report = test_report(turn.request.uuid);
        let result = sink
            .dispatch_collect_streaming(turn, &SilentObserver, &|_| {}, None, &mut report)
            .await
            .expect("an explicitly empty prompt dispatches");
        let ReportPayload::Captured(exchange) = report.exchange() else {
            panic!(
                "empty-prompt exchange must be captured: {:?}",
                result.outcome
            );
        };
        assert_eq!(
            result.outcome.terminal,
            ReplayTerminalStatus::Completed,
            "empty-prompt positive control: outcome={:?}, transport error={:?}",
            result.outcome,
            exchange.record.error
        );
        assert_eq!(connections.acquisitions.get(), 1);
        let captured = connections.captured.borrow();
        assert_eq!(captured.len(), 1);
        let payload: Value = serde_json::from_slice(&captured[0].1).expect("synthetic JSON body");
        assert_eq!(payload["messages"][0]["content"], "");
    });
}
