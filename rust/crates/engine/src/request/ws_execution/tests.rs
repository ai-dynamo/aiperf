// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

#[tokio::test(flavor = "current_thread")]
async fn fallback_deadline_retains_settled_payload() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let metrics = aiperf_results::metrics::observer::NativeMetricsObserver::new(
        clock.clone(),
        0,
        aiperf_core::model::metrics::MetricsConfig::default(),
    );
    let uuid = uuid::Uuid::from_u128(2913);
    metrics.on_arrival(uuid, 0, 1, 1);
    let (release, wait) = tokio::sync::oneshot::channel();
    let dispatch = async {
        metrics.on_response_settled(uuid);
        wait.await.unwrap();
        metrics.on_terminal(uuid, ReplayTerminalStatus::Completed);
        Ok("genuine payload")
    };
    let retained = retain_fallback_accounting(dispatch, uuid, &metrics, clock.clone(), Some(10));
    tokio::pin!(retained);
    futures::future::poll_fn(|cx| {
        assert!(std::future::Future::poll(retained.as_mut(), cx).is_pending());
        std::task::Poll::Ready(())
    })
    .await;
    clock.advance_to(10);
    futures::future::poll_fn(|cx| {
        assert!(std::future::Future::poll(retained.as_mut(), cx).is_pending());
        std::task::Poll::Ready(())
    })
    .await;
    release.send(()).unwrap();
    assert_eq!(retained.await.unwrap(), "genuine payload");
    assert!(!metrics.snapshot_record(uuid, 0).unwrap().canceled);
}

use super::*;

use bytes::Bytes;
use {
    aiperf_core::request_execution::dispatch::IngestDemand,
    aiperf_core::request_execution::dispatch::OperationControlPolicy,
    aiperf_core::request_execution::dispatch::ReportDemand,
};

struct TestDispatch {
    execution: DispatchResult,
    report: PendingRequestReport,
}
impl std::fmt::Debug for TestDispatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.execution.fmt(f)
    }
}
impl TestDispatch {
    fn exchange(&self) -> &RawRequestExchange {
        match self.report.exchange() {
            ReportPayload::Captured(exchange) => exchange,
            state => panic!("expected captured test exchange, got {state:?}"),
        }
    }
}
impl std::ops::Deref for TestDispatch {
    type Target = DispatchResult;
    fn deref(&self) -> &Self::Target {
        &self.execution
    }
}

fn pending_report(uuid: uuid::Uuid, capture_raw: bool) -> PendingRequestReport {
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
    report.begin_response_capture().unwrap();
    report
}

#[tokio::test]
async fn ws_capture_cancellation_observation_survives_genuine_report_completion() {
    use aiperf_core::model::metrics::MetricsConfig;
    use aiperf_core::request_execution::dispatch::MeasuredContext;
    use aiperf_results::metrics::observer::NativeMetricsObserver;
    for raw in [false, true] {
        for observed in [None, Some(0), Some(17), Some(140)] {
            for terminal in [
                ReplayTerminalStatus::Completed,
                ReplayTerminalStatus::Canceled,
            ] {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                clock.advance_to(140);
                let observer = NativeMetricsObserver::new(clock, 17, MetricsConfig::default());
                let uuid = uuid::Uuid::from_u128(3155);
                let mut report = pending_report(uuid, raw);
                report.demand.ingest = IngestDemand::Consume;
                report.demand.response_capture = false;
                let context = MeasuredContext {
                    credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    arrival_ns: 83,
                    input_length: 0,
                    requested_output_length: 0,
                    metadata: Default::default(),
                    report: report.demand,
                    control_policy: OperationControlPolicy {
                        context_overflow_substrings: Arc::from([]),
                        classify_context_overflow:
                            aiperf_workloads::agentx::scenario::is_context_overflow_response,
                    },
                };
                aiperf_core::request_execution::measure::begin_measured_request(
                    &observer, uuid, &context,
                );
                observer.on_admit(uuid, 83, 0);
                if terminal == ReplayTerminalStatus::Completed {
                    observer.on_token(uuid, 103);
                }
                let mut record = RequestRecord::started(100);
                record.end_ns = Some(140);
                record.cancellation_ns = observed;
                if terminal == ReplayTerminalStatus::Canceled {
                    record.error = Some(ErrorDetails::cancelled("fixture cancellation"));
                }
                let error = record.error.clone();
                report.error_details = error.clone();
                report.freeze_control(error.as_ref()).unwrap();
                if raw {
                    report
                        .capture_exchange(RawRequestExchange {
                            request_payload: Bytes::new(),
                            record: RequestRecord::started(100),
                        })
                        .unwrap();
                }
                let outcome = TurnDispatchOutcome {
                    completion_error:
                        aiperf_core::model::exchange::measure::observe::CompletionError::from_record(
                            &record,
                        ),
                    start_ns: 100,
                    end_ns: 140,
                    last_content_ns: (terminal == ReplayTerminalStatus::Completed).then_some(120),
                    terminal,
                    response_text: String::new(),
                    model_response: Default::default(),
                    chat_capture: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: Default::default(),
                };
                let operation = PreparedWsOperation::new([], None);
                capture_ws_report(raw, &mut report, &outcome, &operation, record).unwrap();
                assert_eq!(
                    report.native_response.as_ref().unwrap().cancellation_ns,
                    observed
                );
                let settlement = OperationSettlement {
                    terminal,
                    at_ns: 123,
                };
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
                assert_eq!(ready.settlement, settlement);
                assert_eq!(ready.exchange.is_some(), raw);
                if let Some(exchange) = ready.exchange {
                    assert_eq!(exchange.record.cancellation_ns, observed);
                }
                let ingest = ready.ingest.unwrap();
                assert_eq!(ingest.cancellation_observed_ns, observed.map(|at| at - 17));
                assert_eq!(ingest.canceled, terminal == ReplayTerminalStatus::Canceled);
                assert_eq!(ingest.error_details, error);
                if terminal == ReplayTerminalStatus::Completed {
                    assert!(
                        aiperf_core::model::metrics::outcome::Outcome::of_record(&ingest)
                            .is_success()
                    );
                }
                assert!(observer.snapshot_record(uuid, 0).is_none());
                assert!(observer.finish_with_records().records.is_empty());
            }
        }
    }
}

async fn finish_test_counts(observer: &dyn RequestObserver, report: &mut PendingRequestReport) {
    let counts = match std::mem::replace(&mut report.counts, RequestTokenCounts::NotRequested) {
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
}

async fn finish_test_report(observer: &dyn RequestObserver, report: &mut PendingRequestReport) {
    finish_test_counts(observer, report).await;
    if let Some(settlement) = report.settlement {
        observer.on_terminal_at(report.uuid, settlement.terminal, settlement.at_ns);
    }
}

impl<P: SocketProvider> WebSocketTransportSink<P> {
    async fn dispatch_reported(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        first: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
    ) -> Result<TestDispatch> {
        let mut report = pending_report(turn.request.uuid, self.capture_raw);
        let result = self
            .dispatch_inner(turn, observer, first, responses, &mut report)
            .await;
        if result.is_ok() {
            finish_test_report(observer, &mut report).await;
        } else {
            finish_test_counts(observer, &mut report).await;
        }
        Ok(TestDispatch {
            execution: result?,
            report,
        })
    }
    #[allow(clippy::too_many_arguments)]
    async fn failed_dispatch_reported(
        &self,
        request: &aiperf_core::request_execution::dispatch::Request,
        operation: &PreparedWsOperation,
        record: RequestRecord,
        endpoint: Arc<dyn PreparedEndpoint>,
        observer: &dyn RequestObserver,
        start_ns: i64,
        failure: AttemptFailure,
    ) -> Result<TestDispatch> {
        let mut report = pending_report(request.uuid, self.capture_raw);
        if self.capture_raw {
            report
                .capture_exchange(RawRequestExchange {
                    request_payload: operation.to_artifact_bytes().unwrap(),
                    record: RequestRecord::started(start_ns),
                })
                .unwrap();
        }
        let execution = self.failed_dispatch_result(
            request,
            operation,
            record,
            endpoint,
            start_ns,
            failure,
            &mut report,
        )?;
        finish_test_report(observer, &mut report).await;
        Ok(TestDispatch { execution, report })
    }
    async fn full_history_reported(
        &self,
        request: &aiperf_core::request_execution::dispatch::Request,
        operation: &PreparedWsOperation,
        endpoint: Arc<dyn PreparedEndpoint>,
        observer: &dyn RequestObserver,
    ) -> Result<PreparedWsOperation> {
        let mut report = pending_report(request.uuid, self.capture_raw);
        let result = self.full_history_replay(request, operation, endpoint, &mut report);
        finish_test_counts(observer, &mut report).await;
        result
    }
}

#[test]
fn websocket_established_stream_failures_are_not_connect_failures() {
    for error in [
        WsDriverError::Read(tokio_tungstenite::tungstenite::Error::ConnectionClosed),
        WsDriverError::Write(tokio_tungstenite::tungstenite::Error::ConnectionClosed),
        WsDriverError::PeerClosed,
    ] {
        let failure = AttemptFailure::from_driver(error, &TurnOperationState::default());
        assert_eq!(failure.kind, ErrorKind::Other);
        assert_eq!(websocket_error_kind(failure.kind), "other");
    }
}

#[test]
fn websocket_binding_retains_http_only_client_policy() {
    let client = aiperf_core::transport_http_wire::config::ClientConfig {
        request_timeout_ns: Some(17),
        max_response_body_bytes: Some(31),
        http_version: aiperf_core::transport_http_wire::models::HttpVersion::Http2PriorKnowledge,
        keepalive_ns: Some(41),
        max_connections_per_origin: 3,
        use_dns_cache: false,
        dns_cache_ttl_ns: Some(43),
        collect_trace_chunks: true,
        ..Default::default()
    };
    let policy = crate::request::turn_execution::ExecutionTransportPolicy {
        total_timeout_ns: Some(19),
        ..Default::default()
    };

    let config = websocket_http_sink_config(&policy, client);

    assert_eq!(config.client.request_timeout_ns, Some(17));
    assert_eq!(config.client.max_response_body_bytes, Some(31));
    assert_eq!(
        config.client.http_version,
        aiperf_core::transport_http_wire::models::HttpVersion::Http2PriorKnowledge
    );
    assert_eq!(config.client.keepalive_ns, Some(41));
    assert_eq!(config.client.max_connections_per_origin, 3);
    assert!(!config.client.use_dns_cache);
    assert_eq!(config.client.dns_cache_ttl_ns, Some(43));
    assert!(config.client.collect_trace_chunks);
    assert_eq!(config.client.total_timeout_ns, Some(19));
}
use std::task::{Context, Poll};

use aiperf_core::clock::drive_sim_body as direct_drive_sim_body;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::endpoint::PreparedWsMessage;
use aiperf_core::registry::EndpointId;
use futures::StreamExt;
use serde_json::Value;
use tokio::sync::oneshot;
use tokio_tungstenite::accept_async;
use tokio_tungstenite::tungstenite::Message;
use uuid::Uuid;
use {aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::RawEndpointConfig};

struct StalledResponseObserver;

impl TurnResponseObserver for StalledResponseObserver {
    fn poll_ready(&self, _context: &mut Context<'_>) -> Poll<Result<()>> {
        Poll::Pending
    }

    fn start_send(
        &self,
        _response: aiperf_core::model::exchange::endpoint_models::ParsedResponse,
    ) -> Result<()> {
        anyhow::bail!("stalled observer must never accept a response")
    }
}

#[derive(Default)]
struct ParsedResponseCollector {
    responses: RefCell<Vec<aiperf_core::model::exchange::endpoint_models::ParsedResponse>>,
}

impl TurnResponseObserver for ParsedResponseCollector {
    fn poll_ready(&self, _context: &mut Context<'_>) -> Poll<Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(
        &self,
        response: aiperf_core::model::exchange::endpoint_models::ParsedResponse,
    ) -> Result<()> {
        self.responses.borrow_mut().push(response);
        Ok(())
    }
}

#[test]
fn observer_timestamps_use_the_run_origin() {
    assert_eq!(observer_relative_ns(2_500, 1_000), 1_500);
}

#[derive(Default)]
struct TerminalObserver(RefCell<Vec<ReplayTerminalStatus>>);

impl RequestObserver for TerminalObserver {
    fn on_arrival(&self, _uuid: Uuid, _at_ns: i64, _input: usize, _output: usize) {}

    fn on_admit(&self, _uuid: Uuid, _at_ns: i64, _reused: usize) {}

    fn on_token(&self, _uuid: Uuid, _at_ns: i64) {}

    fn on_terminal(&self, _uuid: Uuid, status: ReplayTerminalStatus) {
        self.0.borrow_mut().push(status);
    }
}

/// Records input counts and terminals, and counts response-settlement
/// calls. Terminal-owning failure tests legitimately settle, so the
/// observer only records; counts-only (early-`Err`) tests assert zero.
struct InputAccountingObserver {
    inputs: RefCell<Vec<Option<usize>>>,
    terminals: RefCell<Vec<ReplayTerminalStatus>>,
    settlements: Cell<usize>,
    expected_inputs: usize,
}

impl Default for InputAccountingObserver {
    fn default() -> Self {
        Self {
            inputs: RefCell::default(),
            terminals: RefCell::default(),
            settlements: Cell::default(),
            expected_inputs: 1,
        }
    }
}

impl RequestObserver for InputAccountingObserver {
    fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
    fn on_token(&self, _: Uuid, _: i64) {}
    fn on_response_settled(&self, _: Uuid) {
        self.settlements.set(self.settlements.get() + 1);
    }
    fn on_input_tokens(&self, _: Uuid, count: Option<usize>) {
        assert!(
            self.terminals.borrow().is_empty(),
            "input count must precede terminal"
        );
        self.inputs.borrow_mut().push(count);
    }
    fn on_terminal(&self, _: Uuid, terminal: ReplayTerminalStatus) {
        assert_eq!(
            self.inputs.borrow().len(),
            self.expected_inputs,
            "exactly the input observations owned by the projection"
        );
        self.terminals.borrow_mut().push(terminal);
    }
}

#[tokio::test]
async fn failed_websocket_operations_account_optional_input_before_one_terminal() {
    let (mut sink, reference) = responses_sink(
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        "ws://127.0.0.1:9".into(),
    );
    sink.token_accounting = Some(crate::kernel::test_util::off_reactor_input_accounting());
    let endpoint: Arc<dyn PreparedEndpoint> = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &EndpointId::new("responses").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap()
        .into();
    let mut turn = responses_turn(reference);
    turn.request.input_length = 999;
    for (projection, expected) in [
        (Some(&br#"{"input":"hello"}"#[..]), Some(5)),
        (Some(&br#"{"input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.invalid/a.png"}]}]}"#[..]), None),
        (None, None),
    ] {
        for kind in [ErrorKind::Connect, ErrorKind::Protocol, ErrorKind::Timeout, ErrorKind::Other, ErrorKind::Cancelled] {
            let mut operation = PreparedWsOperation::new([], None);
            if let Some(projection) = projection {
                operation = operation.with_input_projection(Bytes::copy_from_slice(projection));
            }
            let observer = InputAccountingObserver {
                expected_inputs: usize::from(projection.is_some()),
                ..Default::default()
            };
            let result = sink.failed_dispatch_reported(
                &turn.request, &operation, RequestRecord::started(0), endpoint.clone(),
                &observer, 0, AttemptFailure { error: anyhow!("failure witness"), kind, can_retry: false },
            ).await.unwrap();
            let expected_terminal = if kind == ErrorKind::Cancelled { ReplayTerminalStatus::Canceled } else { ReplayTerminalStatus::Failed };
            let expected_inputs = if projection.is_some() { vec![expected] } else { Vec::new() };
            assert_eq!(*observer.inputs.borrow(), expected_inputs);
            assert_eq!(*observer.terminals.borrow(), vec![expected_terminal]);
            assert_eq!(result.outcome.terminal, expected_terminal);
        }
    }
}

/// Records the response-settlement witness in order with counts and terminals.
#[derive(Default)]
struct SettlementOrderObserver(RefCell<Vec<String>>);

impl RequestObserver for SettlementOrderObserver {
    fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
    fn on_token(&self, _: Uuid, _: i64) {}
    fn on_response_settled(&self, _: Uuid) {
        self.0.borrow_mut().push("settled".to_owned());
    }
    fn on_input_tokens(&self, _: Uuid, count: Option<usize>) {
        self.0.borrow_mut().push(format!("input {count:?}"));
    }
    fn on_terminal(&self, _: Uuid, terminal: ReplayTerminalStatus) {
        self.0.borrow_mut().push(format!("terminal {terminal:?}"));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn failed_websocket_dispatch_returns_before_ordinary_count() {
    struct DispatchClock;

    impl Clock for DispatchClock {
        fn now_ns(&self) -> i64 {
            1_000
        }

        fn sleep(
            self: Rc<Self>,
            duration_ns: i64,
        ) -> Pin<Box<dyn std::future::Future<Output = ()>>> {
            aiperf_core::clock::test_util::frozen_clock::FrozenClock::new().sleep(duration_ns)
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    let (mut sink, reference) = responses_sink(Rc::new(DispatchClock), "ws://127.0.0.1:9".into());
    assert!(!sink.clock.is_virtual());
    sink.start_ns.set(400);
    let (accounting, _started, release) = crate::kernel::test_util::gated_input_accounting();
    sink.token_accounting = Some(accounting);
    let endpoint: Arc<dyn PreparedEndpoint> = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &EndpointId::new("responses").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap()
        .into();
    let turn = responses_turn(reference);
    let operation = PreparedWsOperation::new([], None)
        .with_input_projection(Bytes::from_static(br#"{"input":"hello"}"#));
    let observer = SettlementOrderObserver::default();
    let mut report = pending_report(turn.request.uuid, true);
    report
        .capture_exchange(RawRequestExchange {
            request_payload: operation.to_artifact_bytes().unwrap(),
            record: RequestRecord::started(700),
        })
        .unwrap();
    report.demand.ingest = IngestDemand::Snapshot;
    let native = aiperf_results::metrics::observer::NativeMetricsObserver::new(
        sink.clock.clone(),
        sink.start_ns.get(),
        aiperf_core::model::metrics::MetricsConfig::default(),
    );
    native.on_arrival(
        turn.request.uuid,
        300,
        turn.request.input_length,
        turn.request.max_output_tokens,
    );
    let result = sink
        .failed_dispatch_result(
            &turn.request,
            &operation,
            RequestRecord::started(700),
            endpoint.clone(),
            700,
            AttemptFailure {
                error: anyhow!("failure witness"),
                kind: ErrorKind::Connect,
                can_retry: false,
            },
            &mut report,
        )
        .unwrap();
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert!(
        observer.0.borrow().is_empty(),
        "operation return neither counts nor ingests terminal"
    );
    let settlement = report.settlement.unwrap();
    assert_eq!(result.outcome.end_ns, 1_000);
    assert_eq!(settlement.at_ns, 600);
    assert_eq!(
        settlement.at_ns,
        result.outcome.end_ns - sink.start_ns.get()
    );
    assert!(matches!(report.counts, RequestTokenCounts::Pending(_)));
    aiperf_core::request_execution::measure::freeze_request_report(
        &native,
        &mut report,
        settlement,
    )
    .unwrap();
    release.send(()).unwrap();
    let ready =
        aiperf_core::request_execution::measure::complete_request_report(&native, &mut report)
            .await
            .unwrap();
    assert_eq!(ready.settlement, settlement);
    let ingest = ready.ingest.unwrap();
    assert_eq!(ingest.tokens.input, Some(5));
    assert!(ingest.errored);
    assert_eq!(ingest.end_ns, settlement.at_ns);
    assert!(ready.exchange.is_some());
    assert!(ready.response.is_none());
    assert_eq!(
        ready.receipt.response_capture,
        aiperf_core::request_execution::dispatch::PayloadReceipt::ObservedAbsent(
            PayloadAbsenceReason::NoResponseProduced
        )
    );
}

#[test]
fn slot_and_affinity_wait_failures_account_available_projection() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    aiperf_core::clock::drive_sim_body(clock.clone(), async {
        for affinity in [false, true] {
            for (projection, expected) in [
                (Some(&br#"{"input":"hello"}"#[..]), Some(5)),
                (Some(&br#"{"input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.invalid/a.png"}]}]}"#[..]), None),
                (None, None),
            ] {
                let (mut sink, reference) = responses_sink(clock.clone(), "ws://127.0.0.1:9".into());
                sink.transport.client.total_timeout_ns = Some(1_000_000);
                sink.token_accounting = Some(RecordTokenAccounting::endpoint(Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer), false));
                let mut turn = responses_turn(reference);
                turn.request.input_length = 999;
                let mut operation = PreparedWsOperation::new([], None);
                if let Some(body) = projection {
                    operation = operation.with_input_projection(Bytes::copy_from_slice(body));
                }
                turn.request.body = Some(RequestBody::WebSocket(Arc::new(operation)));
                let gate = sink.affinity_gate(&turn.runtime_session_id);
                let _permit = if affinity {
                    gate.try_acquire().unwrap()
                } else {
                    sink.slots.try_acquire_many(u32::try_from(sink.slots.available_permits()).unwrap()).unwrap()
                };
                // Sim time cannot advance while affinity acquisition is ready:
                // in the slot case, only the held connection slots can block.
                assert_eq!(gate.available_permits(), usize::from(!affinity));
                let started_ns = clock.now_ns();
                let observer = InputAccountingObserver::default();
                let error = sink.dispatch_reported(turn, &observer, &|_| {}, None).await.unwrap_err();
                assert!(error.to_string().contains("waiting for a connection"), "{error}");
                assert_eq!(clock.now_ns() - started_ns, 1_000_000);
                let expected_callbacks = if projection.is_some() { vec![expected] } else { Vec::new() };
                assert_eq!(*observer.inputs.borrow(), expected_callbacks);
                assert!(observer.terminals.borrow().is_empty(), "the Err owner settles the terminal");
                assert_eq!(
                    observer.settlements.get(),
                    0,
                    "counts-only wait failure never marks the response settled (affinity: {affinity})"
                );
            }
        }
    });
}

/// `correlate_operation` parses every message before any trial runs, so a
/// retry that `full_history_retry` cannot rebuild is unreachable through
/// `dispatch_inner`. The helper that owns the `None` branch is driven
/// directly: the attempted input is counted off the reactor and reported
/// before the returned error, and neither a terminal nor a response
/// settlement is emitted (counts-only reporting never settles).
#[tokio::test]
async fn unreplayable_full_history_retry_counts_input_without_settlement_or_terminal() {
    let (mut sink, reference) = responses_sink(
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        "ws://127.0.0.1:9".into(),
    );
    sink.token_accounting = Some(crate::kernel::test_util::off_reactor_input_accounting());
    let endpoint: Arc<dyn PreparedEndpoint> = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &EndpointId::new("responses").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap()
        .into();
    let mut turn = responses_turn(reference);
    turn.request.input_length = 999;
    for (projection, expected_callbacks) in [
        (Some(&br#"{"input":"hello"}"#[..]), vec![Some(5)]),
        (
            Some(&br#"{"input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.invalid/a.png"}]}]}"#[..]),
            vec![None],
        ),
        (None, Vec::new()),
    ] {
        // A non-object measured input is exactly what `full_history_retry`
        // cannot rebuild; the projection is what the sink can still count.
        let mut operation = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(b"[]"),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        if let Some(projection) = projection {
            operation = operation.with_input_projection(Bytes::copy_from_slice(projection));
        }
        assert!(full_history_retry(&operation).is_none());
        let observer = InputAccountingObserver::default();
        let error = sink
            .full_history_reported(&turn.request, &operation, endpoint.clone(), &observer)
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot rebuild a self-contained retry"),
            "{error}"
        );
        assert_eq!(*observer.inputs.borrow(), expected_callbacks);
        assert!(observer.terminals.borrow().is_empty(), "the Err owner settles the terminal");
        assert_eq!(
            observer.settlements.get(),
            0,
            "counts-only reporting emits no settlement: no request may have reached the wire"
        );
    }
    // A rebuildable operation passes straight through with no accounting.
    let operation = PreparedWsOperation::new(
        [PreparedWsMessage::text(
            Bytes::from_static(br#"{"type":"response.create","previous_response_id":"p"}"#),
            PreparedWsMessageRole::MeasuredInput,
        )],
        None,
    )
    .with_input_projection(Bytes::from_static(br#"{"input":"hello"}"#));
    let observer = InputAccountingObserver::default();
    let replay = sink
        .full_history_reported(&turn.request, &operation, endpoint.clone(), &observer)
        .await
        .unwrap();
    assert!(
        !String::from_utf8_lossy(replay.messages()[0].payload()).contains("previous_response_id")
    );
    assert!(observer.inputs.borrow().is_empty());
    assert_eq!(observer.settlements.get(), 0);
}

struct CharacterTokenizer;

impl aiperf_core::model::exchange::TextTokenizer for CharacterTokenizer {
    fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
        Ok(text.chars().map(u32::from).collect())
    }

    fn decode(&self, token_ids: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
        Ok(token_ids
            .iter()
            .filter_map(|id| char::from_u32(*id))
            .collect())
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "character-test"
    }
}

fn responses_sink(
    clock: Rc<dyn Clock>,
    url: String,
) -> (WebSocketTransportSink, PreparedEndpointReference) {
    let endpoint_id = EndpointId::new("responses").expect("Responses endpoint id is valid");
    let endpoint = EndpointRegistry::builtin()
        .expect("builtin endpoints register")
        .prepare(&endpoint_id, RawEndpointConfig::default())
        .expect("Responses endpoint prepares");
    let mut endpoints = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = endpoints
        .push(endpoint)
        .expect("Responses endpoint is stored");
    let sink = WebSocketTransportSink::new(
        clock,
        vec![url],
        "model".to_owned(),
        crate::transports::http::sink::TransportSinkConfig::default(),
        WebSocketTransportConfig::default(),
        endpoints,
        true,
        None,
    )
    .expect("Responses sink builds");
    (sink, PreparedEndpointReference { key, endpoint_id })
}

fn responses_turn(reference: PreparedEndpointReference) -> PreparedTurn {
    let operation = PreparedWsOperation::new(
        [PreparedWsMessage::text(
            Bytes::from_static(
                br#"{"type":"response.create","model":"model","input":[{"role":"user","content":"hi"}]}"#,
            ),
            PreparedWsMessageRole::MeasuredInput,
        )],
        None,
    );
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "request".to_owned(),
        responses_continuation_keys: None,
        request: aiperf_core::request_execution::dispatch::Request {
            uuid: Uuid::from_u128(43),
            input_length: 1,
            max_output_tokens: 1,
            prompt_text: None,
            body: Some(RequestBody::WebSocket(Arc::new(operation))),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: None,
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
        model: "model".to_owned(),
        endpoint: PreparedEndpointBinding::Prepared(reference),
        endpoint_aware: true,
        allows_response_chaining: true,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
    }
}

#[test]
fn responses_final_turn_clears_continuation_after_visible_failure() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let (client, mut server) = duplex_socket_pair().await;
        let server_task = tokio::task::spawn_local(async move {
            for index in 0..2 {
                let Message::Text(payload) = server.next().await.expect("request").expect("frame")
                else {
                    panic!("expected application request");
                };
                let request: Value = serde_json::from_str(&payload).expect("request JSON");
                if index == 1 {
                    assert_eq!(request["previous_response_id"], "resp-0");
                }
                let response_id = format!("resp-{index}");
                for event in [
                    serde_json::json!({
                        "type": "response.created", "response": {"id": response_id,
                            "metadata": request["metadata"]},
                    }),
                    serde_json::json!({
                        "type": "response.output_text.delta", "delta": "answer",
                        "item_id": format!("item-{response_id}"),
                        "output_index": 0, "content_index": 0,
                    }),
                ] {
                    server
                        .send(Message::Text(event.to_string().into()))
                        .await
                        .expect("event sent");
                }
                if index == 0 {
                    server.send(Message::Text(serde_json::json!({
                        "type": "response.completed", "response": {"id": response_id,
                            "status": "completed", "output": [{"content": [{"text": "answer"}]}]},
                    }).to_string().into())).await.expect("terminal sent");
                } else {
                    server
                        .send(Message::Close(None))
                        .await
                        .expect("fault closes socket before terminal");
                }
            }
        });
        let (sink, reference) = responses_duplex_sink(sim_clock, vec![client]);
        sink.last_response_id
            .borrow_mut()
            .insert("other-session".into(), head("live-id"));
        let observer = TerminalObserver::default();
        let mut first = responses_turn(reference.clone());
        first.request.is_final_turn = false;
        let first = sink
            .dispatch_reported(first, &observer, &|_| {}, None)
            .await
            .expect("first turn completes");
        assert_eq!(first.outcome.terminal, ReplayTerminalStatus::Completed);
        assert_eq!(
            sink.last_response_id
                .borrow()
                .get("request")
                .and_then(|head| head.response_id.as_deref()),
            Some("resp-0")
        );
        let mut final_turn = responses_turn(reference);
        final_turn.request.uuid = Uuid::from_u128(44);
        final_turn.request.body = Some(RequestBody::WebSocket(Arc::new(PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(br#"{"type":"response.create","model":"model","input":[{"role":"user","content":"hi"},{"role":"assistant","content":"answer"},{"role":"user","content":"next"}]}"#),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        ))));
        let saw_content = Cell::new(false);
        let result = sink
            .dispatch_reported(final_turn, &observer, &|_| saw_content.set(true), None)
            .await
            .expect("visible failure becomes failed dispatch");
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
        assert!(saw_content.get(), "visible output prevents retry");
        assert_only_other_continuation(&sink);
        server_task.await.expect("server finishes");
    });
}

#[test]
fn responses_close_session_clears_continuation_before_final_dispatch() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let (client, mut server) = duplex_socket_pair().await;
        let server_task = tokio::task::spawn_local(async move {
            let Message::Text(payload) = server.next().await.expect("request").expect("frame")
            else {
                panic!("expected application request");
            };
            let request: Value = serde_json::from_str(&payload).expect("request JSON");
            assert!(request.get("previous_response_id").is_none());
            for event in [
                serde_json::json!({
                    "type": "response.created", "response": {"id": "resp-live",
                        "metadata": request["metadata"]},
                }),
                serde_json::json!({
                    "type": "response.completed", "response": {"id": "resp-live",
                        "status": "completed", "output": []},
                }),
            ] {
                server
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .expect("response sent");
            }
            if let Some(message) = server.next().await {
                assert!(matches!(message.expect("close frame"), Message::Close(_)));
                server.flush().await.expect("close reply");
            }
        });
        let (sink, reference) = responses_duplex_sink(sim_clock, vec![client]);
        sink.last_response_id
            .borrow_mut()
            .insert("other-session".into(), head("live-id"));
        let mut turn = responses_turn(reference);
        turn.request.is_final_turn = false;
        let result = sink
            .dispatch_reported(turn, &TerminalObserver::default(), &|_| {}, None)
            .await
            .expect("non-final dispatch completes");
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
        assert_eq!(
            sink.last_response_id
                .borrow()
                .get("request")
                .and_then(|head| head.response_id.as_deref()),
            Some("resp-live"),
        );
        WorkerSink::close_session(&sink, "request");
        assert_only_other_continuation(&sink);
        WorkerSink::close_session(&sink, "request");
        WorkerSink::close_session(&sink, "unknown-session");
        assert_only_other_continuation(&sink);
        sink.shutdown_idle_sockets().await;
        server_task.await.expect("server finishes");
    });
}

#[test]
fn responses_final_turn_clears_continuation_on_connect_failure() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let (sink, reference) = responses_duplex_sink(sim_clock, Vec::new());
        seed_continuations(&sink);
        let result = sink
            .dispatch_reported(
                responses_turn(reference),
                &TerminalObserver::default(),
                &|_| {},
                None,
            )
            .await
            .expect("connect failure becomes a failed dispatch");
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
        assert_only_other_continuation(&sink);
    });
}

#[test]
fn responses_final_turn_clears_continuation_on_validation_error() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let (sink, reference) = responses_duplex_sink(sim_clock, Vec::new());
        seed_continuations(&sink);
        let mut turn = responses_turn(reference);
        turn.request.body = None;
        assert!(
            sink.dispatch_reported(turn, &TerminalObserver::default(), &|_| {}, None)
                .await
                .is_err()
        );
        assert_only_other_continuation(&sink);
    });
}

#[test]
fn responses_final_turn_clears_continuation_when_dispatch_is_dropped() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let (sink, reference) = responses_duplex_sink(sim_clock, Vec::new());
        seed_continuations(&sink);
        let gate = sink.affinity_gate("request");
        let permit = gate.acquire().await.expect("test holds affinity admission");
        let observer = TerminalObserver::default();
        let on_first_token = |_| {};
        let mut dispatch = Box::pin(sink.dispatch_reported(
            responses_turn(reference),
            &observer,
            &on_first_token,
            None,
        ));
        assert!(futures::poll!(dispatch.as_mut()).is_pending());
        drop(dispatch);
        assert_only_other_continuation(&sink);
        drop(permit);
    });
}

fn responses_duplex_sink(
    clock: Rc<dyn Clock>,
    sockets: Vec<tokio_tungstenite::WebSocketStream<tokio::io::DuplexStream>>,
) -> (
    WebSocketTransportSink<DuplexSocketProvider>,
    PreparedEndpointReference,
) {
    responses_provider_sink(
        clock,
        DuplexSocketProvider {
            sockets: RefCell::new(sockets),
        },
    )
}

fn responses_provider_sink<P: SocketProvider>(
    clock: Rc<dyn Clock>,
    provider: P,
) -> (WebSocketTransportSink<P>, PreparedEndpointReference) {
    responses_provider_sink_with_config(clock, provider, WebSocketTransportConfig::default())
}

fn responses_provider_sink_with_config<P: SocketProvider>(
    clock: Rc<dyn Clock>,
    provider: P,
    config: WebSocketTransportConfig,
) -> (WebSocketTransportSink<P>, PreparedEndpointReference) {
    let endpoint_id = EndpointId::new("responses").expect("endpoint id");
    let endpoint = EndpointRegistry::builtin()
        .expect("registry")
        .prepare(&endpoint_id, RawEndpointConfig::default())
        .expect("endpoint");
    let mut endpoints = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = endpoints.push(endpoint).expect("endpoint stored");
    let sink = WebSocketTransportSink::with_provider(
        provider,
        clock,
        vec!["ws://duplex.invalid/v1/responses".into()],
        "model".into(),
        crate::transports::http::sink::TransportSinkConfig::default(),
        config,
        endpoints,
        true,
        None,
    )
    .expect("sink builds");
    (sink, PreparedEndpointReference { key, endpoint_id })
}

struct WsReportTokenizerProbe(Arc<std::sync::atomic::AtomicUsize>);

impl aiperf_core::model::exchange::TextTokenizer for WsReportTokenizerProbe {
    fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        CharacterTokenizer.encode(text)
    }
    fn decode(&self, ids: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        CharacterTokenizer.decode(ids)
    }
    fn bos_token_id(&self) -> Option<u32> {
        None
    }
    fn eos_token_id(&self) -> Option<u32> {
        None
    }
    fn name(&self) -> &str {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        "ws-report-tokenizer-probe"
    }
    fn has_dynamic_chat_template(&self) -> bool {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        true
    }
    fn apply_chat_template(
        &self,
        _: &[serde_json::Value],
        _: bool,
    ) -> aiperf_core::model::exchange::TokenizerResult<Option<Vec<u32>>> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(None)
    }
}

#[test]
fn websocket_tokenizer_waits_for_report_resolution_on_success_and_connect_failure() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(clock.clone(), async {
        for enabled in [false, true] {
            for succeeds in [false, true] {
                let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let received_calls = calls.clone();
                let mut sockets = Vec::new();
                let server_task = if succeeds {
                    let (client, mut server) = duplex_socket_pair().await;
                    sockets.push(client);
                    Some(tokio::task::spawn_local(async move {
                        let Message::Text(payload) = server.next().await.unwrap().unwrap() else {
                            panic!("expected application request");
                        };
                        assert_eq!(received_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
                        let request: Value = serde_json::from_str(&payload).unwrap();
                        for event in [
                            serde_json::json!({"type":"response.created","response":{"id":"report-only","metadata":request["metadata"]}}),
                            serde_json::json!({"type":"response.output_text.delta","item_id":"item","output_index":0,"content_index":0,"delta":"partial"}),
                            serde_json::json!({"type":"response.completed","response":{"id":"report-only","status":"completed","usage":{"input_tokens":5,"output_tokens":7}}}),
                        ] {
                            server
                                .send(Message::Text(event.to_string().into()))
                                .await
                                .unwrap();
                        }
                        if let Some(message) = server.next().await {
                            assert!(matches!(message.unwrap(), Message::Close(_)));
                            server.flush().await.unwrap();
                        }
                    }))
                } else {
                    None
                };
                let (mut sink, reference) = responses_duplex_sink(clock.clone(), sockets);
                if enabled {
                    sink.token_accounting = Some(RecordTokenAccounting::endpoint(
                        Arc::new(WsReportTokenizerProbe(calls.clone())),
                        true,
                    ));
                }
                calls.store(0, std::sync::atomic::Ordering::SeqCst);
                let mut turn = responses_turn(reference);
                let operation = PreparedWsOperation::new(
                    [PreparedWsMessage::text(
                        Bytes::from_static(br#"{"type":"response.create","model":"model","input":[{"role":"user","content":"hello"}]}"#),
                        PreparedWsMessageRole::MeasuredInput,
                    )], None,
                ).with_input_projection(Bytes::from_static(br#"{"input":[{"role":"user","content":"hello"}]}"#));
                turn.request.body = Some(RequestBody::WebSocket(Arc::new(operation)));
                let uuid = turn.request.uuid;
                let observer = aiperf_results::metrics::observer::NativeMetricsObserver::new(
                    clock.clone(),
                    sink.start_ns.get(),
                    aiperf_core::model::metrics::MetricsConfig {
                        use_server_token_count: !enabled,
                        ..Default::default()
                    },
                );
                observer.on_arrival(uuid, 0, 1, 1);
                let mut report = pending_report(uuid, true);
                report.demand.ingest = IngestDemand::Snapshot;
                let result = sink
                    .dispatch_inner(turn, &observer, &|_| {}, None, &mut report)
                    .await
                    .unwrap();
                assert_eq!(
                    result.outcome.terminal,
                    if succeeds {
                        ReplayTerminalStatus::Completed
                    } else {
                        ReplayTerminalStatus::Failed
                    }
                );
                assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
                let ready = aiperf_core::request_execution::measure::complete_request_report(
                    &observer,
                    &mut report,
                )
                .await
                .unwrap();
                if enabled {
                    assert!(calls.load(std::sync::atomic::Ordering::SeqCst) > 0);
                    assert_eq!(ready.ingest.unwrap().tokens.input, Some(5));
                } else {
                    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
                }
                if let Some(task) = server_task {
                    // Completed turn-serialized sockets remain pooled even on
                    // a final turn; perform the real close handshake before
                    // waiting for the fixture peer to finish.
                    sink.shutdown_idle_sockets().await;
                    task.await.unwrap();
                }
            }
        }
    });
}

#[test]
fn responses_incomplete_usage_reaches_parsed_observer_and_record() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let (client, mut server) = duplex_socket_pair().await;
        let server_task = tokio::task::spawn_local(async move {
            let Message::Text(payload) = server.next().await.expect("request").expect("frame")
            else {
                panic!("expected application request");
            };
            let request: Value = serde_json::from_str(&payload).expect("request JSON");
            for event in [
                serde_json::json!({
                    "type":"response.created",
                    "response":{"id":"resp-capped","metadata":request["metadata"]},
                }),
                serde_json::json!({
                    "type":"response.output_text.delta",
                    "item_id":"item-capped",
                    "output_index":0,
                    "content_index":0,
                    "delta":"partial",
                }),
                serde_json::json!({
                    "type":"response.incomplete",
                    "response":{
                        "id":"resp-capped",
                        "status":"incomplete",
                        "incomplete_details":{"reason":"max_output_tokens"},
                        "usage":{"input_tokens":5,"output_tokens":8},
                    },
                }),
            ] {
                server
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .expect("response sent");
            }
            if let Some(message) = server.next().await {
                assert!(matches!(message.expect("close frame"), Message::Close(_)));
                server.flush().await.expect("close reply");
            }
        });
        let (sink, reference) = responses_duplex_sink(sim_clock, vec![client]);
        let metrics = aiperf_results::metrics::observer::NativeMetricsObserver::new(
            sink.clock.clone(),
            sink.start_ns.get(),
            aiperf_core::model::metrics::MetricsConfig {
                use_server_token_count: true,
                ..Default::default()
            },
        );
        let responses = ParsedResponseCollector::default();
        let turn = responses_turn(reference);
        let uuid = turn.request.uuid;
        metrics.on_arrival(uuid, 0, 1, 1);
        let mut report = pending_report(uuid, true);
        report.demand.ingest = IngestDemand::Snapshot;
        let result = sink
            .dispatch_inner(turn, &metrics, &|_| {}, Some(&responses), &mut report)
            .await
            .expect("incomplete terminal is a settled transport result");

        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
        assert_eq!(result.outcome.response_text, "partial");
        assert!(
            report.error_details.is_some(),
            "WebSocket incomplete keeps its existing failed-generation record contract"
        );
        let usage = responses
            .responses
            .borrow()
            .iter()
            .filter_map(|response| response.usage.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            usage,
            [serde_json::json!({"input_tokens":5,"output_tokens":8})],
            "the shared endpoint parser forwards terminal usage independently of live on_usage"
        );

        let ready =
            aiperf_core::request_execution::measure::complete_request_report(&metrics, &mut report)
                .await
                .expect("record completes");
        let ingest = ready.ingest.expect("snapshot requested");
        assert!(
            !ingest.errored,
            "incomplete remains a completed transport exchange"
        );
        assert!(
            ingest.error_details.is_some(),
            "incomplete failure detail remains on the record"
        );
        assert_eq!(ingest.usage.prompt_tokens, Some(5));
        assert_eq!(ingest.usage.completion_tokens, Some(8));
        assert_eq!(ingest.tokens.input, Some(5));
        assert_eq!(
            ingest.tokens.output,
            Some(8),
            "record OSL retains server usage"
        );
        server_task.await.expect("server finishes");
    });
}

#[test]
fn affinity_failure_freezes_before_silent_socket_cleanup() {
    for interrupted in [false, true] {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(100);
        direct_drive_sim_body(clock.clone(), async {
            let (client, mut server) = duplex_socket_pair().await;
            let (close_sent, close_seen) = oneshot::channel();
            let server_task = tokio::task::spawn_local(async move {
                assert!(matches!(
                    server.next().await.unwrap().unwrap(),
                    Message::Close(_)
                ));
                let _ = close_sent.send(());
                std::future::pending::<()>().await;
            });
            let endpoint_id = EndpointId::new("realtime").unwrap();
            let endpoint: Arc<dyn PreparedEndpoint> = EndpointRegistry::builtin()
                .unwrap()
                .prepare(&endpoint_id, RawEndpointConfig::default())
                .unwrap()
                .into();
            let mut endpoints = aiperf_core::endpoints::PreparedEndpointTable::new();
            let key = endpoints.push(endpoint).unwrap();
            let sink = WebSocketTransportSink::with_provider(
                DuplexSocketProvider {
                    sockets: RefCell::new(vec![client]),
                },
                clock.clone(),
                vec!["ws://duplex.invalid/v1/realtime".into()],
                "model".into(),
                crate::transports::http::sink::TransportSinkConfig::default(),
                WebSocketTransportConfig::default(),
                endpoints,
                true,
                None,
            )
            .unwrap();
            let turn = realtime_continuation(PreparedEndpointReference { key, endpoint_id });
            let metrics = aiperf_results::metrics::observer::NativeMetricsObserver::new(
                clock.clone(),
                0,
                aiperf_core::model::metrics::MetricsConfig::default(),
            );
            metrics.on_arrival(turn.request.uuid, 100, 1, 1);
            let mut report = pending_report(turn.request.uuid, true);
            let first = |_| {};
            let finished = {
                let operation = sink.dispatch_collect(turn, &metrics, &first, &mut report);
                tokio::pin!(operation);
                if interrupted {
                    tokio::select! {
                        result = &mut operation => panic!("failure returned before silent cleanup: {result:?}"),
                        () = async { close_seen.await.unwrap(); } => {}
                    }
                    None
                } else {
                    Some(operation.await.unwrap())
                }
            };
            let settlement = report.settlement.unwrap();
            assert_eq!(
                settlement,
                OperationSettlement {
                    terminal: ReplayTerminalStatus::Failed,
                    at_ns: 100
                }
            );
            if let Some(result) = finished {
                assert_eq!(result.outcome.end_ns, 100);
                assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
                assert!(clock.now_ns() > 100, "silent cleanup consumed virtual time");
            }
            sink.finalize_dispatch_report(&mut report, settlement)
                .unwrap();
            let record = &report.exchange_mut().unwrap().record;
            assert_eq!(record.end_ns, Some(100));
            assert!(
                record
                    .error
                    .as_ref()
                    .unwrap()
                    .message
                    .contains("lost its affinity")
            );
            assert_eq!(record.cancellation_ns, None);
            assert!(
                !metrics.is_response_settled(report.uuid),
                "pre-wire failure is not a received response"
            );
            server_task.abort();
        });
    }
}

#[test]
fn interrupted_nontext_websocket_output_cannot_be_proven_absent() {
    for event in [
        classify_responses_event(
            br#"{"type":"response.reasoning_text.delta","delta":"reason"}"#,
            true,
        )
        .unwrap(),
        classify_realtime_event(
            br#"{"type":"response.output_audio.delta","response_id":"audio","delta":"YWJj"}"#,
            true,
        )
        .unwrap(),
    ] {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        direct_drive_sim_body(clock.clone(), async {
            let (sink, _) = responses_duplex_sink(clock.clone(), Vec::new());
            let uuid = Uuid::from_u128(428);
            let metrics = aiperf_results::metrics::observer::NativeMetricsObserver::new(
                clock,
                0,
                aiperf_core::model::metrics::MetricsConfig::default(),
            );
            metrics.on_arrival(uuid, 0, 1, 1);
            let mut report = pending_report(uuid, false);
            report.native_response = Some(NativeResponseMetadata {
                start_ns: Some(0),
                ..Default::default()
            });
            mark_ws_payload_observed(&mut report, &event);
            let settlement = OperationSettlement {
                terminal: ReplayTerminalStatus::Canceled,
                at_ns: 9,
            };
            sink.finalize_dispatch_report(&mut report, settlement)
                .unwrap();
            assert!(matches!(report.response(), ReportPayload::Unresolved));
            aiperf_core::request_execution::measure::freeze_request_report(
                &metrics,
                &mut report,
                settlement,
            )
            .unwrap();
            let error = aiperf_core::request_execution::measure::complete_request_report(
                &metrics,
                &mut report,
            )
            .await
            .unwrap_err();
            assert_eq!(error, RequestReportError::MissingRequestedResponse);
            assert_eq!(report.settlement, Some(settlement));
        });
    }
}

#[test]
fn interrupted_websocket_report_preserves_only_observed_payload() {
    for partial in [false, true] {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        direct_drive_sim_body(clock.clone(), async {
            let (client, mut server) = duplex_socket_pair().await;
            let (sent, received) = oneshot::channel();
            let server_task = tokio::task::spawn_local(async move {
                let Message::Text(payload) = server.next().await.unwrap().unwrap() else {
                    panic!("application request expected");
                };
                let payload: Value = serde_json::from_str(&payload).unwrap();
                let metadata = payload.get("metadata").cloned().unwrap_or_default();
                if partial {
                    for event in [
                        serde_json::json!({"type":"response.created","response":{"id":"partial","metadata":metadata}}),
                        serde_json::json!({"type":"response.output_text.delta","response_id":"partial","delta":"observed"}),
                    ] {
                        server
                            .send(Message::Text(event.to_string().into()))
                            .await
                            .unwrap();
                    }
                }
                let _ = sent.send(());
                std::future::pending::<()>().await;
            });
            let (sink, reference) = responses_duplex_sink(clock.clone(), vec![client]);
            let turn = responses_turn(reference);
            let uuid = turn.request.uuid;
            let metrics = aiperf_results::metrics::observer::NativeMetricsObserver::new(
                clock.clone(),
                0,
                aiperf_core::model::metrics::MetricsConfig::default(),
            );
            metrics.on_arrival(uuid, 0, 1, 1);
            let mut report = pending_report(uuid, true);
            report.demand.ingest = IngestDemand::Consume;
            let (token_sent, token_seen) = oneshot::channel();
            let token_sent = RefCell::new(Some(token_sent));
            let first = |_| {
                if let Some(sent) = token_sent.borrow_mut().take() {
                    let _ = sent.send(());
                }
            };
            {
                let operation = sink.dispatch_collect(turn, &metrics, &first, &mut report);
                tokio::pin!(operation);
                let witness = async {
                    received.await.unwrap();
                    if partial {
                        token_seen.await.unwrap();
                    }
                };
                tokio::select! {
                    result = &mut operation => panic!("operation completed before interruption: {result:?}"),
                    () = witness => {}
                }
            }
            let scheduled_before_reporting = clock.scheduled_count();
            clock.advance_to(91);
            let settlement = OperationSettlement {
                terminal: ReplayTerminalStatus::Canceled,
                at_ns: 91,
            };
            sink.finalize_dispatch_report(&mut report, settlement)
                .unwrap();
            aiperf_core::request_execution::measure::freeze_request_report(
                &metrics,
                &mut report,
                settlement,
            )
            .unwrap();
            let ready = aiperf_core::request_execution::measure::complete_request_report(
                &metrics,
                &mut report,
            )
            .await
            .unwrap();
            assert_eq!(ready.settlement, settlement);
            let record = ready.exchange.unwrap().record;
            assert_eq!(record.end_ns, Some(91));
            assert_eq!(record.cancellation_ns, Some(91));
            assert!(!record.reusable_connection);
            let ingest = ready.ingest.unwrap();
            assert!(ingest.canceled && !ingest.errored);
            assert_eq!(ingest.end_ns, 91);
            if partial {
                assert_eq!(ready.response.unwrap().flat_response_text, "observed");
                assert!(!record.responses.is_empty());
            } else {
                assert!(ready.response.is_none());
                assert_eq!(
                    ready.receipt.response_capture,
                    aiperf_core::request_execution::dispatch::PayloadReceipt::ObservedAbsent(
                        PayloadAbsenceReason::CanceledWithoutPayload
                    )
                );
                assert!(record.responses.is_empty());
            }
            assert!(sink.last_response_id.borrow().is_empty());
            assert!(sink.idle.borrow().is_empty());
            assert_eq!(clock.scheduled_count(), scheduled_before_reporting);
            server_task.abort();
        });
    }
}

#[test]
fn continuation_injection_failure_closes_checked_out_socket() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    aiperf_core::clock::drive_sim_body(clock.clone(), async {
        let (client, mut server) = duplex_socket_pair().await;
        let server_task = tokio::task::spawn_local(async move {
            let Message::Text(payload) = server.next().await.unwrap().unwrap() else {
                panic!("first turn must reach the peer");
            };
            let payload: Value = serde_json::from_str(&payload).unwrap();
            let metadata = payload.get("metadata").cloned().unwrap_or_default();
            for event in [
                serde_json::json!({"type":"response.created","response":{"id":"resp-first","metadata":metadata}}),
                serde_json::json!({"type":"response.completed","response":{"id":"resp-first","status":"completed","metadata":metadata,
                    "output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}]}}),
            ] {
                server
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .unwrap();
            }
            assert!(
                matches!(server.next().await.unwrap().unwrap(), Message::Close(_)),
                "rejected continuation closes instead of sending another application request"
            );
            match server.flush().await {
                Ok(())
                | Err(
                    tokio_tungstenite::tungstenite::Error::ConnectionClosed
                    | tokio_tungstenite::tungstenite::Error::AlreadyClosed,
                ) => {}
                Err(error) => panic!("close reply failed: {error}"),
            }
        });
        let (mut sink, reference) = responses_duplex_sink(clock.clone(), vec![client]);
        let mut first = responses_turn(reference.clone());
        first.request.is_final_turn = false;
        let result = sink
            .dispatch_reported(first, &TerminalObserver::default(), &|_| {}, None)
            .await
            .unwrap();
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
        assert_eq!(
            sink.last_response_id
                .borrow()
                .get("request")
                .and_then(|head| head.response_id.as_deref()),
            Some("resp-first")
        );
        assert_eq!(
            sink.idle.borrow().len(),
            1,
            "the second turn checks out the first socket"
        );
        sink.token_accounting = Some(RecordTokenAccounting::endpoint(
            Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
            false,
        ));
        let mut second = responses_turn(reference);
        second.request.uuid = Uuid::from_u128(44);
        second.request.body = Some(RequestBody::WebSocket(Arc::new(
            PreparedWsOperation::new(
                [PreparedWsMessage::text(
                    Bytes::from_static(br#"{"type":"response.create","input":"hello"}"#),
                    PreparedWsMessageRole::MeasuredInput,
                )],
                None,
            )
            .with_input_projection(Bytes::from_static(br#"{"input":"hello"}"#)),
        )));
        let observer = InputAccountingObserver::default();
        let error = sink
            .dispatch_reported(second, &observer, &|_| {}, None)
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("continuation could not be injected")
        );
        assert_eq!(*observer.inputs.borrow(), vec![Some(5)]);
        assert!(observer.terminals.borrow().is_empty());
        assert_eq!(
            observer.settlements.get(),
            0,
            "counts-only continuation failure never marks the response settled"
        );
        assert!(sink.idle.borrow().is_empty());
        server_task.await.unwrap();
    });
}

/// A chain head whose served history does not hold the system prompt.
fn head(response_id: &str) -> ResponsesContinuationHead {
    ResponsesContinuationHead {
        response_id: Some(response_id.to_owned()),
        system_prompt_in_stored_history: false,
        system_prompt: None,
    }
}

fn seed_continuations(sink: &WebSocketTransportSink<DuplexSocketProvider>) {
    sink.last_response_id.borrow_mut().extend([
        ("request".into(), head("stale-id")),
        ("other-session".into(), head("live-id")),
    ]);
}

fn assert_only_other_continuation(sink: &WebSocketTransportSink<DuplexSocketProvider>) {
    assert_eq!(
        *sink.last_response_id.borrow(),
        BTreeMap::from([("other-session".into(), head("live-id"))]),
        "session cleanup must remove only its own continuation",
    );
}

#[test]
fn responses_isolated_context_reuses_socket_without_chaining() {
    assert_responses_chaining_policy(false, false);
}

#[test]
fn responses_isolated_context_discards_stale_continuation() {
    assert_responses_chaining_policy(false, true);
}

#[test]
fn responses_live_context_reuses_socket_with_chaining() {
    assert_responses_chaining_policy(true, false);
}

fn assert_responses_chaining_policy(allows_chaining: bool, seed_stale: bool) {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let (client, mut server) = duplex_socket_pair().await;
        let captures = Rc::new(RefCell::new(Vec::<Value>::new()));
        let server_captures = captures.clone();
        let server_task = tokio::task::spawn_local(async move {
            while let Some(message) = server.next().await {
                match message.expect("server receives valid frame") {
                    Message::Text(payload) => {
                        let request: Value = serde_json::from_str(&payload).expect("request JSON");
                        let operation_id = request["metadata"]["_aiperf_ws_operation"].clone();
                        server_captures.borrow_mut().push(request);
                        let response_id = format!("resp-{}", server_captures.borrow().len());
                        for event in [
                            serde_json::json!({
                                "type": "response.created",
                                "response": {"id": response_id, "metadata": {
                                    "_aiperf_ws_operation": operation_id,
                                }},
                            }),
                            serde_json::json!({
                                "type": "response.output_text.delta", "delta": "answer",
                                "item_id": format!("item-{response_id}"),
                                "output_index": 0, "content_index": 0,
                            }),
                            serde_json::json!({
                                "type": "response.completed",
                                "response": {"id": response_id, "status": "completed",
                                    "output": [{"content": [{"text": "answer"}]}]},
                            }),
                        ] {
                            server
                                .send(Message::Text(event.to_string().into()))
                                .await
                                .expect("server sends response");
                        }
                    }
                    Message::Close(_) => {
                        server.flush().await.expect("server replies Close");
                        break;
                    }
                    _ => {}
                }
            }
        });
        let endpoint_id = EndpointId::new("responses").expect("endpoint id");
        let endpoint = EndpointRegistry::builtin()
            .expect("registry")
            .prepare(&endpoint_id, RawEndpointConfig::default())
            .expect("endpoint");
        let mut endpoints = aiperf_core::endpoints::PreparedEndpointTable::new();
        let key = endpoints.push(endpoint).expect("endpoint stored");
        let reference = PreparedEndpointReference { key, endpoint_id };
        let sink = WebSocketTransportSink::with_provider(
            DuplexSocketProvider {
                sockets: RefCell::new(vec![client]),
            },
            sim_clock,
            vec!["ws://duplex.invalid/v1/responses".into()],
            "model".into(),
            crate::transports::http::sink::TransportSinkConfig::default(),
            WebSocketTransportConfig::default(),
            endpoints,
            true,
            Some(RecordTokenAccounting::endpoint(
                Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
                false,
            )),
        )
        .expect("sink builds");
        if seed_stale {
            sink.last_response_id
                .borrow_mut()
                .insert("session".into(), head("stale-id"));
        }
        let observer = TerminalObserver::default();
        let metrics = aiperf_results::metrics::observer::NativeMetricsObserver::new(
            sink.clock.clone(),
            sink.start_ns.get(),
            aiperf_core::model::metrics::MetricsConfig::default(),
        );
        let mut pending_reports = Vec::new();
        for index in 0..3 {
            let input = if allows_chaining && index > 0 {
                serde_json::json!([
                    {"role": "user", "content": "previous question"},
                    {"role": "assistant", "content": "answer"},
                    {"role": "user", "content": format!("question {index}")},
                ])
            } else {
                serde_json::json!([{ "role": "user", "content": format!("question {index}") }])
            };
            let operation = PreparedWsOperation::new(
                [PreparedWsMessage::text(
                    Bytes::from(
                        serde_json::to_vec(&serde_json::json!({
                            "type": "response.create", "model": "model", "input": input,
                        }))
                        .expect("operation JSON"),
                    ),
                    PreparedWsMessageRole::MeasuredInput,
                )],
                None,
            );
            let mut turn = responses_turn(reference.clone());
            turn.runtime_session_id = "session".into();
            turn.request.uuid = Uuid::from_u128(100 + index as u128);
            turn.request.x_correlation_id = Some("session".into());
            turn.request.is_final_turn = index == 2;
            turn.request.body = Some(RequestBody::WebSocket(Arc::new(operation)));
            turn.allows_response_chaining = allows_chaining;
            let mut report = pending_report(turn.request.uuid, true);
            report.demand.ingest = IngestDemand::Snapshot;
            metrics.on_arrival(
                turn.request.uuid,
                0,
                turn.request.input_length,
                turn.request.max_output_tokens,
            );
            let result = sink
                .dispatch_inner(turn, &observer, &|_| {}, None, &mut report)
                .await;
            assert!(
                result.is_ok(),
                "turn {index} fails before wire; captured {} operations: {result:?}",
                captures.borrow().len()
            );
            let result = TestDispatch {
                execution: result.expect("dispatch completes"),
                report,
            };
            assert!(matches!(
                result.report.counts,
                RequestTokenCounts::Pending(_)
            ));
            assert!(
                observer.0.borrow().is_empty(),
                "successors progress before any report terminal"
            );
            assert_eq!(
                sink.idle.borrow().len(),
                1,
                "socket disposition is operation-causal"
            );
            assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(result.outcome.response_text, "answer");
            assert_eq!(result.outcome.completion_tokens, None);
            assert_eq!(
                result.outcome.to_turn_response().client_completion_tokens,
                None
            );
            assert_eq!(captures.borrow().len(), index + 1);
            let captured = captures.borrow()[index].clone();
            if allows_chaining && index > 0 {
                assert_eq!(captured["previous_response_id"], format!("resp-{index}"));
                assert_eq!(
                    captured["input"],
                    serde_json::json!([{
                        "role": "user", "content": format!("question {index}"),
                    }])
                );
            } else {
                assert!(captured.get("previous_response_id").is_none());
                assert_eq!(captured["input"], input);
            }
            assert!(result.exchange().record.reusable_connection);
            if !allows_chaining && index == 1 {
                assert!(
                    sink.last_response_id.borrow().is_empty(),
                    "isolated turn must not retain a live id"
                );
            }
            if seed_stale && index == 0 {
                sink.last_response_id
                    .borrow_mut()
                    .insert("session".into(), head("stale-id"));
            }
            pending_reports.push(result.report);
        }
        for mut report in pending_reports {
            let settlement = report.settlement.unwrap();
            sink.finalize_dispatch_report(&mut report, settlement)
                .unwrap();
            aiperf_core::request_execution::measure::freeze_request_report(
                &metrics,
                &mut report,
                settlement,
            )
            .unwrap();
            let ready = aiperf_core::request_execution::measure::complete_request_report(
                &metrics,
                &mut report,
            )
            .await
            .unwrap();
            assert_eq!(ready.ingest.unwrap().tokens.output, Some(6));
            assert_eq!(
                ready.response.unwrap().model_response.client_output_tokens,
                None
            );
        }
        assert!(observer.0.borrow().is_empty());
        assert!(
            sink.last_response_id.borrow().is_empty(),
            "final turn clears state"
        );
        WorkerSink::shutdown(&sink)
            .await
            .expect("shutdown succeeds");
        server_task.await.expect("server finishes");
    });
}

/// A chained WebSocket Responses turn must not resend `instructions` when the
/// chain's served history already holds the prompt as an input item.
///
/// The oracle suppresses top-level `instructions` across
/// `previous_response_id` when the response being chained onto stored the
/// prompt as an input item; a prompt sent as `instructions` is not stored.
/// Turn 0 here carries the prompt merged into the authored leading `system`
/// item — the shape the endpoint emits when a dataset authored one — so the
/// served history holds it. Turn 1's delta starts at a user item — the authored
/// `system` item is behind the reduction boundary — so the endpoint emits
/// `instructions` again, while the chain still continues turn 0's stored
/// history. The sink must carry the recorded flag onto its own continuation
/// lowering and drop the duplicate prompt.
#[test]
fn responses_chained_turn_does_not_resend_stored_instructions() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let (client, mut server) = duplex_socket_pair().await;
        let captures = Rc::new(RefCell::new(Vec::<Value>::new()));
        let server_captures = captures.clone();
        let server_task = tokio::task::spawn_local(async move {
            while let Some(message) = server.next().await {
                match message.expect("server receives valid frame") {
                    Message::Text(payload) => {
                        let request: Value = serde_json::from_str(&payload).expect("request JSON");
                        let operation_id = request["metadata"]["_aiperf_ws_operation"].clone();
                        server_captures.borrow_mut().push(request);
                        let response_id = format!("resp-{}", server_captures.borrow().len());
                        for event in [
                            serde_json::json!({
                                "type": "response.created",
                                "response": {"id": response_id, "metadata": {
                                    "_aiperf_ws_operation": operation_id,
                                }},
                            }),
                            serde_json::json!({
                                "type": "response.output_text.delta", "delta": "answer",
                                "item_id": format!("item-{response_id}"),
                                "output_index": 0, "content_index": 0,
                            }),
                            serde_json::json!({
                                "type": "response.completed",
                                "response": {"id": response_id, "status": "completed",
                                    "output": [{"content": [{"text": "answer"}]}]},
                            }),
                        ] {
                            server
                                .send(Message::Text(event.to_string().into()))
                                .await
                                .expect("server sends response");
                        }
                    }
                    Message::Close(_) => {
                        server.flush().await.expect("server replies Close");
                        break;
                    }
                    _ => {}
                }
            }
        });
        let (sink, reference) = responses_duplex_sink(sim_clock, vec![client]);
        let make_turn = |body: Value, index: usize, is_final: bool| {
            let operation = PreparedWsOperation::new(
                [PreparedWsMessage::text(
                    Bytes::from(serde_json::to_vec(&body).expect("operation JSON")),
                    PreparedWsMessageRole::MeasuredInput,
                )],
                None,
            );
            let mut turn = responses_turn(reference.clone());
            turn.runtime_session_id = "session".into();
            turn.request.uuid = Uuid::from_u128(200 + index as u128);
            turn.request.x_correlation_id = Some("session".into());
            turn.request.is_final_turn = is_final;
            turn.request.body = Some(RequestBody::WebSocket(Arc::new(operation)));
            turn
        };
        let observer = TerminalObserver::default();
        let first = make_turn(
            serde_json::json!({
                "type": "response.create",
                "model": "model",
                "input": [
                    {"role": "system", "content": "policy\n\nauthored"},
                    {"role": "user", "content": "question 0"},
                ],
            }),
            0,
            false,
        );
        let result = sink
            .dispatch_reported(first, &observer, &|_| {}, None)
            .await
            .expect("turn 0 completes");
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
        let retained = sink
            .last_response_id
            .borrow()
            .get("session")
            .cloned()
            .expect("turn 0 retains a chain head");
        assert_eq!(retained.response_id.as_deref(), Some("resp-1"));
        assert!(
            retained.system_prompt_in_stored_history,
            "a prompt shipped as a leading system input item is served history"
        );
        let second = make_turn(
            serde_json::json!({
                "type": "response.create",
                "model": "model",
                "instructions": "policy",
                "input": [
                    {"role": "user", "content": "question 0"},
                    {"role": "assistant", "content": "answer"},
                    {"role": "user", "content": "question 1"},
                ],
            }),
            1,
            true,
        );
        let result = sink
            .dispatch_reported(second, &observer, &|_| {}, None)
            .await
            .expect("turn 1 completes");
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
        {
            let captured = captures.borrow();
            assert_eq!(captured[1]["previous_response_id"], "resp-1");
            assert!(
                captured[1].get("instructions").is_none(),
                "a chained turn must not resend a prompt the served history already holds: {}",
                captured[1]
            );
            assert_eq!(
                captured[1]["input"],
                serde_json::json!([{"role": "user", "content": "question 1"}])
            );
        }
        assert!(
            sink.last_response_id.borrow().is_empty(),
            "the final turn clears the chain"
        );
        WorkerSink::shutdown(&sink)
            .await
            .expect("shutdown succeeds");
        server_task.await.expect("server finishes");
    });
}

/// Authored continuation intent on the real WebSocket execution path. With no
/// head, an authored id selects the chain, reduces to the newest turn, and
/// restores the configured prompt. A live head then wins over an authored id
/// and over an authored `null` (seed-and-progress), and each
/// chained turn resends the retained prompt as `instructions`.
#[test]
fn responses_authored_identity_controls_emitted_websocket_operations() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let (client, mut server) = duplex_socket_pair().await;
        let captures = Rc::new(RefCell::new(Vec::<Value>::new()));
        let server_captures = captures.clone();
        let server_task = tokio::task::spawn_local(async move {
            while let Some(message) = server.next().await {
                match message.expect("server receives valid frame") {
                    Message::Text(payload) => {
                        let request: Value = serde_json::from_str(&payload).expect("request JSON");
                        let operation_id = request["metadata"]["_aiperf_ws_operation"].clone();
                        server_captures.borrow_mut().push(request);
                        let response_id = format!("resp-{}", server_captures.borrow().len());
                        for event in [
                            serde_json::json!({
                                "type": "response.created",
                                "response": {"id": response_id, "metadata": {
                                    "_aiperf_ws_operation": operation_id,
                                }},
                            }),
                            serde_json::json!({
                                "type": "response.output_text.delta", "delta": "answer",
                                "item_id": format!("item-{response_id}"),
                                "output_index": 0, "content_index": 0,
                            }),
                            serde_json::json!({
                                "type": "response.completed",
                                "response": {"id": response_id, "status": "completed",
                                    "output": [{"content": [{"text": "answer"}]}]},
                            }),
                        ] {
                            server
                                .send(Message::Text(event.to_string().into()))
                                .await
                                .expect("server sends response");
                        }
                    }
                    Message::Close(_) => {
                        server.flush().await.expect("server replies Close");
                        break;
                    }
                    _ => {}
                }
            }
        });
        let (sink, reference) = responses_duplex_sink(sim_clock, vec![client]);
        let make_turn =
            |body: Value, historical_prompt: Option<&'static str>, index: usize, is_final: bool| {
                let mut boundary =
                    aiperf_core::model::exchange::endpoint::CurrentTurnBoundary::new(1);
                boundary.historical_system_prompt =
                    historical_prompt.map(|prompt| Bytes::from_static(prompt.as_bytes()));
                let operation = PreparedWsOperation::new(
                    [PreparedWsMessage::text(
                        Bytes::from(serde_json::to_vec(&body).expect("operation JSON")),
                        PreparedWsMessageRole::MeasuredInput,
                    )],
                    None,
                )
                .with_current_turn_boundary(boundary);
                let mut turn = responses_turn(reference.clone());
                turn.runtime_session_id = "session".into();
                turn.request.uuid = Uuid::from_u128(300 + index as u128);
                turn.request.x_correlation_id = Some("session".into());
                turn.request.is_final_turn = is_final;
                turn.request.body = Some(RequestBody::WebSocket(Arc::new(operation)));
                turn
            };
        let observer = TerminalObserver::default();
        let turns = [
            // Headless authored id: chains onto it, reduces to the newest turn,
            // restores the configured prompt, and seeds the live head.
            make_turn(
                serde_json::json!({
                    "type": "response.create", "model": "model",
                    "previous_response_id": "resp-authored",
                    "input": [
                        {"role": "user", "content": "question 0"},
                        {"role": "assistant", "content": "answer"},
                        {"role": "user", "content": "question 1"},
                    ],
                }),
                Some("PREFIX"),
                0,
                false,
            ),
            // The live head wins over another authored id; the retained prompt
            // is inherited because this boundary carries none of its own.
            make_turn(
                serde_json::json!({
                    "type": "response.create", "model": "model",
                    "previous_response_id": "resp-other",
                    "input": [
                        {"role": "user", "content": "question 0"},
                        {"role": "assistant", "content": "answer"},
                        {"role": "user", "content": "question 1"},
                        {"role": "assistant", "content": "answer"},
                        {"role": "user", "content": "question 2"},
                    ],
                }),
                None,
                1,
                false,
            ),
            // The live head also wins over an authored null.
            make_turn(
                serde_json::json!({
                    "type": "response.create", "model": "model",
                    "previous_response_id": null,
                    "input": [
                        {"role": "user", "content": "question 0"},
                        {"role": "assistant", "content": "answer"},
                        {"role": "user", "content": "question 1"},
                        {"role": "assistant", "content": "answer"},
                        {"role": "user", "content": "question 2"},
                        {"role": "assistant", "content": "answer"},
                        {"role": "user", "content": "question 3"},
                    ],
                }),
                None,
                2,
                true,
            ),
        ];
        for (index, turn) in turns.into_iter().enumerate() {
            let result = sink
                .dispatch_reported(turn, &observer, &|_| {}, None)
                .await
                .unwrap_or_else(|error| panic!("turn {index} dispatches: {error:#}"));
            assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
            if index == 0 {
                assert_eq!(
                    sink.last_response_id
                        .borrow()
                        .get("session")
                        .and_then(|head| head.response_id.clone()),
                    Some("resp-1".to_owned()),
                    "the headless authored turn seeds the live head"
                );
            }
        }
        {
            let captured = captures.borrow();
            assert_eq!(captured.len(), 3);
            for (index, (previous, newest)) in [
                ("resp-authored", "question 1"),
                ("resp-1", "question 2"),
                ("resp-2", "question 3"),
            ]
            .into_iter()
            .enumerate()
            {
                let event = &captured[index];
                assert_eq!(event["previous_response_id"], previous, "{event}");
                assert_eq!(event["instructions"], "PREFIX", "{event}");
                assert_eq!(
                    event["input"],
                    serde_json::json!([{"role": "user", "content": newest}]),
                    "{event}"
                );
            }
        }
        assert!(
            sink.last_response_id.borrow().is_empty(),
            "the final turn clears the chain"
        );
        WorkerSink::shutdown(&sink)
            .await
            .expect("shutdown succeeds");
        server_task.await.expect("server finishes");
    });
}

fn realtime_continuation(reference: PreparedEndpointReference) -> PreparedTurn {
    let operation = PreparedWsOperation::new(
        [
            PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"next"}]}}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            ),
            PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","response":{"modalities":["text"]}}"#,
                ),
                PreparedWsMessageRole::Control,
            ),
        ],
        None,
    )
    .requiring_affinity_state();
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "session".to_owned(),
        responses_continuation_keys: None,
        request: aiperf_core::request_execution::dispatch::Request {
            uuid: Uuid::from_u128(42),
            input_length: 1,
            max_output_tokens: 1,
            prompt_text: None,
            body: Some(RequestBody::WebSocket(Arc::new(operation))),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: Some("session".to_owned()),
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
        model: "model".to_owned(),
        endpoint: PreparedEndpointBinding::Prepared(reference),
        endpoint_aware: true,
        allows_response_chaining: true,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
    }
}

#[test]
fn selected_url_preserves_repeated_base_pairs_and_drops_the_fragment() {
    let (sink, _) = responses_sink(
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        "ws://example.test/v1/responses?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/#fragment"
            .into(),
    );

    let selected = sink
        .selected_url(
            None,
            None,
            &aiperf_core::model::exchange::query::QueryParams::new(),
        )
        .expect("base URL selects");

    assert_eq!(
        selected.as_str(),
        "ws://example.test/v1/responses?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw%2F"
    );
}

#[test]
fn selected_url_parse_errors_redact_url_credentials() {
    let (sink, _) = responses_sink(
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        "ws://user:pass@example.test:99999/v1/responses?api_key=query-secret#fragment".into(),
    );

    let error = sink
        .selected_url(
            None,
            None,
            &aiperf_core::model::exchange::query::QueryParams::new(),
        )
        .expect_err("invalid port fails URL parsing");
    let diagnostic = format!("{error:#}");

    assert!(!diagnostic.contains("user:pass"), "{diagnostic}");
    assert!(!diagnostic.contains("query-secret"), "{diagnostic}");
    assert!(diagnostic.contains("ws://<redacted>@"), "{diagnostic}");
    assert!(diagnostic.contains("api_key=<redacted>"), "{diagnostic}");
}

#[test]
fn fallback_url_preserves_authority_and_path() {
    assert_eq!(
        websocket_fallback_url("wss://example.test/v1/responses?x=1").expect("URL maps"),
        "https://example.test/v1/responses?x=1"
    );
}

#[test]
fn fallback_url_preserves_the_raw_userinfo_marker() {
    // On the fallback seam: the swap is
    // textual, so the fully empty `:@` marker the url crate's parser
    // discards survives to the derivation — and percent-escapes are never
    // normalized by a reparse.
    assert_eq!(
        websocket_fallback_url("ws://:@127.0.0.1:9999/v1/responses").expect("URL maps"),
        "http://:@127.0.0.1:9999/v1/responses"
    );
    assert_eq!(
        websocket_fallback_url("wss://us%C3%A9r:p@example.test/x").expect("URL maps"),
        "https://us%C3%A9r:p@example.test/x"
    );
}

#[test]
fn rotation_happens_before_the_sixty_minute_service_limit() {
    const { assert!(SOCKET_ROTATION_NS < SOCKET_SERVICE_LIMIT_NS) };
    assert_eq!(SOCKET_ROTATION_NS, 55 * 60 * 1_000_000_000);
    assert_eq!(SOCKET_SERVICE_LIMIT_NS, 60 * 60 * 1_000_000_000);
}

#[test]
fn unmatched_affinity_socket_is_evicted_only_at_pool_capacity() {
    assert!(!socket_pool_requires_eviction(1, 3));
    assert!(!socket_pool_requires_eviction(3, 3));
    assert!(socket_pool_requires_eviction(4, 3));
}

#[test]
fn timed_out_affinity_waiter_does_not_leak_the_gate() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(clock.clone(), async {
        let clock: Rc<dyn Clock> = clock;
        let gates = RefCell::new(BTreeMap::new());
        let gate = Rc::new(Semaphore::new(1));
        gates
            .borrow_mut()
            .insert("session".to_owned(), gate.clone());
        let owner_cleanup = AffinityGateCleanup {
            gates: &gates,
            affinity_key: "session",
            gate: gate.clone(),
        };
        let owner = gate.acquire().await.expect("owner acquires affinity");

        let waiter_gate = gate.clone();
        let waiter_cleanup = AffinityGateCleanup {
            gates: &gates,
            affinity_key: "session",
            gate: waiter_gate.clone(),
        };
        let result = acquire_before_deadline(
            waiter_gate.as_ref(),
            clock.clone(),
            Some(clock.now_ns().saturating_add(1_000_000)),
        )
        .await;
        assert!(result.is_err(), "waiter must reach its Clock deadline");
        assert_eq!(clock.now_ns(), 1_000_000);
        drop(result);
        drop(waiter_cleanup);
        drop(waiter_gate);
        assert_eq!(gates.borrow().len(), 1, "owner still owns the gate");

        drop(owner);
        drop(owner_cleanup);
        assert!(gates.borrow().is_empty(), "last owner removes the gate");
    });
}

/// A test provider handing out one pre-upgraded socket per connect.
///
/// The sink keeps its own retry, deadline, affinity, and rotation policy
/// above this seam; only the carrier changes. Sockets are pre-upgraded
/// because the upgrade needs the server half driven concurrently, which
/// the shared `DuplexDialer` deliberately leaves to the caller.
struct DuplexSocketProvider {
    sockets: RefCell<Vec<tokio_tungstenite::WebSocketStream<tokio::io::DuplexStream>>>,
}

#[async_trait(?Send)]
impl SocketProvider for DuplexSocketProvider {
    type Socket = tokio_tungstenite::WebSocketStream<tokio::io::DuplexStream>;

    async fn connect(
        &self,
        _url: &Url,
        _headers: &aiperf_core::model::exchange::headers::HeaderList,
        _client: &aiperf_core::transport_http_wire::config::ClientConfig,
        _websocket: WebSocketConfig,
        _clock: Rc<dyn Clock>,
        _deadline_ns: Option<i64>,
    ) -> std::result::Result<Self::Socket, ConnectFailure> {
        self.sockets
            .borrow_mut()
            .pop()
            .ok_or_else(|| ConnectFailure::closed("test provider is out of duplex sockets"))
    }
}

/// Worker shutdown sends Close for each idle socket and waits for the
/// peer's reciprocal Close rather than only flushing its own frame.
///
/// "Waits" is asserted as a causal fact at a virtual instant: the shutdown
/// future is still pending after the peer received Close and before it
/// replies, and completes once the reply is released.
#[test]
fn worker_shutdown_sends_close_for_every_idle_socket() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let (client, mut server) = duplex_socket_pair().await;
        let (close_seen, close_result) = oneshot::channel();
        let (allow_reply, reply_allowed) = oneshot::channel();
        tokio::task::spawn_local(async move {
            let is_close = matches!(server.next().await, Some(Ok(Message::Close(_))));
            let _ = close_seen.send(is_close);
            reply_allowed.await.expect("test releases reciprocal close");
            server
                .flush()
                .await
                .expect("server flushes reciprocal Close");
        });

        let clock: Rc<dyn Clock> = sim_clock.clone();
        let url = Url::parse("ws://duplex.invalid/v1/responses").expect("test URL is valid");
        let sink = WebSocketTransportSink::with_provider(
            DuplexSocketProvider {
                sockets: RefCell::new(Vec::new()),
            },
            clock,
            vec![url.to_string()],
            "model".to_owned(),
            crate::transports::http::sink::TransportSinkConfig::default(),
            WebSocketTransportConfig::default(),
            aiperf_core::endpoints::PreparedEndpointTable::new(),
            false,
            None,
        )
        .expect("test sink builds");
        sink.idle.borrow_mut().push(CachedSocket {
            affinity_key: None,
            url: url.to_string(),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            connected_ns: sink.clock.now_ns(),
            retained_ns: sink.clock.now_ns(),
            socket: client,
        });

        let shutdown = WorkerSink::shutdown(&sink);
        tokio::pin!(shutdown);
        let has_close = tokio::select! {
            result = &mut shutdown => panic!(
                "shutdown completed before reciprocal Close was allowed: {result:?}"
            ),
            is_close = close_result => is_close.expect("server reports close"),
        };
        assert!(has_close, "the peer must have received the Close frame");

        // The peer has Close and has not replied. Every task is parked, so
        // the driver would advance the clock rather than poll again: the
        // shutdown is genuinely blocked on the reply, not merely slow.
        assert!(
            futures::poll!(&mut shutdown).is_pending(),
            "shutdown must wait for the reciprocal Close rather than only flush its own frame"
        );

        allow_reply.send(()).expect("test releases server reply");
        shutdown.await.expect("worker shutdown succeeds");
        assert!(sink.idle.borrow().is_empty());
    });
}

/// Upgrade an in-memory duplex pair into a client socket and a server
/// socket, both driven under the caller's `LocalSet`.
///
/// The deterministic counterpart to a `TcpListener` + `accept_async` pair.
/// `tokio::io::duplex` is the only carrier that works under the virtual
/// driver, which polls its body in a raw loop and so never ticks the OS IO
/// reactor; a registered socket would hang. Nothing here is `Send`, which
/// is also why the server half is driven with `spawn_local` rather than
/// through the mock server's `Send`-bounded axum upgrade route.
async fn duplex_socket_pair() -> (
    tokio_tungstenite::WebSocketStream<tokio::io::DuplexStream>,
    tokio_tungstenite::WebSocketStream<tokio::io::DuplexStream>,
) {
    let (client_io, server_io) = aiperf_core::transport_sdk::dial::DuplexDialer::pair();
    let server = tokio::task::spawn_local(async move {
        accept_async(server_io)
            .await
            .expect("server upgrades the duplex client")
    });
    let url = Url::parse("ws://duplex.invalid/v1/responses").expect("test URL is valid");
    let request = crate::transport::websocket_wire::connector::request(
        &url,
        &aiperf_core::model::exchange::headers::HeaderList::new(),
    )
    .expect("upgrade request builds");
    let client = crate::transport::websocket_wire::connector::connect_over_stream(
        client_io,
        request,
        WebSocketConfig::default(),
    )
    .await
    .expect("client upgrades over the duplex pair");
    (client, server.await.expect("server upgrade task completes"))
}

/// A peer that receives the Close frame and never answers cannot hold the
/// handshake past its deadline.
///
/// The deadline is asserted as an exact virtual instant rather than
/// wrapped in a real `tokio::time::timeout`: the whole point is when the
/// handshake gives up, and a real timeout would only prove it happened
/// sometime inside a wall-clock window that depends on host load.
#[test]
fn close_handshake_stops_at_the_clock_deadline_when_peer_is_silent() {
    const CLOSE_DEADLINE_NS: i64 = 20_000_000;

    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    let (is_close_seen, elapsed_ns) = direct_drive_sim_body(sim_clock.clone(), async {
        let (client, mut server) = duplex_socket_pair().await;
        let (close_seen, close_result) = oneshot::channel();
        tokio::task::spawn_local(async move {
            let is_close = matches!(server.next().await, Some(Ok(Message::Close(_))));
            let _ = close_seen.send(is_close);
            // Silent from here: the client's deadline is the only thing
            // that can end the handshake.
            std::future::pending::<()>().await;
        });

        let clock: Rc<dyn Clock> = sim_clock.clone();
        let started_ns = clock.now_ns();
        let deadline_ns = started_ns.saturating_add(CLOSE_DEADLINE_NS);
        close_socket(client, clock.clone(), Some(deadline_ns)).await;
        (
            close_result
                .await
                .expect("server reports whether it received Close"),
            clock.now_ns() - started_ns,
        )
    });
    assert!(is_close_seen, "the peer must have received the Close frame");
    assert_eq!(
        elapsed_ns, CLOSE_DEADLINE_NS,
        "a silent peer must hold the handshake exactly to its deadline, no longer"
    );
}

/// A response observer that never drains must not suspend the socket's own
/// control traffic or its operation deadline: the Pong still goes out and
/// the deadline still fires.
///
/// The deadline is asserted as an exact virtual instant, not a wall-clock
/// bound racing real socket IO.
#[test]
fn stalled_response_observer_does_not_suspend_pong_or_operation_deadline() {
    const OPERATION_DEADLINE_NS: i64 = 50_000_000;

    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    let (failure_kind, has_pong, elapsed_ns) = direct_drive_sim_body(sim_clock.clone(), async {
        let (client, mut server) = duplex_socket_pair().await;
        let (pong_seen, pong_result) = oneshot::channel();
        tokio::task::spawn_local(async move {
            loop {
                match server.next().await {
                    Some(Ok(Message::Text(_))) => break,
                    Some(Ok(_)) => {}
                    Some(Err(error)) => panic!("server read failed: {error}"),
                    None => panic!("client closed before its application message"),
                }
            }
            server
                .send(Message::Ping(Bytes::from_static(b"observer")))
                .await
                .expect("server sends Ping");
            let has_pong = loop {
                match server.next().await {
                    Some(Ok(Message::Pong(payload))) => {
                        break payload == Bytes::from_static(b"observer");
                    }
                    Some(Ok(_)) => {}
                    Some(Err(_)) | None => break false,
                }
            };
            let _ = pong_seen.send(has_pong);
            std::future::pending::<()>().await;
        });

        let clock: Rc<dyn Clock> = sim_clock.clone();
        let operation = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(br#"{"type":"response.create"}"#),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let started_ns = clock.now_ns();
        let mut driver = SocketOperationDriver::start(
            client,
            clock.clone(),
            &operation,
            ApplicationQueueLimits::new(1, 64),
            DriverTiming {
                deadline_ns: Some(started_ns.saturating_add(OPERATION_DEADLINE_NS)),
                rotation_deadline_ns: started_ns.saturating_add(1_000_000_000),
                ping_interval_ns: 1_000_000_000,
                stream_idle_timeout_ns: 1_000_000_000,
                cancel_after_ns: None,
            },
            64,
        )
        .expect("driver starts");
        while !matches!(driver.next().await.unwrap(), DriverEvent::Flushed { .. }) {}
        let mut pending = Some(
            aiperf_core::model::exchange::endpoint_models::ParsedResponse {
                perf_ns: 1,
                data: None,
                usage: None,
                sources: None,
                ..Default::default()
            },
        );
        let failure = next_while_delivering_response(
            &mut driver,
            &mut pending,
            Some(&StalledResponseObserver),
            &TurnOperationState::default(),
        )
        .await
        .expect_err("operation deadline must remain live");
        let has_pong = pong_result.await.expect("server observes control progress");
        (failure.kind, has_pong, clock.now_ns() - started_ns)
    });

    assert_eq!(failure_kind, ErrorKind::Timeout);
    assert!(has_pong, "the server must have received the Pong");
    assert_eq!(
        elapsed_ns, OPERATION_DEADLINE_NS,
        "the operation deadline must fire at exactly its authored instant"
    );
}

fn parsed_response(
    data: Option<aiperf_core::model::exchange::endpoint_models::ResponseData>,
    prompt_token_ids: Option<Vec<u32>>,
) -> aiperf_core::model::exchange::endpoint_models::ParsedResponse {
    aiperf_core::model::exchange::endpoint_models::ParsedResponse {
        perf_ns: 1,
        data,
        usage: None,
        sources: None,
        output_token_ids: None,
        prompt_token_ids,
    }
}

/// The `return_token_ids` retention guards make frames that carry no data
/// parse into a data-less `ParsedResponse`. The delivery slot holds one
/// occupant, so admitting those would fail the trial outright.
#[test]
fn data_less_parsed_responses_never_occupy_the_delivery_slot() {
    let mut pending = None;

    for _ in 0..2 {
        let admitted = offer_parsed_response(
            &mut pending,
            Some(parsed_response(None, Some(vec![11, 12]))),
        );
        assert!(
            admitted.is_ok(),
            "a token-id-only frame must not fail the attempt"
        );
        assert!(pending.is_none(), "the slot must stay free");
    }

    // A real response still claims the slot, and a second one still fails.
    let text = || {
        Some(
            aiperf_core::model::exchange::endpoint_models::ResponseData::Text {
                text: "hi".to_string(),
            },
        )
    };
    assert!(offer_parsed_response(&mut pending, Some(parsed_response(text(), None))).is_ok());
    assert!(pending.is_some());
    let failure = offer_parsed_response(&mut pending, Some(parsed_response(text(), None)))
        .err()
        .map(|failure| failure.kind);
    assert_eq!(failure, Some(ErrorKind::Protocol));
}

#[test]
fn driver_fallback_reasons_map_to_closed_transport_facts() {
    assert_eq!(
        transport_fallback_reason(FallbackReason::NetworkConnect),
        TransportFallbackReason::NetworkConnect
    );
    assert_eq!(
        transport_fallback_reason(FallbackReason::NetworkConnect).as_str(),
        "network_connect"
    );
    assert_eq!(
        transport_fallback_reason(FallbackReason::UnsupportedUpgrade),
        TransportFallbackReason::UnsupportedUpgrade
    );
    assert_eq!(
        transport_fallback_reason(FallbackReason::UnsupportedUpgrade).as_str(),
        "unsupported_upgrade"
    );
}

#[test]
fn cancellation_has_canceled_terminal_and_raw_timestamp() {
    assert_eq!(
        failure_terminal(ErrorKind::Cancelled),
        ReplayTerminalStatus::Canceled
    );
    assert_eq!(
        cancellation_timestamp(ReplayTerminalStatus::Canceled, 42),
        Some(42)
    );
    assert_eq!(
        failure_terminal(ErrorKind::Timeout),
        ReplayTerminalStatus::Failed
    );
    assert_eq!(
        cancellation_timestamp(ReplayTerminalStatus::Failed, 42),
        None
    );
    let mut raw_record = RequestRecord::started(1);
    raw_record.cancellation_ns = cancellation_timestamp(ReplayTerminalStatus::Canceled, 42);
    assert!(raw_record.was_cancelled());
}

#[test]
fn late_unattributed_frame_retries_only_before_facts_on_reused_socket() {
    let operation = PreparedWsOperation::new(
        [PreparedWsMessage::text(
            Bytes::from_static(br#"{"type":"response.create"}"#),
            PreparedWsMessageRole::MeasuredInput,
        )],
        None,
    );
    let correlated = correlate_operation(
        &operation,
        WebSocketDialect::Responses,
        "new-turn",
        WebSocketCorrelation::None,
    )
    .unwrap();
    let mut state = TurnOperationState::new(correlated.correlation(), true);
    for (reused, mode, expected) in [
        (true, WebSocketCorrelation::None, true),
        (false, WebSocketCorrelation::None, false),
        (true, WebSocketCorrelation::Marker, false),
    ] {
        let failure = AttemptFailure::from_attribution(
            anyhow!("late post-terminal frame"),
            &state,
            reused,
            mode,
        );
        assert_eq!(failure.can_retry, expected);
    }
    let created = classify_responses_event(
        &Bytes::from_static(br#"{"type":"response.created","response":{"id":"current"}}"#),
        true,
    )
    .unwrap();
    state.on_correlated_event(&created, 1).unwrap();
    assert!(
        !AttemptFailure::from_attribution(
            anyhow!("protocol failure after response.created"),
            &state,
            true,
            WebSocketCorrelation::None,
        )
        .can_retry
    );
}

#[test]
fn raw_operation_capture_preserves_every_message_and_role() {
    let operation = PreparedWsOperation::new(
        [
            PreparedWsMessage::text(
                Bytes::from_static(br#"{"type":"conversation.item.create"}"#),
                PreparedWsMessageRole::MeasuredInput,
            ),
            PreparedWsMessage::text(
                Bytes::from_static(br#"{"type":"response.create"}"#),
                PreparedWsMessageRole::Control,
            ),
        ],
        None,
    );
    let captured: Value = serde_json::from_slice(
        &operation
            .to_artifact_bytes()
            .expect("operation capture serializes"),
    )
    .expect("operation capture is JSON");
    assert_eq!(captured["transport"], "websocket");
    assert_eq!(captured["messages"].as_array().map(Vec::len), Some(2));
    assert_eq!(captured["messages"][0]["role"], "measured_input");
    assert_eq!(captured["messages"][1]["role"], "control");
}

#[test]
fn retry_raw_capture_discards_every_abandoned_attempt_fact() {
    let mut record = RequestRecord::started(10);
    record.recv_start_ns = Some(20);
    record.status = Some(101);
    record.responses.push(Response::Text(TextResponse {
        perf_ns: 20,
        body: Bytes::from_static(br#"{"type":"ignored"}"#),
        text: r#"{"type":"ignored"}"#.to_owned(),
        content_type: Some("application/json".to_owned()),
    }));
    record.error = Some(ErrorDetails::other("abandoned"));

    reset_record_for_retry(&mut record);

    assert_eq!(record.recv_start_ns, None);
    assert_eq!(record.status, None);
    assert!(record.responses.is_empty());
    assert_eq!(record.error, None);
}

#[test]
fn dispatcher_advertises_live_response_streaming() {
    let sink = WebSocketTransportSink::new(
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        vec!["ws://127.0.0.1:1".to_owned()],
        "model".to_owned(),
        crate::transports::http::sink::TransportSinkConfig::default(),
        WebSocketTransportConfig::default(),
        aiperf_core::endpoints::PreparedEndpointTable::new(),
        false,
        None,
    )
    .expect("test sink builds");

    assert!(Dispatcher::supports_response_streaming(&sink));
}

#[test]
fn counts_only_replay_error_keeps_pending_inputs_without_response_witness() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let (mut sink, reference) = responses_sink(clock, "ws://127.0.0.1:9".into());
    sink.token_accounting = Some(RecordTokenAccounting::endpoint(
        Arc::new(CharacterTokenizer),
        false,
    ));
    let endpoint: Arc<dyn PreparedEndpoint> = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &EndpointId::new("responses").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap()
        .into();
    let turn = responses_turn(reference);
    let operation = PreparedWsOperation::new(
        [
            aiperf_core::model::exchange::endpoint::PreparedWsMessage::text(
                Bytes::from_static(b"[]"),
                PreparedWsMessageRole::MeasuredInput,
            ),
        ],
        None,
    )
    .with_input_projection(Bytes::from_static(br#"{"input":"hello"}"#));
    let mut report = pending_report(turn.request.uuid, true);
    assert!(
        sink.full_history_replay(&turn.request, &operation, endpoint.clone(), &mut report)
            .is_err()
    );
    assert!(matches!(report.counts, RequestTokenCounts::Pending(_)));
    assert_eq!(
        report.settlement.unwrap().terminal,
        ReplayTerminalStatus::Failed
    );
    assert!(report.native_response.is_none());
    assert!(!report.control.unwrap().context_overflow);
    assert!(matches!(
        report.response(),
        ReportPayload::ProvenAbsent(PayloadAbsenceReason::NoResponseProduced)
    ));
}

#[test]
fn dispatcher_enrollment_does_not_enable_websocket_graphs() {
    let execution = WebSocketNativeExecution::new(WebSocketTransportConfig::default());
    let result = execution.build_graph_dispatcher(
        Rc::new(aiperf_core::clock::SimClock::new()),
        0,
        &["ws://unused.invalid".into()],
        "fixture",
        Some(RecordTokenAccounting::endpoint(
            Arc::new(CharacterTokenizer),
            false,
        )),
        crate::request::turn_execution::ExecutionTransportPolicy::default(),
        None,
        Rc::new(aiperf_core::endpoints::PreparedEndpointTable::new()),
    );
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("does not support graph execution")
    );
}

#[test]
fn tungstenite_buffer_reserves_frame_header_and_control_capacity() {
    let config = WebSocketTransportConfig {
        max_queued_bytes: 1_048_576,
        max_frame_bytes: 1_048_576,
        ..WebSocketTransportConfig::default()
    };
    let sink = WebSocketTransportSink::new(
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        vec!["ws://127.0.0.1:1".to_owned()],
        "model".to_owned(),
        crate::transports::http::sink::TransportSinkConfig::default(),
        config,
        aiperf_core::endpoints::PreparedEndpointTable::new(),
        false,
        None,
    )
    .expect("test sink builds");
    let tungstenite = sink.websocket_config();

    assert!(
        tungstenite.max_write_buffer_size >= 1_048_576 + 14 + 131,
        "a maximum client data frame and one maximum control frame must fit together"
    );
}

/// A duplex socket whose inbound frame number `held_frame` stays unreadable
/// until `release_after_ns` past the first outbound frame's send instant.
///
/// The peer writes every frame at once; readiness of the held frame is a pure
/// function of the clock, so a race against a timer due on the same instant is
/// deterministic.
struct ClockGatedSocket {
    inner: tokio_tungstenite::WebSocketStream<tokio::io::DuplexStream>,
    clock: Rc<dyn Clock>,
    held_frame: usize,
    release_after_ns: i64,
    sent_ns: Option<i64>,
    frames_read: usize,
    release: Option<std::pin::Pin<Box<dyn std::future::Future<Output = ()>>>>,
}

impl futures::Stream for ClockGatedSocket {
    type Item = std::result::Result<Message, tokio_tungstenite::tungstenite::Error>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        if this.frames_read == this.held_frame {
            let Some(sent_ns) = this.sent_ns else {
                return Poll::Pending;
            };
            let release_at_ns = sent_ns.saturating_add(this.release_after_ns);
            if this.clock.now_ns() < release_at_ns {
                let clock = this.clock.clone();
                let release = this
                    .release
                    .get_or_insert_with(|| clock.sleep_until(release_at_ns));
                let _ = std::future::Future::poll(release.as_mut(), context);
                return Poll::Pending;
            }
        }
        let item = this.inner.poll_next_unpin(context);
        if matches!(item, Poll::Ready(Some(_))) {
            this.frames_read += 1;
        }
        item
    }
}

impl futures::Sink<Message> for ClockGatedSocket {
    type Error = tokio_tungstenite::tungstenite::Error;

    fn poll_ready(
        mut self: std::pin::Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::result::Result<(), Self::Error>> {
        std::pin::Pin::new(&mut self.inner).poll_ready(context)
    }

    fn start_send(
        mut self: std::pin::Pin<&mut Self>,
        message: Message,
    ) -> std::result::Result<(), Self::Error> {
        if self.sent_ns.is_none() {
            self.sent_ns = Some(self.clock.now_ns());
        }
        std::pin::Pin::new(&mut self.inner).start_send(message)
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::result::Result<(), Self::Error>> {
        std::pin::Pin::new(&mut self.inner).poll_flush(context)
    }

    fn poll_close(
        mut self: std::pin::Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::result::Result<(), Self::Error>> {
        std::pin::Pin::new(&mut self.inner).poll_close(context)
    }
}

struct ClockGatedSocketProvider(RefCell<Option<ClockGatedSocket>>);

#[async_trait(?Send)]
impl SocketProvider for ClockGatedSocketProvider {
    type Socket = ClockGatedSocket;

    async fn connect(
        &self,
        _url: &Url,
        _headers: &aiperf_core::model::exchange::headers::HeaderList,
        _client: &aiperf_core::transport_http_wire::config::ClientConfig,
        _websocket: WebSocketConfig,
        _clock: Rc<dyn Clock>,
        _deadline_ns: Option<i64>,
    ) -> std::result::Result<Self::Socket, ConnectFailure> {
        self.0
            .borrow_mut()
            .take()
            .ok_or_else(|| ConnectFailure::closed("test provider has one gated socket"))
    }
}

const TIE_CANCEL_AFTER_NS: i64 = 100;

/// Dispatch one Responses turn with configured cancellation armed at
/// `TIE_CANCEL_AFTER_NS` after send, whose terminal frame becomes readable
/// `terminal_after_ns` after send. Returns the settled terminal and record
/// error kind.
fn dispatch_with_terminal_after(
    terminal_after_ns: i64,
) -> (ReplayTerminalStatus, Option<ErrorKind>) {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let (client, mut server) = duplex_socket_pair().await;
        let server_task = tokio::task::spawn_local(async move {
            let Message::Text(payload) = server.next().await.expect("request").expect("frame")
            else {
                panic!("expected application request");
            };
            let request: Value = serde_json::from_str(&payload).expect("request JSON");
            let metadata = request["metadata"].clone();
            for event in [
                serde_json::json!({"type":"response.created","response":{"id":"resp-tie","metadata":metadata}}),
                serde_json::json!({"type":"response.completed","response":{"id":"resp-tie","status":"completed","metadata":metadata,
                    "output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}]}}),
            ] {
                server
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .expect("response sent");
            }
            if let Some(Ok(Message::Close(_))) = server.next().await {
                let _ = server.flush().await;
            }
        });
        let clock: Rc<dyn Clock> = sim_clock.clone();
        let provider = ClockGatedSocketProvider(RefCell::new(Some(ClockGatedSocket {
            inner: client,
            clock: clock.clone(),
            held_frame: 1,
            release_after_ns: terminal_after_ns,
            sent_ns: None,
            frames_read: 0,
            release: None,
        })));
        let (sink, reference) = responses_provider_sink(clock, provider);
        let responses = ParsedResponseCollector::default();
        let mut turn = responses_turn(reference);
        turn.request.cancel_after_ns = Some(TIE_CANCEL_AFTER_NS);
        let dispatch = sink
            .dispatch_reported(
                turn,
                &TerminalObserver::default(),
                &|_| {},
                Some(&responses),
            )
            .await
            .expect("a configured cancellation settles as a transport result");
        drop(sink);
        server_task.abort();
        (
            dispatch.execution.outcome.terminal,
            dispatch.report.error_details.map(|error| error.kind),
        )
    })
}

/// The request-execution contract's live exact-tie rule end to end: a
/// terminal readable on the configured cancellation's exact deadline instant
/// completes the request, and reuniting the socket on that same instant does
/// not rewrite it as cancelled.
#[test]
fn websocket_terminal_on_the_exact_cancellation_deadline_completes() {
    assert_eq!(
        dispatch_with_terminal_after(TIE_CANCEL_AFTER_NS),
        (ReplayTerminalStatus::Completed, None)
    );
}

/// One nanosecond later the terminal is still parked when the configured
/// cancellation fires, so the request ends with the cancellation error. The
/// terminal status the cancellation maps to is not pinned here.
#[test]
fn websocket_terminal_after_the_cancellation_deadline_is_cancelled() {
    let (terminal, error_kind) = dispatch_with_terminal_after(TIE_CANCEL_AFTER_NS + 1);
    assert_ne!(terminal, ReplayTerminalStatus::Completed);
    assert_eq!(error_kind, Some(ErrorKind::Cancelled));
}

/// A response observer that stays backpressured until `ready_at_ns` on the
/// run clock, recording that it held a response back.
struct DelayedResponseObserver {
    clock: Rc<dyn Clock>,
    ready_at_ns: i64,
    wake: RefCell<Option<std::pin::Pin<Box<dyn std::future::Future<Output = ()>>>>>,
    has_stalled: std::cell::Cell<bool>,
    responses: RefCell<Vec<aiperf_core::model::exchange::endpoint_models::ParsedResponse>>,
}

impl TurnResponseObserver for DelayedResponseObserver {
    fn poll_ready(&self, context: &mut Context<'_>) -> Poll<Result<()>> {
        if self.clock.now_ns() >= self.ready_at_ns {
            return Poll::Ready(Ok(()));
        }
        self.has_stalled.set(true);
        let mut wake = self.wake.borrow_mut();
        let wake = wake.get_or_insert_with(|| self.clock.clone().sleep_until(self.ready_at_ns));
        let _ = std::future::Future::poll(wake.as_mut(), context);
        Poll::Pending
    }

    fn start_send(
        &self,
        response: aiperf_core::model::exchange::endpoint_models::ParsedResponse,
    ) -> Result<()> {
        self.responses.borrow_mut().push(response);
        Ok(())
    }
}

/// A socket whose writer task panics on its second flush, closing the control
/// channel without a WriterNotice. The first measured-input flush succeeds;
/// a post-terminal Ping triggers the second.
struct PanicOnLaterFlushSocket {
    inner: tokio_tungstenite::WebSocketStream<tokio::io::DuplexStream>,
    flushes: Rc<std::cell::Cell<usize>>,
    stopped: Rc<std::cell::Cell<bool>>,
}

impl Stream for PanicOnLaterFlushSocket {
    type Item = std::result::Result<Message, tokio_tungstenite::tungstenite::Error>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        std::pin::Pin::new(&mut self.inner).poll_next(context)
    }
}

impl futures::Sink<Message> for PanicOnLaterFlushSocket {
    type Error = tokio_tungstenite::tungstenite::Error;

    fn poll_ready(
        mut self: std::pin::Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::result::Result<(), Self::Error>> {
        std::pin::Pin::new(&mut self.inner).poll_ready(context)
    }

    fn start_send(
        mut self: std::pin::Pin<&mut Self>,
        message: Message,
    ) -> std::result::Result<(), Self::Error> {
        std::pin::Pin::new(&mut self.inner).start_send(message)
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::result::Result<(), Self::Error>> {
        self.flushes.set(self.flushes.get() + 1);
        if self.flushes.get() > 1 {
            self.stopped.set(true);
            panic!("scripted writer task failure");
        }
        std::pin::Pin::new(&mut self.inner).poll_flush(context)
    }

    fn poll_close(
        mut self: std::pin::Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::result::Result<(), Self::Error>> {
        std::pin::Pin::new(&mut self.inner).poll_close(context)
    }
}

struct PanicOnLaterFlushProvider(RefCell<Option<PanicOnLaterFlushSocket>>);

#[async_trait(?Send)]
impl SocketProvider for PanicOnLaterFlushProvider {
    type Socket = PanicOnLaterFlushSocket;

    async fn connect(
        &self,
        _url: &Url,
        _headers: &aiperf_core::model::exchange::headers::HeaderList,
        _client: &aiperf_core::transport_http_wire::config::ClientConfig,
        _websocket: WebSocketConfig,
        _clock: Rc<dyn Clock>,
        _deadline_ns: Option<i64>,
    ) -> std::result::Result<Self::Socket, ConnectFailure> {
        self.0
            .borrow_mut()
            .take()
            .ok_or_else(|| ConnectFailure::closed("test provider has one panicking socket"))
    }
}

/// Wait for the scripted writer's stopped signal without letting a broken
/// script spin the virtual-clock driver forever.
async fn assert_writer_stopped(stopped: &std::cell::Cell<bool>) {
    for _ in 0..1024 {
        if stopped.get() {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("writer did not stop within 1024 task yields");
}

/// How the peer ends the connection after its terminal frame.
#[derive(Clone, Copy, Debug)]
enum PostTerminalEnd {
    /// The peer sends a Close frame.
    Close,
    /// The peer drops the connection without a Close.
    Drop,
    /// The peer stays open and silent past the stream idle timeout.
    Silent,
    /// The peer stays open and silent past the ordinary operation deadline.
    OperationDeadline,
    /// The peer stays open and silent past the connection rotation boundary.
    ConnectionRotation,
    /// The peer emits Pings after its writer has stopped.
    WriterStopped,
    /// The peer sends Close after its writer has stopped.
    PeerCloseAfterWriterStop,
}

const POST_TERMINAL_OBSERVER_DELAY_NS: i64 = 3_000_000_000;

/// Dispatch one Responses turn whose terminal frame is read while the
/// response observer is backpressured, then end the connection as `end`
/// before the observer drains.
fn dispatch_with_post_terminal_end(
    end: PostTerminalEnd,
) -> (ReplayTerminalStatus, Option<ErrorKind>, usize, bool) {
    let (client, server) = aiperf_core::clock::drive_sim_body(
        Rc::new(aiperf_core::clock::SimClock::new()),
        duplex_socket_pair(),
    );
    dispatch_with_post_terminal_end_using(
        end,
        DuplexSocketProvider {
            sockets: RefCell::new(vec![client]),
        },
        server,
        None,
    )
}

fn dispatch_with_post_terminal_end_using<P: SocketProvider>(
    end: PostTerminalEnd,
    provider: P,
    mut server: tokio_tungstenite::WebSocketStream<tokio::io::DuplexStream>,
    writer_stopped: Option<Rc<std::cell::Cell<bool>>>,
) -> (ReplayTerminalStatus, Option<ErrorKind>, usize, bool) {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    direct_drive_sim_body(sim_clock.clone(), async {
        let server_task = tokio::task::spawn_local(async move {
            let Message::Text(payload) = server.next().await.expect("request").expect("frame")
            else {
                panic!("expected application request");
            };
            let request: Value = serde_json::from_str(&payload).expect("request JSON");
            let metadata = request["metadata"].clone();
            // Terminal usage makes the terminal frame itself a parsed response
            // the observer must take, so the stalled observer holds it back.
            for event in [
                serde_json::json!({"type":"response.created","response":{"id":"resp-post","metadata":metadata}}),
                serde_json::json!({"type":"response.completed","response":{"id":"resp-post","status":"completed","metadata":metadata,
                    "usage":{"input_tokens":5,"output_tokens":1},
                    "output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}]}}),
            ] {
                server
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .expect("response sent");
            }
            match end {
                PostTerminalEnd::Close => {
                    server.send(Message::Close(None)).await.expect("close sent");
                    while let Some(Ok(_)) = server.next().await {}
                    std::future::pending::<()>().await;
                }
                PostTerminalEnd::Drop => drop(server),
                PostTerminalEnd::WriterStopped => {
                    server
                        .send(Message::Ping(Bytes::new()))
                        .await
                        .expect("post-terminal Ping sent");
                    let stopped = writer_stopped
                        .as_ref()
                        .expect("writer-stop control has a stopped signal");
                    assert_writer_stopped(stopped).await;
                    for _ in 0..2 {
                        server
                            .send(Message::Ping(Bytes::new()))
                            .await
                            .expect("post-terminal Ping sent");
                    }
                    while let Some(Ok(_)) = server.next().await {}
                    std::future::pending::<()>().await;
                }
                PostTerminalEnd::PeerCloseAfterWriterStop => {
                    server
                        .send(Message::Ping(Bytes::new()))
                        .await
                        .expect("post-terminal Ping sent");
                    let stopped = writer_stopped
                        .as_ref()
                        .expect("writer-stop control has a stopped signal");
                    assert_writer_stopped(stopped).await;
                    server.send(Message::Close(None)).await.expect("close sent");
                    while let Some(Ok(_)) = server.next().await {}
                    std::future::pending::<()>().await;
                }
                PostTerminalEnd::Silent
                | PostTerminalEnd::OperationDeadline
                | PostTerminalEnd::ConnectionRotation => {
                    // Keep reading so keepalive traffic cannot back up, and
                    // never answer.
                    while let Some(Ok(_)) = server.next().await {}
                    std::future::pending::<()>().await;
                }
            }
        });
        let clock: Rc<dyn Clock> = sim_clock.clone();
        let (mut sink, reference) = responses_provider_sink_with_config(
            clock.clone(),
            provider,
            WebSocketTransportConfig {
                stream_idle_timeout_seconds: if matches!(
                    end,
                    PostTerminalEnd::ConnectionRotation
                        | PostTerminalEnd::WriterStopped
                        | PostTerminalEnd::PeerCloseAfterWriterStop
                ) {
                    7_200.0
                } else {
                    1.0
                },
                ..WebSocketTransportConfig::default()
            },
        );
        match end {
            PostTerminalEnd::OperationDeadline => {
                sink.transport.client.total_timeout_ns = Some(1_000_000_000);
            }
            PostTerminalEnd::ConnectionRotation
            | PostTerminalEnd::WriterStopped
            | PostTerminalEnd::PeerCloseAfterWriterStop => {
                sink.transport.client.total_timeout_ns = None;
            }
            _ => {}
        }
        let observer_delay_ns = if matches!(end, PostTerminalEnd::ConnectionRotation) {
            SOCKET_SERVICE_LIMIT_NS.saturating_add(1_000_000_000)
        } else {
            POST_TERMINAL_OBSERVER_DELAY_NS
        };
        let responses = DelayedResponseObserver {
            ready_at_ns: clock.now_ns().saturating_add(observer_delay_ns),
            clock,
            wake: RefCell::new(None),
            has_stalled: std::cell::Cell::new(false),
            responses: RefCell::new(Vec::new()),
        };
        let dispatch = sink
            .dispatch_reported(
                responses_turn(reference),
                &TerminalObserver::default(),
                &|_| {},
                Some(&responses),
            )
            .await
            .expect("the dispatch settles");
        drop(sink);
        server_task.abort();
        (
            dispatch.execution.outcome.terminal,
            dispatch.report.error_details.map(|error| error.kind),
            responses.responses.borrow().len(),
            responses.has_stalled.get(),
        )
    })
}

/// A terminal frame already read is the operation's answer. A peer Close,
/// dropped connection or idle stream observed while a backpressured observer
/// still drains it ends only the socket, never the settled request.
#[test]
fn connection_end_after_a_settled_terminal_keeps_the_response() {
    for end in [
        PostTerminalEnd::Close,
        PostTerminalEnd::Drop,
        PostTerminalEnd::Silent,
    ] {
        let (terminal, error_kind, delivered, has_stalled) = dispatch_with_post_terminal_end(end);
        assert!(
            has_stalled,
            "{end:?}: the observer must hold the terminal back; got {terminal:?}, {error_kind:?}, {delivered} delivered"
        );
        assert_eq!(
            (terminal, error_kind),
            (ReplayTerminalStatus::Completed, None),
            "{end:?}"
        );
        assert_eq!(
            delivered, 1,
            "{end:?}: the held response is still delivered"
        );
    }
}

/// The ordinary operation deadline can end the socket tail, but it cannot
/// discard a terminal response already dispatched to the backpressured
/// observer's pending slot. The observer resumes after that deadline and must
/// still receive the settled response without a second deadline firing.
#[test]
fn operation_deadline_after_a_settled_terminal_keeps_the_response() {
    let (terminal, error_kind, delivered, has_stalled) =
        dispatch_with_post_terminal_end(PostTerminalEnd::OperationDeadline);
    assert!(has_stalled, "the observer must hold the terminal back");
    assert_eq!(
        (terminal, error_kind),
        (ReplayTerminalStatus::Completed, None)
    );
    assert_eq!(delivered, 1, "the held response is still delivered");
}

/// Connection rotation likewise ends only the socket tail. Keep the peer
/// silent, disable the operation deadline, and hold the observer past the
/// service limit (with stream idle later still) so rotation is the first
/// terminal-tail bound to fire.
#[test]
fn connection_rotation_after_a_settled_terminal_keeps_the_response() {
    let (terminal, error_kind, delivered, has_stalled) =
        dispatch_with_post_terminal_end(PostTerminalEnd::ConnectionRotation);
    assert!(has_stalled, "the observer must hold the terminal back");
    assert_eq!(
        (terminal, error_kind),
        (ReplayTerminalStatus::Completed, None)
    );
    assert_eq!(delivered, 1, "the held response is still delivered");
}

/// Drive the real dispatch pipeline through a post-terminal writer stop. The
/// observer stalls while the peer's Pings panic the writer task, so the held
/// response must still complete once with no report error.
#[test]
fn writer_stop_after_settled_terminal_keeps_the_real_response_pipeline() {
    let (client, server) = aiperf_core::clock::drive_sim_body(
        Rc::new(aiperf_core::clock::SimClock::new()),
        duplex_socket_pair(),
    );
    let flushes = Rc::new(std::cell::Cell::new(0));
    let stopped = Rc::new(std::cell::Cell::new(false));
    let (terminal, error_kind, delivered, has_stalled) = dispatch_with_post_terminal_end_using(
        PostTerminalEnd::WriterStopped,
        PanicOnLaterFlushProvider(RefCell::new(Some(PanicOnLaterFlushSocket {
            inner: client,
            flushes: flushes.clone(),
            stopped: stopped.clone(),
        }))),
        server,
        Some(stopped),
    );
    assert!(has_stalled, "the observer must hold the terminal back");
    assert!(flushes.get() > 1, "the writer must have panicked");
    assert_eq!(
        (terminal, error_kind),
        (ReplayTerminalStatus::Completed, None)
    );
    assert_eq!(delivered, 1, "the held response is still delivered");
}

/// A peer Close after the writer stops must be classified as WriterStopped,
/// not ControlQueueFull, and must preserve the real held-response pipeline.
#[test]
fn peer_close_after_writer_stop_keeps_the_real_response_pipeline() {
    let (client, server) = aiperf_core::clock::drive_sim_body(
        Rc::new(aiperf_core::clock::SimClock::new()),
        duplex_socket_pair(),
    );
    let flushes = Rc::new(std::cell::Cell::new(0));
    let stopped = Rc::new(std::cell::Cell::new(false));
    let (terminal, error_kind, delivered, has_stalled) = dispatch_with_post_terminal_end_using(
        PostTerminalEnd::PeerCloseAfterWriterStop,
        PanicOnLaterFlushProvider(RefCell::new(Some(PanicOnLaterFlushSocket {
            inner: client,
            flushes: flushes.clone(),
            stopped: stopped.clone(),
        }))),
        server,
        Some(stopped),
    );
    assert!(has_stalled, "the observer must hold the terminal back");
    assert!(flushes.get() > 1, "the writer must have panicked");
    assert_eq!(
        (terminal, error_kind),
        (ReplayTerminalStatus::Completed, None)
    );
    assert_eq!(delivered, 1, "the held response is still delivered");
}

/// A stopped writer behind an accepted terminal ends only transport custody.
/// The classified failure must retain a response held by a backpressured
/// observer until that observer drains it.
#[test]
fn writer_stop_preserves_held_terminal_response() {
    let driver_error = WsDriverError::WriterStopped;
    {
        let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
        direct_drive_sim_body(sim_clock.clone(), async {
            let state = TurnOperationState::default();
            let failure = AttemptFailure::from_driver(driver_error, &state);
            assert!(
                failure.ends_only_the_transport_after_terminal(),
                "post-terminal failure must preserve the held response"
            );
            let clock: Rc<dyn Clock> = sim_clock.clone();
            let responses = DelayedResponseObserver {
                ready_at_ns: clock.now_ns().saturating_add(1_000),
                clock,
                wake: RefCell::new(None),
                has_stalled: std::cell::Cell::new(false),
                responses: RefCell::new(Vec::new()),
            };
            let mut pending = Some(parsed_response(
                Some(
                    aiperf_core::model::exchange::endpoint_models::ResponseData::Text {
                        text: "answer".to_owned(),
                    },
                ),
                None,
            ));
            if let Err(error) = deliver_held_response(&mut pending, Some(&responses)).await {
                panic!("held terminal response failed to drain: {}", error.error);
            }
            assert!(pending.is_none());
            assert!(responses.has_stalled.get());
            assert_eq!(responses.responses.borrow().len(), 1);
        });
    }
}
