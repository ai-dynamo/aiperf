// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Integration-owned worker fault fixtures.

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata;
use aiperf_core::model::metrics::{MetricsConfig, ModelEndpoint};
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::{
    credit::{CreditCancellation, CreditResponses, CreditTransport, RoutedCredit},
    dispatch::{
        DispatchResult, Dispatcher, MeasuredContext, PendingRequestReport, PreparedEndpointBinding,
        PreparedTurn, Request, RequestExecutor, RequestReportDelivery,
    },
};
use anyhow::Result;
use async_trait::async_trait;
use std::{
    collections::HashMap,
    ops::Deref,
    rc::Rc,
    sync::{Arc, Mutex},
};
use tokio::sync::{Notify, mpsc, oneshot};
use uuid::Uuid;
use {
    aiperf_engine::request::turn_execution::ExecutionSinkBuilder,
    aiperf_engine::request::turn_execution::WorkerSink,
    aiperf_engine::request::turn_execution::integration_support::ThreadPerCoreProbe,
};

#[derive(Clone, Copy)]
pub(super) enum CreditFaultAction {
    Complete,
    PanicTask,
    Block,
    FirstTokenThenBlock,
    FirstTokenThenPanic,
}

#[derive(Default)]
pub(super) struct CreditFaultState {
    actions: Mutex<HashMap<Uuid, CreditFaultAction>>,
    started: Mutex<HashMap<Uuid, std::sync::mpsc::SyncSender<()>>>,
    report_pump: Mutex<Option<(oneshot::Sender<()>, tokio::task::JoinHandle<usize>)>>,
    report_received: Arc<Notify>,
}

impl CreditFaultState {
    pub(super) fn insert(
        &self,
        uuid: Uuid,
        action: CreditFaultAction,
    ) -> std::sync::mpsc::Receiver<()> {
        let (started, wait) = std::sync::mpsc::sync_channel(1);
        self.actions.lock().unwrap().insert(uuid, action);
        self.started.lock().unwrap().insert(uuid, started);
        wait
    }

    fn signal_started(&self, uuid: Uuid) {
        if let Some(started) = self.started.lock().unwrap().remove(&uuid) {
            let _ = started.send(());
        }
    }
}

pub(super) struct CreditFaultSinkBuilder {
    pub(super) state: Arc<CreditFaultState>,
}

impl ExecutionSinkBuilder for CreditFaultSinkBuilder {
    type Sink = CreditFaultSink;

    fn label(&self) -> &'static str {
        "credit-fault"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _worker_id: usize) -> Result<Self::Sink> {
        Ok(CreditFaultSink {
            clock,
            state: self.state.clone(),
        })
    }
}

pub(super) struct CreditFaultSink {
    clock: Rc<dyn Clock>,
    state: Arc<CreditFaultState>,
}

#[async_trait(?Send)]
impl WorkerSink for CreditFaultSink {
    fn set_run_origin(&self, _origin_ns: i64) {}

    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    fn inference_dimensions(&self, _turn: &TurnToSend) -> ModelEndpoint {
        ModelEndpoint::default()
    }

    fn supports_response_streaming(&self) -> bool {
        false
    }
}

#[async_trait(?Send)]
impl Dispatcher for CreditFaultSink {
    fn inference_dimensions(&self, _: &Request) -> ModelEndpoint {
        ModelEndpoint::default()
    }
    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let uuid = turn.request.uuid;
        let _ = report.begin_response_capture();
        let _ = report.freeze_control(None);
        let _ = report.prove_exchange_absent(
            aiperf_core::request_execution::dispatch::PayloadAbsenceReason::NoExchangeProduced,
        );
        let action = self
            .state
            .actions
            .lock()
            .unwrap()
            .get(&uuid)
            .copied()
            .unwrap_or(CreditFaultAction::Complete);
        match action {
            CreditFaultAction::PanicTask => {
                self.state.signal_started(uuid);
                panic!("injected routed-credit task panic");
            }
            CreditFaultAction::Block => {
                self.state.signal_started(uuid);
                std::future::pending().await
            }
            CreditFaultAction::FirstTokenThenBlock => {
                on_first_token(17);
                self.state.signal_started(uuid);
                std::future::pending().await
            }
            CreditFaultAction::FirstTokenThenPanic => {
                on_first_token(17);
                self.state.signal_started(uuid);
                panic!("injected routed-credit task panic after first token");
            }
            CreditFaultAction::Complete => {
                self.state.signal_started(uuid);

                observer.on_admit(uuid, 0, 0);
                observer.on_token(uuid, 0);
                observer.on_response_settled(uuid);
                Ok(DispatchResult {
                    grpc_commit: None,
                    provider_origin: None,
                    outcome: TurnDispatchOutcome {
                        completion_error:
                            aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                        chat_capture: None,

                        start_ns: self.clock.now_ns(),
                        end_ns: self.clock.now_ns(),
                        last_content_ns: None,
                        terminal: ReplayTerminalStatus::Completed,
                        response_text: String::new(),
                        model_response: ModelResponseMetadata::default(),
                        prompt_tokens: None,
                        completion_tokens: None,
                        http: aiperf_core::model::exchange::measure::RequestTrace::default(),
                    },
                })
            }
        }
    }
}

pub(super) struct FaultExecutor {
    pub(super) probe: ThreadPerCoreProbe<CreditFaultSinkBuilder>,
    pub(super) backend: Rc<dyn RequestExecutor>,
    credits: Rc<dyn CreditTransport>,
    state: Arc<CreditFaultState>,
}

impl Deref for FaultExecutor {
    type Target = dyn CreditTransport;

    fn deref(&self) -> &Self::Target {
        self.credits.as_ref()
    }
}

pub(super) fn fault_executor(state: Arc<CreditFaultState>) -> FaultExecutor {
    let anchor = RealClockAnchor::now();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
    let probe = ThreadPerCoreProbe::new(
        CreditFaultSinkBuilder {
            state: state.clone(),
        },
        2,
        clock.clone(),
        anchor,
        None,
    )
    .unwrap();
    let backend = probe.executor();
    let credits = backend
        .clone()
        .credit_transport()
        .expect("threaded credits");
    let origin = clock.now_ns();
    backend.set_run_origin(origin).unwrap();
    let mut receiver = report_channel(backend.as_ref(), origin);
    let (stop, mut stopped) = oneshot::channel();
    let report_received = state.report_received.clone();
    let pump = tokio::spawn(async move {
        let mut seen = std::collections::HashSet::new();
        loop {
            let delivery = tokio::select! {
                _ = &mut stopped => break,
                delivery = receiver.recv() => delivery.expect("report pump remains owned until seal"),
            };
            assert!(seen.insert(delivery.uuid), "duplicate report identity");
            let receipt = delivery
                .result
                .as_ref()
                .map(|ready| ready.receipt)
                .map_err(Clone::clone);
            let _ = delivery.accepted.send(receipt);
            report_received.notify_one();
        }
        assert!(
            receiver.try_recv().is_err(),
            "report appeared after sealed acknowledgement"
        );
        seen.len()
    });
    *state.report_pump.lock().unwrap() = Some((stop, pump));
    FaultExecutor {
        probe,
        backend,
        credits,
        state,
    }
}

pub(super) async fn finish_fault_executor(executor: &FaultExecutor) -> Result<()> {
    let sealed = executor.backend.seal_reports().await;
    let pump = executor.state.report_pump.lock().unwrap().take();
    if let Some((stop, pump)) = pump {
        let _ = stop.send(());
        pump.await.expect("report pump joined after sealed cohort");
    }
    let joined = executor.backend.shutdown().await;
    match (sealed, joined) {
        (Ok(()), joined) => joined,
        (Err(error), Ok(())) => Err(error),
        (Err(error), Err(joined)) => {
            Err(error.context(format!("infrastructure also failed: {joined:#}")))
        }
    }
}

pub(super) fn control_policy() -> aiperf_core::request_execution::dispatch::OperationControlPolicy {
    aiperf_core::request_execution::dispatch::OperationControlPolicy {
        context_overflow_substrings: Arc::from([]),
        classify_context_overflow: aiperf_workloads::agentx::scenario::is_context_overflow_response,
    }
}

pub(super) fn report_channel(
    executor: &dyn RequestExecutor,
    origin: i64,
) -> mpsc::UnboundedReceiver<RequestReportDelivery> {
    let (sender, receiver) = mpsc::unbounded_channel();
    executor
        .configure_measurement(MetricsConfig::default(), origin, sender)
        .unwrap();
    receiver
}

pub(super) fn routed(turn: PreparedTurn) -> RoutedCredit {
    RoutedCredit {
        turn,
        context: measured_context(),
        cancellation: CreditCancellation::none(),
        responses: CreditResponses::none(),
    }
}

pub(super) fn measured_context() -> MeasuredContext {
    MeasuredContext {
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        arrival_ns: 0,
        input_length: 1,
        requested_output_length: 4,
        metadata: RequestMetricMetadata::default(),
        report: aiperf_core::request_execution::dispatch::ReportDemand {
            ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
            raw_exchange: false,
            response_capture: false,
        },
        control_policy: control_policy(),
    }
}

pub(super) fn streaming_turn() -> PreparedTurn {
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "evaluation-unit".to_owned(),
        responses_continuation_keys: None,
        request: Request {
            uuid: Uuid::new_v4(),
            input_length: 1,
            max_output_tokens: 4,
            prompt_text: None,
            body: Some(aiperf_core::segment_store::body_plan::RequestBody::Value(
                Box::new(serde_json::json!({
                    "model": "fixture-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 4,
                    "stream": true,
                    "stream_options": {"include_usage": true}
                })),
            )),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: Some("evaluation-unit".to_string()),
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
        model: "fixture-model".to_string(),
        endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: EndpointId::new("chat").unwrap(),
        }),
        endpoint_aware: true,
        allows_response_chaining: true,
        data_policy: aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary(),
        deferred: None,
    }
}

pub(super) fn scheduled_turn() -> TurnToSend {
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid: Uuid::new_v4(),
        effective_model: None,
        conversation_id: "conversation".to_string(),
        x_correlation_id: "session".to_string(),
        request_correlation_id: "session".to_string(),
        turn_index: 0,
        num_turns: 1,
        input_length: 4,
        input_tokens: Some(4),
        max_output_tokens: 2,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        request_parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
            PreparedEndpointReference {
                key: EndpointKey::from_index(0),
                endpoint_id: EndpointId::new("chat").unwrap(),
            },
        ),
        streaming: false,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary(),
        response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: aiperf_core::dispatch::turn::SampledSession {
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            backend: Rc::new(aiperf_workloads::multiturn::AuthoredTurnBackend {
                planned_turns: 1,
                is_owner_managed: false,
            }),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        accounting: aiperf_core::model::exchange::credit::TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    }
}
