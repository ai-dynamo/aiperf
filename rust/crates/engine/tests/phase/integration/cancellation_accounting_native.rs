// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native cancellation at the real pooled-accounting boundary.
//!
//! These clocks deliberately remain real: PreparedRecordTokenCounts runs
//! virtual-clock accounting inline. Substituting SimClock would bypass the
//! actual pooled report owner and block the reactor on this fixture's CountGate,
//! losing the cancellation/retention boundary this suite exists to exercise.

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::dispatch::observer::ObserverTee;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::exchange::measure::observe::TurnResponseObserver;
use aiperf_core::model::metrics::{MetricsConfig, ModelEndpoint};
use aiperf_core::request_execution::credit::{CreditCancellation, CreditResponses, RoutedCredit};
use aiperf_core::request_execution::dispatch::{
    CreditReportKind, DispatchResult, Dispatcher, MeasuredContext, PreparedTurn, RequestExecutor,
    RequestReportDelivery,
};
use aiperf_core::request_execution::dispatch::{
    PendingRequestReport, RawRequestExchange, RequestTokenCounts,
};
use aiperf_core::request_execution::token_accounting::{
    InputTokenCounter, RecordTokenAccounting, ReportedSentRequest, SentRequestInputs,
};
use aiperf_core::tokenizers::ScalarOnlyTokenizer;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_workloads::adaptive::runtime::SharedWindowSampler;
use aiperf_workloads::adaptive::window::TumblingWindowSampler;
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use std::sync::{Condvar, Mutex};
use std::{
    cell::{Cell, RefCell},
    future::poll_fn,
    rc::Rc,
    sync::Arc,
};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use {
    aiperf_engine::request::turn_execution::ExecutionSinkBuilder,
    aiperf_engine::request::turn_execution::WorkerSink,
    aiperf_engine::request::turn_execution::build_colocated_for_probe,
};
use {
    aiperf_engine::request::turn_execution::integration_support::ThreadPerCoreProbe,
    aiperf_engine::request::turn_execution::integration_support::WorkerMessageKind,
    aiperf_engine::request::turn_execution::integration_support::worker_command_channel_for_probe,
};

#[derive(Default)]
struct CountGate {
    released: Mutex<bool>,
    ready: Condvar,
    started: Mutex<Option<oneshot::Sender<()>>>,
    stop_before_response: bool,
    fail_dispatch: bool,
}

impl CountGate {
    fn new() -> (Arc<Self>, oneshot::Receiver<()>) {
        let (started, wait) = oneshot::channel();
        (
            Arc::new(Self {
                started: Mutex::new(Some(started)),
                ..Self::default()
            }),
            wait,
        )
    }

    fn release(&self) {
        *self.released.lock().unwrap() = true;
        self.ready.notify_all();
    }
}

impl InputTokenCounter for CountGate {
    fn count_sent_input_tokens(
        &self,
        _: Uuid,
        _: &dyn SentRequestInputs,
        _: usize,
    ) -> Option<usize> {
        if let Some(started) = self.started.lock().unwrap().take() {
            let _ = started.send(());
        }
        // A bounded failsafe prevents a regressed drop-blocking implementation
        // hanging the suite; normal progress is driven only by the release latch.
        let (released, timeout) = self
            .ready
            .wait_timeout_while(
                self.released.lock().unwrap(),
                std::time::Duration::from_secs(5),
                |released| !*released,
            )
            .unwrap();
        assert!(
            *released && !timeout.timed_out(),
            "accounting was dropped instead of retained"
        );
        Some(7)
    }

    fn has_blocking_io(&self) -> bool {
        true
    }
}

struct AccountingSink {
    clock: Rc<dyn Clock>,
    gate: Arc<CountGate>,
}

impl AccountingSink {
    async fn collect(
        &self,
        uuid: Uuid,
        observer: &dyn RequestObserver,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        report.freeze_control(None).unwrap();
        report.begin_response_capture().unwrap();
        if self.gate.fail_dispatch {
            report.prove_exchange_absent(aiperf_core::request_execution::dispatch::PayloadAbsenceReason::PreparationFailedWithoutPayload).unwrap();
            return Err(anyhow!(
                "fixture dispatch failure before measurement result"
            ));
        }
        if self.gate.stop_before_response {
            report
                .prove_exchange_absent(
                    aiperf_core::request_execution::dispatch::PayloadAbsenceReason::CanceledWithoutPayload,
                )
                .unwrap();
            if let Some(started) = self.gate.started.lock().unwrap().take() {
                let _ = started.send(());
            }
            return std::future::pending().await;
        }
        observer.on_admit(uuid, 0, 0);
        observer.on_token(uuid, 1);
        let response = ModelResponseMetadata {
            content: Some("genuine response".into()),
            ..Default::default()
        };
        let accounting =
            RecordTokenAccounting::new(Arc::new(ScalarOnlyTokenizer), self.gate.clone());
        let inputs = aiperf_core::endpoints::models::ExtractedPayload::default();
        let sent = ReportedSentRequest(&inputs);
        report.counts = RequestTokenCounts::Pending(accounting.prepare(
            self.clock.as_ref(),
            uuid,
            Some(&response),
            Some((aiperf_core::request_execution::token_accounting::SentInput::Extracted(aiperf_core::request_execution::token_accounting::SentRequestInputs::extracted(&sent).map(std::borrow::Cow::into_owned)), 7)),
        ));
        report.mark_response_produced().unwrap();
        if report.demand.response_capture {
            report
                .capture_response(
                    aiperf_core::request_execution::dispatch::ReportResponseCapture {
                        flat_response_text: "genuine response".into(),
                        model_response: response.clone(),
                    },
                )
                .unwrap();
        }
        report
            .capture_exchange(RawRequestExchange {
                request_payload: bytes::Bytes::from_static(b"actual request"),
                record: RequestRecord::started(0),
            })
            .unwrap();
        observer.on_response_settled(uuid);
        Ok(DispatchResult {
            grpc_commit: None,
            outcome: TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                start_ns: 0,
                end_ns: 2,
                last_content_ns: Some(1),
                terminal: ReplayTerminalStatus::Completed,
                response_text: "genuine response".into(),
                model_response: response,
                chat_capture: None,
                prompt_tokens: Some(7),
                completion_tokens: Some(16),
                http: Default::default(),
            },
            provider_origin: None,
        })
    }
}

#[async_trait(?Send)]
impl WorkerSink for AccountingSink {
    fn set_run_origin(&self, _: i64) {}
    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }
    fn inference_dimensions(&self, _: &TurnToSend) -> ModelEndpoint {
        ModelEndpoint::default()
    }
    fn supports_response_streaming(&self) -> bool {
        true
    }
}

#[async_trait(?Send)]
impl Dispatcher for AccountingSink {
    fn inference_dimensions(&self, _: &aiperf_core::request_execution::Request) -> ModelEndpoint {
        ModelEndpoint::default()
    }
    fn supports_response_streaming(&self) -> bool {
        true
    }
    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        _: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        self.collect(turn.request.uuid, observer, report).await
    }
    async fn dispatch_collect_streaming(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        _: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let result = self.collect(turn.request.uuid, observer, report).await?;
        if let Some(responses) = responses {
            poll_fn(|cx| responses.poll_ready(cx)).await?;
            responses.start_send(
                aiperf_core::model::exchange::endpoint_models::ParsedResponse::default(),
            )?;
        }
        Ok(result)
    }
}

struct AccountingBuilder(Arc<CountGate>);
impl ExecutionSinkBuilder for AccountingBuilder {
    type Sink = AccountingSink;
    fn label(&self) -> &'static str {
        "accounting-cancellation"
    }
    fn build_sink(&self, clock: Rc<dyn Clock>, _: usize) -> Result<AccountingSink> {
        Ok(AccountingSink {
            clock,
            gate: self.0.clone(),
        })
    }
}

struct NoResponses;
impl TurnResponseObserver for NoResponses {
    fn poll_ready(&self, _: &mut std::task::Context<'_>) -> std::task::Poll<Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }
    fn start_send(
        &self,
        _: aiperf_core::model::exchange::endpoint_models::ParsedResponse,
    ) -> Result<()> {
        Ok(())
    }
}

fn context() -> MeasuredContext {
    MeasuredContext {
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        arrival_ns: 0,
        input_length: 7,
        requested_output_length: 16,
        metadata: Default::default(),
        report: aiperf_core::request_execution::dispatch::ReportDemand {
            ingest: aiperf_core::request_execution::dispatch::IngestDemand::Snapshot,
            raw_exchange: true,
            response_capture: false,
        },
        control_policy: crate::phase_integration::accounting_fixture::control_policy(),
    }
}

async fn cancel_mid_count<T>(
    dispatch: impl Future<Output = T>,
    started: oneshot::Receiver<()>,
    gate: Arc<CountGate>,
    cancellation: CancellationToken,
) -> T {
    tokio::pin!(dispatch);
    // Admit the operation, then hold its actual pooled report while execution completes.
    poll_fn(|cx| {
        assert!(dispatch.as_mut().poll(cx).is_pending());
        std::task::Poll::Ready(())
    })
    .await;
    started.await.unwrap();
    cancellation.cancel();
    let result = dispatch.await;
    gate.release();
    result
}

#[tokio::test(flavor = "current_thread")]
async fn scheduled_cancellation_retains_actual_response_and_single_adaptive_sample() {
    use aiperf_workloads::adaptive::window::WindowSampler;
    tokio::task::LocalSet::new()
        .run_until(async {
            for streaming in [false, true] {
                let (gate, started) = CountGate::new();
                let clock: Rc<dyn Clock> = RealClock::new();
                let backend = build_colocated_for_probe(
                    AccountingSink {
                        clock: clock.clone(),
                        gate: gate.clone(),
                    },
                    None,
                    clock.clone(),
                );
                let mut reports = crate::phase_integration::accounting_fixture::report_channel(
                    backend.as_ref(),
                    0,
                );
                let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
                let turn = PreparedTurn::from_turn(
                    crate::phase_integration::accounting_fixture::scheduled_turn(),
                    "fixture",
                );
                let uuid = turn.request.uuid;
                let cancellation = CancellationToken::new();
                let operation = async {
                    if streaming {
                        backend
                            .execute_measured_streaming_cancellable(
                                turn,
                                context(),
                                &|_| {},
                                &NoResponses,
                                cancellation.clone(),
                            )
                            .await
                    } else {
                        backend
                            .execute_measured_cancellable(
                                turn,
                                context(),
                                &|_| {},
                                cancellation.clone(),
                            )
                            .await
                    }
                };
                let dispatch =
                    aiperf_workloads::scheduling::scheduled::retain_settled_dispatch_for_probe(
                        operation,
                        uuid,
                        &observer,
                        cancellation.clone(),
                    );
                let measured = cancel_mid_count(dispatch, started, gate, cancellation.clone())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    measured.settlement.terminal,
                    ReplayTerminalStatus::Completed
                );
                let outcome = measured.result.unwrap().outcome;
                assert_eq!(outcome.terminal, ReplayTerminalStatus::Completed);
                assert_eq!(outcome.response_text, "genuine response");
                assert_eq!(
                    outcome.model_response.content.as_deref(),
                    Some("genuine response")
                );
                let observations = measured.observations.unwrap();
                let sample = aiperf_workloads::adaptive::RequestSample::from_observed_tokens(
                    0,
                    observations.first_token_ns.unwrap(),
                    observations.last_token_ns.unwrap(),
                    observations.token_frame_count,
                    observations.usage.completion_tokens,
                    observations
                        .usage
                        .first_content_chunk_tokens
                        .map(|count| count as u64),
                    observations.first_content_chunk_explicit_empty,
                );
                let mut sampler = TumblingWindowSampler::new(0);
                sampler.on_sample(0, measured.settlement.terminal, Some(sample));
                let (sealed, mut ready) = tokio::join!(
                    backend.seal_reports(),
                    crate::phase_integration::accounting_fixture::accept_reports(&mut reports, 1)
                );
                sealed.unwrap();
                assert_eq!(
                    ready.len(),
                    1,
                    "one independent report, never a second adaptive terminal"
                );
                let record = ready.pop().unwrap().ingest.unwrap();
                assert!(!record.canceled && !record.errored);
                let stats = sampler.take(10);
                assert_eq!(stats.completed(), 1);
                assert_eq!((stats.errors, stats.cancelled, stats.total()), (0, 0, 1));
                backend.shutdown().await.unwrap();
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn placement_cancellation_retains_real_record_and_payload() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for threaded in [false, true] {
                for streaming in [false, true] {
                    let (gate, started) = CountGate::new();
                    let anchor = RealClockAnchor::now();
                    let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
                    let executor: Rc<dyn RequestExecutor> = if threaded {
                        ThreadPerCoreProbe::new(
                            AccountingBuilder(gate.clone()),
                            2,
                            clock.clone(),
                            anchor,
                            None,
                        )
                        .unwrap()
                        .executor()
                    } else {
                        build_colocated_for_probe(
                            AccountingSink {
                                clock: clock.clone(),
                                gate: gate.clone(),
                            },
                            None,
                            clock.clone(),
                        )
                    };
                    executor.set_run_origin(0).unwrap();
                    let mut reports = crate::phase_integration::accounting_fixture::report_channel(
                        executor.as_ref(),
                        0,
                    );
                    let cancellation = CancellationToken::new();
                    let turn = PreparedTurn::from_turn(
                        crate::phase_integration::accounting_fixture::scheduled_turn(),
                        "fixture",
                    );
                    let dispatch = async {
                        if streaming {
                            executor
                                .execute_measured_streaming_cancellable(
                                    turn,
                                    context(),
                                    &|_| {},
                                    &NoResponses,
                                    cancellation.clone(),
                                )
                                .await
                        } else {
                            executor
                                .execute_measured_cancellable(
                                    turn,
                                    context(),
                                    &|_| {},
                                    cancellation.clone(),
                                )
                                .await
                        }
                    };
                    let result = cancel_mid_count(dispatch, started, gate, cancellation.clone())
                        .await
                        .unwrap();
                    assert_eq!(
                        result.result.as_ref().unwrap().outcome.terminal,
                        ReplayTerminalStatus::Completed
                    );
                    assert_eq!(
                        result.result.as_ref().unwrap().outcome.response_text,
                        "genuine response"
                    );
                    let (sealed, mut ready) = tokio::join!(
                        executor.seal_reports(),
                        crate::phase_integration::accounting_fixture::accept_reports(
                            &mut reports,
                            1
                        )
                    );
                    sealed.unwrap();
                    let ready = ready.pop().unwrap();
                    assert_eq!(
                        ready.exchange.unwrap().request_payload,
                        bytes::Bytes::from_static(b"actual request")
                    );
                    let record = ready.ingest.unwrap();
                    assert!(!record.canceled && !record.errored);
                    let mut sampler = TumblingWindowSampler::new(0);
                    sampler.process_record(&record);
                    use aiperf_workloads::adaptive::window::WindowSampler;
                    let stats = sampler.take(10);
                    assert_eq!(
                        (stats.completed(), stats.errors, stats.cancelled),
                        (1, 0, 0)
                    );
                    executor.shutdown().await.unwrap();
                }
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_actual_report_mid_count_still_settles_once() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (gate, started) = CountGate::new();
            let clock: Rc<dyn Clock> = RealClock::new();
            let backend = build_colocated_for_probe(
                AccountingSink {
                    clock: clock.clone(),
                    gate: gate.clone(),
                },
                None,
                clock,
            );
            let mut reports =
                crate::phase_integration::accounting_fixture::report_channel(backend.as_ref(), 0);
            let turn = PreparedTurn::from_turn(
                crate::phase_integration::accounting_fixture::scheduled_turn(),
                "fixture",
            );
            let mut dispatch = Box::pin(backend.execute_measured(turn, context(), &|_| {}));
            poll_fn(|cx| {
                assert!(dispatch.as_mut().poll(cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            started.await.unwrap();
            assert!(
                backend.drain_records(0).is_err(),
                "count-gated native records are not extractable"
            );
            // Dropping the execution waiter cannot drop its backend-owned report task.
            drop(dispatch);
            gate.release();
            let (sealed, ready) = tokio::join!(
                backend.seal_reports(),
                crate::phase_integration::accounting_fixture::accept_reports(&mut reports, 1)
            );
            sealed.unwrap();
            let record = ready.into_iter().next().unwrap().ingest.unwrap();
            assert!(!record.canceled && !record.errored);
            let mut sampler = TumblingWindowSampler::new(0);
            sampler.process_record(&record);
            use aiperf_workloads::adaptive::window::WindowSampler;
            let stats = sampler.take(10);
            assert_eq!(
                (stats.completed(), stats.errors, stats.cancelled),
                (1, 0, 0)
            );
            backend.shutdown().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn threaded_command_cancellation_before_response_remains_cancelled() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (started, wait) = oneshot::channel();
            let gate = Arc::new(CountGate {
                stop_before_response: true,
                started: Mutex::new(Some(started)),
                ..Default::default()
            });
            let anchor = RealClockAnchor::now();
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
            let executor = ThreadPerCoreProbe::new(AccountingBuilder(gate), 2, clock, anchor, None)
                .unwrap()
                .executor();
            executor.set_run_origin(0).unwrap();
            let mut reports =
                crate::phase_integration::accounting_fixture::report_channel(executor.as_ref(), 0);
            let cancellation = CancellationToken::new();
            let turn = PreparedTurn::from_turn(
                crate::phase_integration::accounting_fixture::scheduled_turn(),
                "fixture",
            );
            let dispatch = executor.execute_measured_cancellable(
                turn,
                context(),
                &|_| {},
                cancellation.clone(),
            );
            tokio::pin!(dispatch);
            poll_fn(|cx| {
                assert!(dispatch.as_mut().poll(cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            wait.await.unwrap();
            cancellation.cancel();
            let canceled = dispatch.await.unwrap();
            assert_eq!(canceled.settlement.terminal, ReplayTerminalStatus::Canceled);
            let (sealed, ready) = tokio::join!(
                executor.seal_reports(),
                crate::phase_integration::accounting_fixture::accept_reports(&mut reports, 1)
            );
            sealed.unwrap();
            assert_eq!(ready.len(), 1);
            let records = executor.drain_records(10).unwrap();
            assert_eq!(records.len(), 1);
            assert!(records[0].1.canceled);
            let mut sampler = TumblingWindowSampler::new(0);
            sampler.process_record(&records[0].1);
            use aiperf_workloads::adaptive::window::WindowSampler;
            let stats = sampler.take(10);
            assert_eq!(
                (stats.completed(), stats.errors, stats.cancelled),
                (0, 0, 1)
            );
            executor.shutdown().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn routed_credit_cancellation_mid_count_returns_completed_payload_once() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (gate, started) = CountGate::new();
            let anchor = RealClockAnchor::now();
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
            let executor =
                ThreadPerCoreProbe::new(AccountingBuilder(gate.clone()), 2, clock, anchor, None)
                    .unwrap()
                    .executor();
            executor.set_run_origin(0).unwrap();
            let mut reports =
                crate::phase_integration::accounting_fixture::report_channel(executor.as_ref(), 0);
            let cancellation = CancellationToken::new();
            executor
                .clone()
                .credit_transport()
                .unwrap()
                .send_credit(RoutedCredit {
                    turn: PreparedTurn::from_turn(
                        crate::phase_integration::accounting_fixture::scheduled_turn(),
                        "fixture",
                    ),
                    context: context(),
                    cancellation: CreditCancellation::from_token(cancellation.clone()),
                    responses: CreditResponses::none(),
                })
                .unwrap();
            started.await.unwrap();
            cancellation.cancel();
            gate.release();
            let report = executor
                .clone()
                .credit_transport()
                .unwrap()
                .next_credit_report()
                .await
                .unwrap();
            let CreditReportKind::CreditReturn(returned) = report.kind else {
                panic!("settled credit returned cancellation instead of actual response")
            };
            let result = returned.result.unwrap();
            assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(result.outcome.response_text, "genuine response");
            let (sealed, mut ready) = tokio::join!(
                executor.seal_reports(),
                crate::phase_integration::accounting_fixture::accept_reports(&mut reports, 1)
            );
            sealed.unwrap();
            let record = ready.pop().unwrap().ingest.unwrap();
            assert!(!record.canceled && !record.errored);
            let mut sampler = TumblingWindowSampler::new(0);
            sampler.process_record(&record);
            use aiperf_workloads::adaptive::window::WindowSampler;
            let stats = sampler.take(10);
            assert_eq!(
                (stats.completed(), stats.errors, stats.cancelled),
                (1, 0, 0)
            );
            executor.shutdown().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn scheduled_placement_settles_one_cancel_or_completed_outcome() {
    for before_response in [false, true] {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (started, wait) = oneshot::channel();
                let gate = Arc::new(CountGate {
                    stop_before_response: before_response,
                    started: Mutex::new(Some(started)),
                    ..Default::default()
                });
                let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
                let metrics = Rc::new(NativeMetricsObserver::new(
                    clock.clone(),
                    0,
                    MetricsConfig::default(),
                ));
                let collector = Rc::new(aiperf_core::dispatch::observer::CollectorObserver::new(true));
                let sampler: SharedWindowSampler =
                    Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(0))));
                let delegate = Rc::new(ObserverTee::new(vec![collector.clone(), metrics.clone()]));
                let sink = build_colocated_for_probe(
                    AccountingSink {
                        clock: clock.clone(),
                        gate: gate.clone(),
                    },
                    None,
                    clock.clone(),
                );
                let capture = production_capture(clock.clone());
                let dispatcher = Rc::new(aiperf_engine::capture::execute::capture::ConfiguredDispatcher::new(
                    sink.clone(),
                    "fixture".into(),
                    capture.clone(),
                ));
                dispatcher.reports.configure().unwrap();
                let runtime = aiperf_workloads::scheduling::scheduled::ScheduledRuntime::new(
                    clock,
                    0,
                    dispatcher.clone(),
                    aiperf_workloads::timing::StopConfig::default(),
                    true,
                    collector.clone(),
                    metrics.clone(),
                    delegate,
                    None,
                    aiperf_workloads::timing::cancellation::Phase::Profiling,
                );
                runtime.add_record_processor(Rc::new(capture_processor(capture.clone())));
                runtime.add_record_processor(Rc::new(
                    aiperf_engine::capture::execute::capture::AdaptiveSamplerRecordProcessor {
                        source: capture.clone(),
                        sampler: sampler.clone(),
                    },
                ));
                let turn = crate::phase_integration::accounting_fixture::scheduled_turn();
                let uuid = turn.uuid;
                let cancellation = CancellationToken::new();
                let (settled, settled_rx) = oneshot::channel();
                assert!(runtime.issue_turn_with_hooks_and_cancellation(
                    turn,
                    0,
                    None,
                    Box::new(|_| {}),
                    Box::new(move |_, outcome| {
                        let outcome = outcome.clone();
                        Box::pin(async move {
                            let _ = settled.send(outcome);
                        })
                    }),
                    Some(cancellation.clone())
                ));
                wait.await.unwrap();
                cancellation.cancel();
                tokio::task::yield_now().await;
                let outcome = settled_rx.await.unwrap();
                if !before_response {
                    assert!(
                        !gate.released.lock().unwrap().to_owned(),
                        "execution completes while count work is held"
                    );
                    gate.release();
                }
                let terminal = if before_response {
                    ReplayTerminalStatus::Canceled
                } else {
                    ReplayTerminalStatus::Completed
                };
                assert_eq!(outcome.terminal, terminal);
                if !before_response {
                    assert_eq!(outcome.response_text, "genuine response");
                }
                assert!(
                    aiperf_engine::request::turn_execution::integration_support::finalize_terminal_processing_for_probe(&runtime).await.ordinary_error().is_none()
                );
                let record = capture.take_streaming_record(uuid).unwrap();
                assert_eq!(record.canceled, before_response);
                let stats = sampler.borrow_mut().take(10);
                assert_eq!(stats.total(), 1);
                assert_eq!(stats.errors, 0);
                assert_eq!(stats.cancelled, usize::from(before_response));
                assert_eq!(stats.completed(), usize::from(!before_response));
                // Worker reports are authoritative. The local collector sees
                // only ScheduledRuntime's synthesized pre-response cancellation.
                assert_eq!(
                    collector.finish(1.0).per_request.len(),
                    usize::from(before_response)
                );
                assert!(
                    capture.take_streaming_record(uuid).is_none(),
                    "one report only"
                );
                dispatcher.reports.seal_reports().await.unwrap();
                sink.shutdown().await.unwrap();
            })
            .await;
    }
}

struct BackpressuredResponses {
    released: Cell<bool>,
    stalled: RefCell<Option<oneshot::Sender<()>>>,
    waker: RefCell<Option<std::task::Waker>>,
    frames: Cell<usize>,
}
impl TurnResponseObserver for BackpressuredResponses {
    fn poll_ready(&self, cx: &mut std::task::Context<'_>) -> std::task::Poll<Result<()>> {
        if self.released.get() {
            return std::task::Poll::Ready(Ok(()));
        }
        if let Some(stalled) = self.stalled.borrow_mut().take() {
            let _ = stalled.send(());
        }
        *self.waker.borrow_mut() = Some(cx.waker().clone());
        std::task::Poll::Pending
    }
    fn start_send(
        &self,
        _: aiperf_core::model::exchange::endpoint_models::ParsedResponse,
    ) -> Result<()> {
        self.frames.set(self.frames.get() + 1);
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn settled_response_cancellation_retains_payload_through_backpressure() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (gate, started) = CountGate::new();
            let (stalled, wait_stalled) = oneshot::channel();
            let responses = BackpressuredResponses {
                released: Cell::new(false),
                stalled: RefCell::new(Some(stalled)),
                waker: RefCell::new(None),
                frames: Cell::new(0),
            };
            let anchor = RealClockAnchor::now();
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
            let executor =
                ThreadPerCoreProbe::new(AccountingBuilder(gate.clone()), 2, clock, anchor, None)
                    .unwrap()
                    .executor();
            executor.set_run_origin(0).unwrap();
            let mut reports =
                crate::phase_integration::accounting_fixture::report_channel(executor.as_ref(), 0);
            let cancellation = CancellationToken::new();
            let turn = PreparedTurn::from_turn(
                crate::phase_integration::accounting_fixture::scheduled_turn(),
                "fixture",
            );
            let dispatch = executor.execute_measured_streaming_cancellable(
                turn,
                context(),
                &|_| {},
                &responses,
                cancellation.clone(),
            );
            let release = async {
                wait_stalled.await.unwrap();
                cancellation.cancel();
                tokio::task::yield_now().await;
                responses.released.set(true);
                if let Some(waker) = responses.waker.borrow_mut().take() {
                    waker.wake();
                }
                started.await.unwrap();
                gate.release();
            };
            let (result, ()) = tokio::join!(dispatch, release);
            let result = result.unwrap();
            assert_eq!(
                result.result.as_ref().unwrap().outcome.terminal,
                ReplayTerminalStatus::Completed
            );
            assert_eq!(
                result.result.as_ref().unwrap().outcome.response_text,
                "genuine response"
            );
            assert_eq!(responses.frames.get(), 1);
            let (sealed, mut ready) = tokio::join!(
                executor.seal_reports(),
                crate::phase_integration::accounting_fixture::accept_reports(&mut reports, 1)
            );
            sealed.unwrap();
            assert!(!ready.pop().unwrap().ingest.unwrap().canceled);
            executor.shutdown().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn colocated_cancellation_before_response_retains_cancelled_not_failed_record() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (started, wait) = oneshot::channel();
            let gate = Arc::new(CountGate {
                stop_before_response: true,
                started: Mutex::new(Some(started)),
                ..Default::default()
            });
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let sink = build_colocated_for_probe(
                AccountingSink {
                    clock: clock.clone(),
                    gate,
                },
                None,
                clock,
            );
            let mut reports =
                crate::phase_integration::accounting_fixture::report_channel(sink.as_ref(), 0);
            let token = CancellationToken::new();
            let turn = PreparedTurn::from_turn(
                crate::phase_integration::accounting_fixture::scheduled_turn(),
                "fixture",
            );
            let dispatch =
                sink.execute_measured_cancellable(turn, context(), &|_| {}, token.clone());
            tokio::pin!(dispatch);
            poll_fn(|cx| {
                assert!(dispatch.as_mut().poll(cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            wait.await.unwrap();
            token.cancel();
            let canceled = dispatch.await.unwrap();
            assert_eq!(canceled.settlement.terminal, ReplayTerminalStatus::Canceled);
            let (sealed, ready) = tokio::join!(
                sink.seal_reports(),
                crate::phase_integration::accounting_fixture::accept_reports(&mut reports, 1)
            );
            sealed.unwrap();
            assert_eq!(ready.len(), 1);
            let records = sink.drain_records(10).unwrap();
            assert_eq!(records.len(), 1);
            assert!(records[0].1.canceled);
            assert!(!records[0].1.errored);
            sink.shutdown().await.unwrap();
        })
        .await;
}

fn capture_processor(
    capture: Rc<aiperf_engine::capture::execute::capture::RunCapture>,
) -> aiperf_engine::capture::execute::capture::CapturePhaseProcessor {
    aiperf_engine::capture::execute::capture::CapturePhaseProcessor {
        capture,
        phase: aiperf_core::model::metrics::Phase::Profiling,
        identity: aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
            phase_index: 0,
            authored_phase_index: Some(0),
            phase_name: "profiling".into(),
            phase_kind: aiperf_workloads::timing::phase::PhaseKind::Profiling,
            profiling_index: Some(0),
        },
        has_credit_timestamp: true,
        fanout: None,
    }
}

fn production_capture(
    clock: Rc<dyn Clock>,
) -> Rc<aiperf_engine::capture::execute::capture::RunCapture> {
    Rc::new(
        aiperf_engine::capture::execute::capture::RunCapture::from_policy(
            clock,
            0,
            MetricsConfig::default(),
            aiperf_engine::capture::execute::capture_service::RunCapturePolicy {
                is_raw_enabled: true,
                needs_live_record: true,
                needs_adaptive_record: true,
                is_exact_fold: false,
                drops_agentic_overflow_records: false,
            },
            Rc::new(aiperf_core::model::distributed::issuance::DirectIssuanceAuthority::new()),
            Default::default(),
        ),
    )
}

#[tokio::test(flavor = "current_thread")]
async fn configured_dispatcher_cancellation_retains_authoritative_adaptive_record() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use aiperf_workloads::adaptive::AdaptiveTerminalRecordSource;
            use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
            let (gate, started) = CountGate::new();
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let backend = build_colocated_for_probe(
                AccountingSink {
                    clock: clock.clone(),
                    gate: gate.clone(),
                },
                None,
                clock.clone(),
            );
            let capture = production_capture(clock.clone());
            let dispatcher = aiperf_engine::capture::execute::capture::ConfiguredDispatcher::new(
                backend.clone(),
                "fixture".into(),
                capture.clone(),
            );
            dispatcher.reports.configure().unwrap();
            let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
            let turn = crate::phase_integration::accounting_fixture::scheduled_turn();
            let uuid = turn.uuid;
            let credit = turn.to_issued_credit(1, 0, None);
            capture.on_adaptive_issue(&credit);
            let processor = capture_processor(capture.clone());
            processor.on_issue(&credit);
            let token = CancellationToken::new();
            let result = cancel_mid_count(
                dispatcher.dispatch_turn_cancellable(turn, &observer, &|_| {}, token.clone()),
                started,
                gate,
                token.clone(),
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(result.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(result.response_text, "genuine response");
            let (_, sample) = capture.take_terminal_sample(&credit, &result).unwrap();
            assert!(sample.is_some());
            assert!(capture.take_terminal_sample(&credit, &result).is_none());
            processor.process(&credit, &result).await.unwrap();
            dispatcher.finish_reports().await.unwrap();
            let record = capture.take_streaming_record(uuid).unwrap();
            assert!(!record.canceled && !record.errored);
            dispatcher.reports.seal_reports().await.unwrap();
            backend.shutdown().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn issuer_credit_placement_and_capture_processor_classify_once_for_both_placements() {
    for threaded in [false, true] {
        for phase_grace in [false, true] {
            for before_response in [false, true] {
                tokio::task::LocalSet::new()
                    .run_until(async {
                        let (started, wait) = oneshot::channel();
                        let gate = Arc::new(CountGate {
                            stop_before_response: before_response,
                            started: Mutex::new(Some(started)),
                            ..Default::default()
                        });
                        let anchor = RealClockAnchor::now();
                        let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
                        let backend: Rc<dyn RequestExecutor> = if threaded {
                            ThreadPerCoreProbe::new(AccountingBuilder(gate.clone()), 2, clock.clone(), anchor, None).unwrap().executor()
                        } else {
                            build_colocated_for_probe(
                                AccountingSink {
                                    clock: clock.clone(),
                                    gate: gate.clone(),
                                },
                                None,
                                clock.clone(),
                            )
                        };
                        backend.set_run_origin(0).unwrap();
                        let capture = production_capture(clock.clone());
                        let dispatcher =
                            Rc::new(aiperf_engine::capture::execute::capture::ConfiguredDispatcher::new(
                                backend.clone(),
                                "fixture".into(),
                                capture.clone(),
                            ));
                        dispatcher.reports.configure().unwrap();
                        let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                            clock,
                            0,
                            dispatcher.clone(),
                            aiperf_workloads::timing::StopConfig::default(),
                            true,
                            aiperf_workloads::timing::cancellation::Phase::Profiling,
                        );
                        runtime.enable_credit_dispatch_for_probe().unwrap();
                        let sampler: SharedWindowSampler =
                            Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(0))));
                        runtime.add_record_processor(Rc::new(capture_processor(capture.clone())));
                        runtime.add_record_processor(Rc::new(
                            aiperf_engine::capture::execute::capture::AdaptiveSamplerRecordProcessor {
                                source: capture,
                                sampler: sampler.clone(),
                            },
                        ));
                        let returns = aiperf_workloads::scheduling::scheduled::CreditReturnDemuxProbe::new(dispatcher.clone());
                        returns.attach(runtime.clone());
                        let token = CancellationToken::new();
                        let (settled, settled_rx) = oneshot::channel();
                        assert!(runtime.issue_turn_with_hooks_and_cancellation(
                            crate::phase_integration::accounting_fixture::scheduled_turn(),
                            0,
                            None,
                            Box::new(|_| {}),
                            Box::new(move |_, outcome| {
                                let outcome = outcome.clone();
                                Box::pin(async move {
                                    let _ = settled.send(outcome);
                                })
                            }),
                            Some(token.clone())
                        ));
                        wait.await.unwrap();
                        if phase_grace {
                            runtime.cancel_outstanding_credits_for_probe();
                        } else {
                            token.cancel();
                        }
                        if !before_response {
                            tokio::task::yield_now().await;
                            gate.release();
                        }
                        let outcome = settled_rx.await.unwrap();
                        assert_eq!(
                            outcome.terminal,
                            if before_response {
                                ReplayTerminalStatus::Canceled
                            } else {
                                ReplayTerminalStatus::Completed
                            }
                        );
                        if !before_response {
                            assert_eq!(outcome.response_text, "genuine response");
                        }
                        aiperf_engine::request::turn_execution::integration_support::finalize_terminal_processing_for_probe(&runtime).await;
                        let stats = sampler.borrow_mut().take(10);
                        assert_eq!(
                            stats.total(),
                            usize::from(!(phase_grace && before_response))
                        );
                        assert_eq!(stats.errors, 0);
                        assert_eq!(
                            stats.cancelled,
                            usize::from(before_response && !phase_grace)
                        );
                        assert_eq!(stats.completed(), usize::from(!before_response));
                        returns.detach(&runtime);
                        dispatcher.reports.seal_reports().await.unwrap();
                        backend.shutdown().await.unwrap();
                    })
                    .await;
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn routed_credit_cancel_before_settlement_returns_one_cancelled_record() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (started, wait) = oneshot::channel();
            let gate = Arc::new(CountGate {
                stop_before_response: true,
                started: Mutex::new(Some(started)),
                ..Default::default()
            });
            let anchor = RealClockAnchor::now();
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
            let executor = ThreadPerCoreProbe::new(AccountingBuilder(gate), 2, clock, anchor, None)
                .unwrap()
                .executor();
            executor.set_run_origin(0).unwrap();
            let mut reports =
                crate::phase_integration::accounting_fixture::report_channel(executor.as_ref(), 0);
            let token = CancellationToken::new();
            executor
                .clone()
                .credit_transport()
                .unwrap()
                .send_credit(RoutedCredit {
                    turn: PreparedTurn::from_turn(
                        crate::phase_integration::accounting_fixture::scheduled_turn(),
                        "fixture",
                    ),
                    context: context(),
                    cancellation: CreditCancellation::from_token(token.clone()),
                    responses: CreditResponses::none(),
                })
                .unwrap();
            wait.await.unwrap();
            token.cancel();
            let report = executor
                .clone()
                .credit_transport()
                .unwrap()
                .next_credit_report()
                .await
                .unwrap();
            let CreditReportKind::CreditReturn(canceled) = report.kind else {
                panic!("accepted cancellation must return exactly one measured credit")
            };
            assert_eq!(canceled.settlement.terminal, ReplayTerminalStatus::Canceled);
            let (sealed, ready) = tokio::join!(
                executor.seal_reports(),
                crate::phase_integration::accounting_fixture::accept_reports(&mut reports, 1)
            );
            sealed.unwrap();
            assert_eq!(ready.len(), 1);
            let records = executor.drain_records(10).unwrap();
            assert_eq!(records.len(), 1);
            assert!(records[0].1.canceled && !records[0].1.errored);
            executor.shutdown().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn already_cancelled_command_never_reaches_worker() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (gate, _) = CountGate::new();
            let anchor = RealClockAnchor::now();
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
            let executor = ThreadPerCoreProbe::new(AccountingBuilder(gate), 2, clock, anchor, None)
                .unwrap()
                .executor();
            executor.set_run_origin(0).unwrap();
            let mut reports =
                crate::phase_integration::accounting_fixture::report_channel(executor.as_ref(), 0);
            let token = CancellationToken::new();
            token.cancel();
            let result = executor
                .execute_measured_cancellable(
                    PreparedTurn::from_turn(
                        crate::phase_integration::accounting_fixture::scheduled_turn(),
                        "fixture",
                    ),
                    context(),
                    &|_| {},
                    token,
                )
                .await;
            assert!(result.is_err());
            let (sealed, ready) = tokio::join!(
                executor.seal_reports(),
                crate::phase_integration::accounting_fixture::accept_reports(&mut reports, 0)
            );
            sealed.unwrap();
            assert!(ready.is_empty());
            assert!(executor.drain_records(10).unwrap().is_empty());
            executor.shutdown().await.unwrap();
        })
        .await;
}

async fn reconcile_lost_test_delivery<B: ExecutionSinkBuilder>(
    probe: &ThreadPerCoreProbe<B>,
    reports: &mut mpsc::UnboundedReceiver<RequestReportDelivery>,
) {
    let executor = probe.executor();
    for worker in 0..probe.report_registry_count() {
        probe.recover_worker_reports(worker);
    }
    let delivery = reports
        .recv()
        .await
        .expect("lost accepted task has one explicit failed report");
    let error = delivery
        .result
        .expect_err("missing operation delivery is not report success");
    delivery.accepted.send(Err(error)).unwrap();
    assert!(executor.seal_reports().await.is_err());
    assert!(
        reports.try_recv().is_err(),
        "no second report for the same accepted operation"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn rejected_submission_retires_unaccepted_report_lease() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (gate, _) = CountGate::new();
            let anchor = RealClockAnchor::now();
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
            let executor_probe =
                ThreadPerCoreProbe::new(AccountingBuilder(gate), 2, clock, anchor, None).unwrap();
            let executor = executor_probe.executor();
            executor.set_run_origin(0).unwrap();
            let mut reports =
                crate::phase_integration::accounting_fixture::report_channel(executor.as_ref(), 0);
            let original = executor_probe.command_senders().unwrap();
            // The worker is gone, so its command channel is closed: the
            // submission is rejected after its tentative lease is registered.
            let (sender, receiver) = worker_command_channel_for_probe();
            drop(receiver);

            executor_probe.replace_command_senders(Some(vec![sender.clone(), sender]));
            let turn = PreparedTurn::from_turn(
                crate::phase_integration::accounting_fixture::scheduled_turn(),
                "fixture",
            );
            let uuid = turn.request.uuid;
            let result = executor
                .execute_measured_cancellable(turn, context(), &|_| {}, CancellationToken::new())
                .await;
            assert!(
                result.is_err(),
                "a closed worker channel rejects the submission"
            );
            assert!(
                executor_probe
                    .report_registry_membership(uuid)
                    .into_iter()
                    .all(|contains| !contains),
                "a rejected submission must roll back its tentative report lease"
            );
            executor_probe.replace_command_senders(Some(original));
            executor.seal_reports().await.unwrap();
            assert!(reports.try_recv().is_err());
            assert!(executor.drain_records(10).unwrap().is_empty());
            executor.shutdown().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn reply_closing_after_forwarded_cancellation_is_not_dispatch_failure() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (gate, _) = CountGate::new();
            let anchor = RealClockAnchor::now();
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
            let executor_probe =
                ThreadPerCoreProbe::new(AccountingBuilder(gate), 2, clock, anchor, None).unwrap();
            let executor = executor_probe.executor();
            executor.set_run_origin(0).unwrap();
            let mut reports =
                crate::phase_integration::accounting_fixture::report_channel(executor.as_ref(), 0);
            let original = executor_probe.command_senders().unwrap();
            let (sender, mut receiver) = worker_command_channel_for_probe();
            executor_probe.replace_command_senders(Some(vec![sender.clone(), sender]));
            let token = CancellationToken::new();
            let dispatch = executor.execute_measured_cancellable(
                PreparedTurn::from_turn(
                    crate::phase_integration::accounting_fixture::scheduled_turn(),
                    "fixture",
                ),
                context(),
                &|_| {},
                token.clone(),
            );
            let abandon = async {
                let command = receiver.recv().await.unwrap();
                assert_eq!(command.kind(), WorkerMessageKind::Command);
                token.cancel();
                command.command_cancellation().unwrap().cancelled().await;
                drop(command);
            };
            let (result, ()) = tokio::join!(dispatch, abandon);
            assert!(
                result.is_err(),
                "closed accepted delivery cannot invent a successful terminal"
            );
            drop(receiver);
            executor_probe.replace_command_senders(Some(original));
            reconcile_lost_test_delivery(&executor_probe, &mut reports).await;
            executor.shutdown().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn production_adaptive_phase_composition_has_one_terminal_feed() {
    use aiperf_workloads::timing::phase::{PhaseConfig, PhaseKind};
    use {
        aiperf_workloads::scheduled_phase::runtime::PhaseRuntimeProbeRequest,
        aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
        aiperf_workloads::scheduled_phase::runtime::build_phase_runtime_for_probe,
    };
    struct Idle;
    #[async_trait(?Send)]
    impl aiperf_workloads::scheduling::scheduled::Workload for Idle {
        fn name(&self) -> &'static str {
            "fixture"
        }
        async fn execute(
            &self,
            _: Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
        ) -> Result<()> {
            Ok(())
        }
    }
    struct ContextFactory(RefCell<Option<aiperf_workloads::timing::PhaseContext>>);
    impl aiperf_workloads::timing::PhaseExecutionFactory for ContextFactory {
        fn create(
            &self,
            _: &PhaseConfig,
            context: aiperf_workloads::timing::PhaseContext,
        ) -> Rc<dyn aiperf_workloads::timing::PhaseExecution> {
            *self.0.borrow_mut() = Some(context);
            Rc::new(aiperf_workloads::timing::NoopPhaseExecution)
        }
    }
    for threaded in [false, true] {
        for credit_dispatch in [false, true] {
            for exit in [
                "pre_issue_cancel",
                "workload_cancel",
                "phase_cancel",
                "failed",
            ] {
                tokio::task::LocalSet::new()
                    .run_until(async {
                        let (started, wait) = oneshot::channel();
                        let gate = Arc::new(CountGate {
                            stop_before_response: exit != "failed",
                            fail_dispatch: exit == "failed",
                            started: Mutex::new(Some(started)),
                            ..Default::default()
                        });
                        let anchor = RealClockAnchor::now();
                        let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
                        let backend: Rc<dyn RequestExecutor> = if threaded {
                            ThreadPerCoreProbe::new(AccountingBuilder(gate), 2, clock.clone(), anchor, None).unwrap().executor()
                        } else {
                            build_colocated_for_probe(
                                AccountingSink {
                                    clock: clock.clone(),
                                    gate,
                                },
                                None,
                                clock.clone(),
                            )
                        };
                        backend.set_run_origin(0).unwrap();
                        let capture = production_capture(clock.clone());
                        let dispatcher =
                            Rc::new(aiperf_engine::capture::execute::capture::ConfiguredDispatcher::new(
                                backend.clone(),
                                "fixture".into(),
                                capture.clone(),
                            ));
                        dispatcher.reports.configure().unwrap();
                        let source = capture.clone();
                        let phase: aiperf_core::protocol::protocol_dto::PhaseSpec =
                        serde_json::from_value(serde_json::json!({
                            "type": "constant", "name": "profiling",
                            "exclude_from_results": false, "duration": 100.0, "rate": 1.0,
                            "adaptive_scale": {
                                "control_variable": "request_rate", "minimum": 1.0, "maximum": 2.0,
                                "assessment_period_seconds": 10.0, "sustain_duration_seconds": 10.0,
                                "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
                                "step_policy": "fixed_percent_step", "base_step": 1,
                                "max_step_multiplier": 1, "step_percent": 10.0,
                                "sla_filters": [{"metric_tag": "request_latency", "stat": "p95",
                                    "op": "le", "threshold": 1000.0}]
                            }
                        })).unwrap();
                        let tmp = tempfile::tempdir().unwrap();
                        let intervals: Rc<
                            RefCell<Box<dyn aiperf_workloads::adaptive::IntervalGenerator>>,
                        > = Rc::new(RefCell::new(Box::new(
                            aiperf_workloads::adaptive::intervals::Constant::new(1.0).unwrap(),
                        )));
                        let extension = aiperf_workloads::scheduled_phase::adaptive::adaptive_runtime_extension(
                            &phase,
                            "fixture",
                            tmp.path(),
                            Some(0),
                            Some(0),
                            None,
                            intervals,
                            None,
                            None,
                            None,
                            Some(source),
                            None,
                        )
                        .unwrap()
                        .unwrap();
                        let config = PhaseConfig::new(
                            "profiling",
                            PhaseKind::Profiling,
                            aiperf_workloads::timing::StopConfig::default(),
                        );
                        let factory = Rc::new(ContextFactory(RefCell::new(None)));
                        let _runner = aiperf_workloads::timing::ClockPhaseRunner::new(
                            config.clone(),
                            clock.clone(),
                            Rc::new(aiperf_workloads::timing::NoopPhaseObserver),
                            factory.clone(),
                        )
                        .unwrap();
                        let context = factory.0.borrow().clone().unwrap();
                        let mut plan = ScheduledPhasePlan::new(
                            config.clone(),
                            Rc::new(Idle),
                            aiperf_workloads::scheduling::scheduled::ScheduledAncillaryPolicies::default(),
                        )
                        .with_credit_dispatch(credit_dispatch);
                        plan.runtime_extension = Some(extension);
                        let built = build_phase_runtime_for_probe(PhaseRuntimeProbeRequest {
                                clock,
                                native_results: aiperf_results::metrics::native_report_observer_factory(),
                                dispatcher: dispatcher.clone(),
                                config: &config,
                                plan,
                                start_ns: 0,
                                phase_start_ns: 0,
                                context,
                            })
                            .unwrap();
                        let sampler = built.sampler_witness().unwrap();
                        let runtime = built.runtime();
                        runtime.add_record_processor(Rc::new(capture_processor(
                            capture.clone(),
                        )));
                        let returns = aiperf_workloads::scheduling::scheduled::CreditReturnDemuxProbe::new(dispatcher.clone());
                        returns.attach(runtime.clone());
                        let token = CancellationToken::new();
                        if exit == "pre_issue_cancel" {
                            token.cancel();
                        }
                        let (settled, settled_rx) = oneshot::channel();
                        assert!(runtime.issue_turn_with_hooks_and_cancellation(
                            crate::phase_integration::accounting_fixture::scheduled_turn(),
                            0,
                            None,
                            Box::new(|_| {}),
                            Box::new(move |_, outcome| {
                                let outcome = outcome.clone();
                                Box::pin(async move {
                                    let _ = settled.send(outcome);
                                })
                            }),
                            Some(token.clone()),
                        ));
                        if exit != "failed" && exit != "pre_issue_cancel" {
                            tokio::time::timeout(std::time::Duration::from_secs(5), wait)
                                .await
                                .unwrap_or_else(|_| {
                                    panic!("start {threaded} {credit_dispatch} {exit}")
                                })
                                .unwrap();
                            if exit == "phase_cancel" {
                                if credit_dispatch {
                                    runtime.cancel_outstanding_credits_for_probe();
                                } else {
                                    aiperf_workloads::timing::scheduler::LocalTaskScheduler::cancel_all(
                                        runtime.scheduler().as_ref(),
                                    );
                                }
                            } else {
                                token.cancel();
                            }
                        }
                        let outcome =
                            tokio::time::timeout(std::time::Duration::from_secs(5), settled_rx)
                                .await
                                .unwrap_or_else(|_| {
                                    panic!("settle {threaded} {credit_dispatch} {exit}")
                                });
                        let outcome = if exit == "phase_cancel" && !credit_dispatch {
                            assert!(
                                outcome.is_err(),
                                "aborted local task cannot publish a completion hook"
                            );
                            None
                        } else {
                            Some(outcome.unwrap())
                        };
                        aiperf_engine::request::turn_execution::integration_support::finalize_terminal_processing_for_probe(&runtime).await;
                        let stats = sampler.borrow_mut().take(10);
                        assert_eq!(
                            stats.cancelled,
                            usize::from(exit == "workload_cancel" || exit == "pre_issue_cancel")
                        );
                        assert_eq!(stats.errors, usize::from(exit == "failed"));
                        assert_eq!(stats.total(), usize::from(exit != "phase_cancel"));
                        if let Some(outcome) = outcome {
                            assert_eq!(
                                outcome.terminal,
                                if exit == "failed" {
                                    ReplayTerminalStatus::Failed
                                } else {
                                    ReplayTerminalStatus::Canceled
                                }
                            );
                        }
                        returns.detach(&runtime);
                        dispatcher.reports.seal_reports().await.unwrap();
                        backend.shutdown().await.unwrap();
                    })
                    .await;
            }
        }
    }
}

#[cfg(all(feature = "test-util", feature = "grpc"))]
#[tokio::test(flavor = "current_thread")]
async fn closed_cancellable_grpc_cancel_reply_returns_none() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (events, _events_rx) = mpsc::unbounded_channel();
            let anchor = RealClockAnchor::now();
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
            let executor_probe = ThreadPerCoreProbe::new(
                crate::phase_integration::accounting_grpc_fixture::RoutedCancellationBuilder {
                    request_id: Uuid::nil(),
                    events,
                },
                2,
                clock,
                anchor,
                None,
            )
            .unwrap();
            let executor = executor_probe.executor();
            executor.set_run_origin(0).unwrap();
            let mut reports =
                crate::phase_integration::accounting_fixture::report_channel(executor.as_ref(), 0);
            let original = executor_probe.command_senders().unwrap();
            let (sender, mut receiver) = worker_command_channel_for_probe();
            executor_probe.replace_command_senders(Some(vec![sender.clone(), sender]));
            let token = CancellationToken::new();
            let turn = PreparedTurn::from_turn(
                crate::phase_integration::accounting_fixture::scheduled_turn(),
                "fixture",
            );
            let dispatch =
                executor.execute_measured_cancellable(turn, context(), &|_| {}, token.clone());
            tokio::pin!(dispatch);
            poll_fn(|cx| {
                assert!(dispatch.as_mut().poll(cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            let command = receiver.recv().await.unwrap();
            assert_eq!(command.kind(), WorkerMessageKind::CancellableGrpc);
            token.cancel();
            drop(command);
            assert!(
                dispatch.await.is_err(),
                "closed accepted delivery is explicit, never a fabricated cancellation result"
            );
            drop(receiver);
            executor_probe.replace_command_senders(Some(original));
            reconcile_lost_test_delivery(&executor_probe, &mut reports).await;
            executor.shutdown().await.unwrap();
        })
        .await;
}
