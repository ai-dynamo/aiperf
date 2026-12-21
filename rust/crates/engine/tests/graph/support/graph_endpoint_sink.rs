// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared `engine`-gated test sink dispatching graph nodes through the
//! product's prepared-endpoint [`GraphEndpointRuntime`] seam.
//!
//! This is the integration-test counterpart sink for graph transport tests:
//! the graph transport tests need a live `GraphSink<OpenAiChatMessage>` over a
//! real HTTP server, but must not depend on `StreamingGraphEndpointSink`
//! (`workloads/src/streaming/graph_dispatch.rs`), which lives behind the stricter
//! `streaming` feature. It deliberately mirrors that sink's dispatch sequence:
//! materialize through [`GraphEndpointRuntime`], dispatch in an owned local task,
//! and return the useful [`GraphReply`] before that task completes ordinary
//! reporting. The suite driver explicitly seals those reports on its reactor.
//!
//! Cargo compiles this module separately into each including test binary, and
//! no single one uses every item (the streaming end-to-end test wants only
//! [`prepared_chat_runtime`]), so unused items here are expected.
#![allow(dead_code)]

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use aiperf_workloads::graph::materialize::GraphPrompt;
use anyhow::{Result, anyhow, ensure};
use async_trait::async_trait;
use futures::FutureExt;

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::observer::ObserverTee;
use aiperf_core::endpoints::models::Turn;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata;
use aiperf_core::model::metrics::{MetricsConfig, Phase};
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::dispatch::{
    IngestDemand, OperationControlPolicy, OperationSettlement, PendingRequestReport, ReportDemand,
    RequestReportError, RequestTokenCounts,
};
use aiperf_core::request_execution::token_accounting::{
    AuthoredInputTokenCounter, RecordTokenAccounting,
};
use aiperf_core::request_execution::{MeasuredContext, PreparedEndpointBinding, PreparedTurn};
use aiperf_core::transport_http_wire::models::HttpVersion;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_workloads::graph::sink::{GraphDispatchOptions, GraphReply, GraphSink};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;
use {
    aiperf_core::request_execution::measure::begin_measured_request,
    aiperf_core::request_execution::measure::complete_request_report,
    aiperf_core::request_execution::measure::freeze_request_report,
    aiperf_core::request_execution::measure::reconcile_failed_request_report,
};
use {
    aiperf_engine::graph::execution::GraphCaptureSwitches,
    aiperf_engine::graph::execution::GraphEndpointRequest,
    aiperf_engine::graph::execution::GraphEndpointRuntime,
    aiperf_engine::graph::execution::GraphEndpointRuntimeFactory,
    aiperf_engine::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory,
};

/// Prepare one worker-local `chat` endpoint runtime bound to `base_url`.
///
/// `http2` selects cleartext HTTP/2 prior knowledge, for the h2c coverage
/// these graph transport tests need.
pub fn prepared_chat_runtime(
    clock: Rc<dyn Clock>,
    base_url: &str,
    model: &str,
    http2: bool,
) -> Rc<dyn GraphEndpointRuntime> {
    let origin_ns = clock.now_ns();
    prepared_chat_runtime_at_origin(clock, origin_ns, base_url, model, http2)
}

fn prepared_chat_runtime_at_origin(
    clock: Rc<dyn Clock>,
    run_origin_ns: i64,
    base_url: &str,
    model: &str,
    http2: bool,
) -> Rc<dyn GraphEndpointRuntime> {
    let mut client = aiperf_core::transport_http_wire::config::ClientConfig::default();
    if http2 {
        client.http_version = HttpVersion::Http2PriorKnowledge;
    }
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().expect("builtin endpoint registry"),
        Arc::new(vec![ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: EndpointId::new("chat").expect("chat endpoint id"),
            config: RawEndpointConfig {
                urls: vec![base_url.to_owned()],
                streaming: true,
                ..RawEndpointConfig::default()
            },
            connection_reuse: ConnectionReuseStrategy::Pooled,
            client,
            session_header: None,
        }]),
        Some(RecordTokenAccounting::new(
            Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            Arc::new(AuthoredInputTokenCounter),
        )),
        Arc::new(
            aiperf_engine::request::http_execution::HttpNativeExecution::new(Arc::new(
                aiperf_engine::request::turn_execution::HttpExecutionFactory,
            )),
        ),
        None,
        GraphCaptureSwitches::default(),
    )
    .expect("prepared graph endpoint factory");
    GraphEndpointRuntimeFactory::prepare_worker(&factory, clock, run_origin_ns, model)
        .expect("prepared graph endpoint runtime")
}

/// Minimal live `GraphSink` over a prepared endpoint runtime.
pub struct EndpointGraphSink {
    clock: Rc<dyn Clock>,
    endpoint_runtime: Rc<dyn GraphEndpointRuntime>,
    observer: Rc<dyn RequestObserver>,
    model: String,
    default_max_tokens: usize,
    run_origin_ns: i64,
    reports: RefCell<JoinSet<Result<()>>>,
    accepting: Cell<bool>,
    submitted: Cell<usize>,
    completed: Rc<Cell<usize>>,
}

impl EndpointGraphSink {
    /// Build a sink targeting `base_url` for `model` over a fresh runtime.
    pub fn new(
        clock: Rc<dyn Clock>,
        base_url: &str,
        model: &str,
        observer: Rc<dyn RequestObserver>,
        default_max_tokens: usize,
        http2: bool,
    ) -> Self {
        let run_origin_ns = clock.now_ns();
        let endpoint_runtime =
            prepared_chat_runtime_at_origin(clock.clone(), run_origin_ns, base_url, model, http2);
        Self {
            clock,
            endpoint_runtime,
            observer,
            model: model.to_owned(),
            default_max_tokens,
            run_origin_ns,
            reports: RefCell::new(JoinSet::new()),
            accepting: Cell::new(true),
            submitted: Cell::new(0),
            completed: Rc::new(Cell::new(0)),
        }
    }

    /// Join the accepted report cohort without using producer EOF as completion.
    pub async fn finish_reports(&self) -> Result<()> {
        let cohort = self.submitted.get();
        let mut reports = self.reports.take();
        let mut failures = Vec::new();
        while let Some(report) = reports.join_next().await {
            match report {
                Ok(Ok(())) => {}
                Ok(Err(error)) => failures.push(format!("{error:#}")),
                Err(_) => failures.push("owned graph fixture report task panicked".into()),
            }
        }
        if self.completed.get() != cohort {
            failures.push("accepted graph fixture report census is incomplete".into());
        }
        ensure!(
            failures.is_empty(),
            "graph fixture reports failed: {}",
            failures.join("; ")
        );
        Ok(())
    }

    /// Close admission and join every operation/report before its reactor exits.
    pub async fn seal_reports(&self) -> Result<()> {
        self.accepting.set(false);
        self.finish_reports().await
    }
}

#[async_trait(?Send)]
impl GraphSink<OpenAiChatMessage> for EndpointGraphSink {
    async fn dispatch(
        &self,
        node_id: &str,
        messages: GraphPrompt,
        max_tokens: Option<usize>,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        self.dispatch_with_options(
            node_id,
            messages,
            max_tokens,
            GraphDispatchOptions::default(),
            on_first_token,
        )
        .await
    }

    /// The flat fast path dispatches typed requests with context: forward to
    /// the options-aware implementation so cancellation still applies. This
    /// transport-only fixture never reads the typed fields.
    async fn dispatch_request_with_context(
        &self,
        node_id: &str,
        request: aiperf_workloads::graph::materialize::MaterializedGraphRequest,
        _context: &aiperf_workloads::graph::sink::GraphDispatchContext,
        options: GraphDispatchOptions,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        self.dispatch_with_options(
            node_id,
            request.prompt,
            request.max_tokens,
            options,
            on_first_token,
        )
        .await
    }

    async fn dispatch_with_options(
        &self,
        _node_id: &str,
        messages: GraphPrompt,
        max_tokens: Option<usize>,
        options: GraphDispatchOptions,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        let max_output_tokens = max_tokens.unwrap_or(self.default_max_tokens);
        let turn = Turn {
            model: Some(self.model.clone()),
            max_tokens: Some(u32::try_from(max_output_tokens).unwrap_or(u32::MAX)),
            ..Turn::default()
        };
        let dispatch = self.endpoint_runtime.materialize(
            GraphEndpointRequest::new(
                uuid::Uuid::new_v4(),
                self.model.clone(),
                turn,
                true,
                max_output_tokens,
                "graph-endpoint-test".to_owned(),
                Phase::Profiling,
            )
            // This transport-only fixture authors a known zero; it does not
            // estimate prompt tokens. Absence coverage uses the native observer.
            .with_program_prompt(Some(messages))
            .with_authored_input_tokens(Some(0))
            .with_cancel_after_ns(options.cancel_after_ns),
        )?;
        let (transport, request, endpoint, input_tokens, grpc_operation) = dispatch.into_parts();
        ensure!(
            grpc_operation.is_none(),
            "HTTP chat fixture does not support typed gRPC operations"
        );
        ensure!(
            self.accepting.get(),
            "graph fixture report cohort is sealed"
        );
        let uuid = request.uuid;
        let input_tokens = input_tokens.ok_or_else(|| {
            anyhow!("transport-only graph fixture lost its explicit authored input count")
        })?;
        let context = MeasuredContext {
            credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            arrival_ns: self.clock.now_ns().saturating_sub(self.run_origin_ns),
            input_length: usize::try_from(input_tokens).unwrap_or(usize::MAX),
            requested_output_length: max_output_tokens,
            metadata: RequestMetricMetadata::default(),
            report: ReportDemand {
                ingest: IngestDemand::None,
                raw_exchange: false,
                response_capture: false,
            },
            control_policy: OperationControlPolicy {
                context_overflow_substrings: Arc::from([]),
                classify_context_overflow:
                    aiperf_workloads::agentx::scenario::is_context_overflow_response,
            },
        };
        let native = Rc::new(NativeMetricsObserver::new(
            self.clock.clone(),
            self.run_origin_ns,
            MetricsConfig::default(),
        ));
        begin_measured_request(native.as_ref(), uuid, &context);
        self.observer.on_arrival(
            uuid,
            context.arrival_ns,
            context.input_length,
            max_output_tokens,
        );
        let caller = self.observer.clone();
        let observer = ObserverTee::new(vec![native.clone(), caller.clone()]);
        let mut pending = PendingRequestReport::new(uuid, context.report, context.control_policy);
        let PreparedEndpointBinding::Prepared(prepared_endpoint) = &endpoint;
        pending.prepared_endpoint = Some(prepared_endpoint.clone());
        pending.data_policy = Some(TurnDataPolicy::ordinary());
        let turn = PreparedTurn {
            parent_correlation_id: None,
            is_spawn: false,
            runtime_session_id: "graph-endpoint-test".into(),
            responses_continuation_keys: None,
            request,
            model: self.model.clone(),
            endpoint,
            endpoint_aware: true,
            allows_response_chaining: true,
            data_policy: TurnDataPolicy::ordinary(),
            deferred: None,
        };
        let clock = self.clock.clone();
        let origin_ns = self.run_origin_ns;
        let completed = self.completed.clone();
        let cancellation = CancellationToken::new();
        let guard = cancellation.clone().drop_guard();
        let (events, mut receiver) = mpsc::unbounded_channel();
        self.submitted.set(self.submitted.get() + 1);
        self.reports.borrow_mut().spawn_local(async move {
            let operation = {
                let first = |_: i64| { let _ = events.send(DispatchEvent::FirstToken); };
                let operation = async {
                    let dispatch = transport.dispatch_collect(turn, &observer, &first, &mut pending);
                    tokio::pin!(dispatch);
                    tokio::select! {
                        biased;
                        result = &mut dispatch => result,
                        () = cancellation.cancelled() => {
                            if native.is_response_settled(uuid) { dispatch.await } else { Err(FixtureWaiterCancelled.into()) }
                        }
                    }
                };
                std::panic::AssertUnwindSafe(operation).catch_unwind().await
                    .unwrap_or_else(|_| Err(anyhow!("graph fixture transport operation panicked")))
            };
            let settlement = pending.settlement.unwrap_or_else(|| OperationSettlement {
                terminal: operation.as_ref().map_or_else(
                    |error| if error.is::<FixtureWaiterCancelled>() { ReplayTerminalStatus::Canceled } else { ReplayTerminalStatus::Failed },
                    |result| result.outcome.terminal,
                ),
                at_ns: operation.as_ref().map_or_else(
                    |_| clock.now_ns().saturating_sub(origin_ns),
                    |result| result.outcome.end_ns.saturating_sub(origin_ns),
                ),
            });
            let finalized = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| transport.finalize_dispatch_report(&mut pending, settlement)));
            match finalized {
                Ok(Ok(())) => {}
                Ok(Err(error)) => pending.latch_report_error(error),
                Err(_) => pending.latch_report_error(RequestReportError::TaskPanicked),
            }
            if let Err(error) = freeze_request_report(native.as_ref(), &mut pending, settlement) {
                pending.latch_report_error(error);
            }
            let reply = operation.map(|result| match result.outcome.terminal {
                ReplayTerminalStatus::Completed => GraphReply::from_text(result.outcome.response_text),
                ReplayTerminalStatus::Canceled => GraphReply::cancelled(),
                // Mirrors the production node-task mapping: a post-send
                // policy cancellation settles as an errored 499 record but
                // resolves the graph node as cancelled, never failed.
                ReplayTerminalStatus::Failed
                    if result.outcome.model_response.error_kind.as_deref() == Some("cancelled") =>
                {
                    GraphReply::cancelled()
                }
                ReplayTerminalStatus::Rejected | ReplayTerminalStatus::Failed => GraphReply::failed(),
            });
            let _ = events.send(DispatchEvent::Completed(reply));
            // The same owned task retains reporting after the graph can use its reply.
            let report = std::panic::AssertUnwindSafe(async {
                let counts = std::mem::replace(&mut pending.counts, RequestTokenCounts::NotRequested);
                let counts = match counts {
                    RequestTokenCounts::Pending(counts) => counts.resolve().await.map(Some).map_err(RequestReportError::TokenCounts),
                    RequestTokenCounts::Ready(counts) => Ok(Some(counts)),
                    RequestTokenCounts::NotRequested => Ok(None),
                };
                match counts {
                    Ok(Some(counts)) => {
                        if let Some(visible) = counts.visible {
                            caller.on_visible_output_tokens(uuid, visible.output, visible.reasoning);
                        }
                        if let Some(input) = counts.input {
                            caller.on_input_tokens(uuid, input);
                        }
                        pending.counts = RequestTokenCounts::Ready(counts);
                    }
                    Ok(None) => {}
                    Err(error) => pending.latch_report_error(error),
                }
                complete_request_report(native.as_ref(), &mut pending).await.map(|_| ())
            }).catch_unwind().await.unwrap_or(Err(RequestReportError::TaskPanicked));
            if let Err(error) = &report {
                pending.latch_report_error(error.clone());
                let _ = reconcile_failed_request_report(native.as_ref(), &mut pending);
            }
            caller.on_terminal_at(uuid, settlement.terminal, settlement.at_ns);
            completed.set(completed.get() + 1);
            report.map_err(anyhow::Error::new)
        });
        while let Some(event) = receiver.recv().await {
            match event {
                DispatchEvent::FirstToken => on_first_token(),
                DispatchEvent::Completed(result) => {
                    guard.disarm();
                    return result;
                }
            }
        }
        Err(anyhow!(
            "owned graph operation closed before execution delivery"
        ))
    }
}

#[derive(Debug, thiserror::Error)]
#[error("graph fixture waiter cancelled")]
struct FixtureWaiterCancelled;

enum DispatchEvent {
    FirstToken,
    Completed(Result<GraphReply<OpenAiChatMessage>>),
}

/// Run the real graph executor and its explicit report seal on one injected reactor.
pub fn run_trace_with_reports(
    graph: Rc<aiperf_core::model::graph::model::GraphRecord>,
    trace: aiperf_core::model::graph::model::TraceRecord,
    materializer: Rc<dyn aiperf_workloads::graph::materialize::PromptMaterializer>,
    sink: Rc<EndpointGraphSink>,
    time_base: aiperf_workloads::graph::run::TimeBase,
) -> Result<aiperf_workloads::graph::executor::TraceResult> {
    ensure!(
        time_base == aiperf_workloads::graph::run::TimeBase::Wall,
        "HTTP graph fixture requires the real injected clock"
    );
    let result = Rc::new(RefCell::new(None));
    let slot = result.clone();
    let clock = sink.clock.clone();
    let outcome = aiperf_core::clock::drive_real(clock, move |handle| async move {
        let execution = std::panic::AssertUnwindSafe(async {
            if let Some(error) = aiperf_workloads::graph::validate::validate(&graph)
                .into_iter()
                .next()
            {
                return Err(anyhow!(error.0));
            }
            ensure!(
                !graph.state.values().any(|spec| spec.unused_output),
                "run_trace requires observable outputs; unused_output channels are unsupported"
            );
            let executor = aiperf_workloads::graph::executor::TraceExecutor::new(
                graph,
                materializer,
                sink.clone(),
                handle.clone(),
                Default::default(),
            )?;
            let context = executor.build_context(trace)?;
            executor.schedule_entries(&context);
            handle.wait_idle().await;
            let result = context.abort.borrow().clone().map(Err).unwrap_or_else(|| {
                aiperf_workloads::graph::executor::TraceExecutor::<OpenAiChatMessage>::result(
                    &context,
                )
            });
            result.map_err(anyhow::Error::new)
        })
        .catch_unwind()
        .await
        .unwrap_or_else(|_| Err(anyhow!("graph fixture execution panicked")));
        let reporting = sink.seal_reports().await;
        *slot.borrow_mut() = Some(match (execution, reporting) {
            (Ok(value), Ok(())) => Ok(value),
            (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
            (Err(error), Err(report)) => {
                Err(error.context(format!("graph reports also failed: {report:#}")))
            }
        });
    });
    ensure!(!outcome.deadlocked, "graph fixture reactor deadlocked");
    result
        .borrow_mut()
        .take()
        .ok_or_else(|| anyhow!("graph fixture produced no result"))?
}
