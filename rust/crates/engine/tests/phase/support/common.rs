// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared integration-test helpers.

#![allow(dead_code)]

use std::panic::AssertUnwindSafe;
use std::rc::Rc;

use async_trait::async_trait;
use futures::FutureExt;
use tokio_util::sync::CancellationToken;

use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::request_execution::dispatch::{
    Dispatcher, IngestDemand, MeasuredContext, OperationControlPolicy, OperationSettlement,
    PendingRequestReport, PreparedEndpointBinding, PreparedTurn, ReportDemand, RequestReportError,
    RequestTokenCounts,
};
use aiperf_results::metrics::observer::NativeMetricsObserver;
use {
    aiperf_core::request_execution::measure::begin_measured_request,
    aiperf_core::request_execution::measure::complete_request_report,
    aiperf_core::request_execution::measure::freeze_request_report,
    aiperf_core::request_execution::measure::reconcile_failed_request_report,
};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
use aiperf_core::registry::EndpointId;
use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_engine::transports::http::sink::TransportSink;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    PreparedTurnEndpointResolver, prepare_resident_dataset,
};
use aiperf_workloads::scheduling::ancillary::{
    AncillaryTimingConfig, parse_base_urls, url_selector,
};
use aiperf_workloads::scheduling::fixed_schedule::{
    DatasetFixedScheduleSource, FixedScheduleConfig, FixedScheduleWorkload,
};
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, ScheduledRunReport, SingleTurnDatasetWorkload, TurnDispatcher,
    Workload,
};
use aiperf_workloads::scheduling::user_centric::{UserCentricConfig, UserCentricWorkload};
use aiperf_workloads::timing::{Phase, StopConfig};
use {
    aiperf_engine::phase::phase_runtime::run_scheduled_workload_with_ancillary,
    aiperf_engine::phase::phase_runtime::run_scheduled_workload_with_processors,
};

/// Test-local scheduled composition over the public transport/report boundaries.
/// The original dispatch future completes its own reports before returning.
pub struct FixtureHttpDispatcher {
    sink: TransportSink,
    clock: Rc<dyn Clock>,
    origin_ns: i64,
    model: String,
}

impl FixtureHttpDispatcher {
    /// Retain the same clock, origin and model used to prepare this sink.
    pub fn new(sink: TransportSink, clock: Rc<dyn Clock>, origin_ns: i64, model: String) -> Self {
        Self {
            sink,
            clock,
            origin_ns,
            model,
        }
    }

    async fn dispatch_reported(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> anyhow::Result<Option<TurnDispatchOutcome>> {
        let credit_phase = turn.credit_phase;
        let turn = PreparedTurn::from_turn(turn, &self.model);
        let uuid = turn.request.uuid;
        let native = NativeMetricsObserver::new(
            self.clock.clone(),
            self.origin_ns,
            MetricsConfig::default(),
        );
        let context = MeasuredContext {
            credit_phase,
            arrival_ns: self.clock.now_ns().saturating_sub(self.origin_ns),
            input_length: turn.request.input_length,
            requested_output_length: turn.request.max_output_tokens,
            metadata: Default::default(),
            report: ReportDemand {
                ingest: IngestDemand::None,
                raw_exchange: false,
                response_capture: false,
            },
            control_policy: OperationControlPolicy {
                context_overflow_substrings: std::sync::Arc::from([]),
                classify_context_overflow:
                    aiperf_workloads::agentx::scenario::is_context_overflow_response,
            },
        };
        begin_measured_request(&native, uuid, &context);
        let mut pending = PendingRequestReport::new(uuid, context.report, context.control_policy);
        let PreparedEndpointBinding::Prepared(endpoint) = &turn.endpoint;
        pending.prepared_endpoint = Some(endpoint.clone());
        pending.data_policy = Some(turn.data_policy);
        let operation = AssertUnwindSafe(async {
            let dispatch = self
                .sink
                .dispatch_collect(turn, observer, first, &mut pending);
            tokio::pin!(dispatch);
            tokio::select! {
                biased;
                result = &mut dispatch => result,
                () = cancellation.cancelled() => {
                    if observer.is_response_settled(uuid) { dispatch.await }
                    else { Err(FixtureHttpCancelled.into()) }
                }
            }
        })
        .catch_unwind()
        .await
        .unwrap_or_else(|_| Err(anyhow::anyhow!("fixture HTTP operation panicked")));
        let settlement = pending.settlement.unwrap_or_else(|| OperationSettlement {
            terminal: operation.as_ref().map_or_else(
                |error| {
                    if error.is::<FixtureHttpCancelled>() {
                        ReplayTerminalStatus::Canceled
                    } else {
                        ReplayTerminalStatus::Failed
                    }
                },
                |result| result.outcome.terminal,
            ),
            at_ns: operation.as_ref().map_or_else(
                |_| self.clock.now_ns().saturating_sub(self.origin_ns),
                |result| result.outcome.end_ns.saturating_sub(self.origin_ns),
            ),
        });
        match std::panic::catch_unwind(AssertUnwindSafe(|| {
            self.sink.finalize_dispatch_report(&mut pending, settlement)
        })) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => pending.latch_report_error(error),
            Err(_) => pending.latch_report_error(RequestReportError::TaskPanicked),
        }
        if let Err(error) = freeze_request_report(&native, &mut pending, settlement) {
            pending.latch_report_error(error);
        }
        let reporting = AssertUnwindSafe(async {
            match std::mem::replace(&mut pending.counts, RequestTokenCounts::NotRequested) {
                RequestTokenCounts::Pending(counts) => {
                    pending.counts = RequestTokenCounts::Ready(
                        counts
                            .resolve()
                            .await
                            .map_err(RequestReportError::TokenCounts)?,
                    );
                }
                counts => pending.counts = counts,
            }
            if let RequestTokenCounts::Ready(counts) = &pending.counts {
                if let Some(visible) = counts.visible {
                    observer.on_visible_output_tokens(uuid, visible.output, visible.reasoning);
                }
                if let Some(input) = counts.input {
                    observer.on_input_tokens(uuid, input);
                }
            }
            complete_request_report(&native, &mut pending)
                .await
                .map(|_| ())
        })
        .catch_unwind()
        .await
        .unwrap_or(Err(RequestReportError::TaskPanicked));
        if let Err(error) = &reporting {
            pending.latch_report_error(error.clone());
        }
        let reconciled = reconcile_failed_request_report(&native, &mut pending);
        observer.on_terminal_at(uuid, settlement.terminal, settlement.at_ns);
        reporting.and(reconciled).map_err(|error| {
            let error = anyhow::Error::new(error);
            match &operation {
                Err(primary) => error.context(format!("fixture execution failed: {primary}")),
                Ok(_) => error,
            }
        })?;
        match operation {
            Err(error) if error.is::<FixtureHttpCancelled>() => Ok(None),
            Err(error) => Err(error),
            Ok(result) => Ok(Some(result.outcome)),
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("fixture HTTP dispatch canceled")]
struct FixtureHttpCancelled;

#[async_trait(?Send)]
impl TurnDispatcher for FixtureHttpDispatcher {
    fn inference_dimensions(
        &self,
        turn: &TurnToSend,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        let prepared = PreparedTurn::from_turn(turn.clone(), &self.model);
        let mut dimensions = self.sink.inference_dimensions(&prepared.request);
        dimensions.model = Some(prepared.model);
        dimensions
    }

    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        first: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.dispatch_reported(turn, observer, first, CancellationToken::new())
            .await?
            .ok_or_else(|| anyhow::anyhow!("uncancelled fixture dispatch lost its outcome"))
    }

    async fn dispatch_turn_cancellable(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> anyhow::Result<Option<TurnDispatchOutcome>> {
        self.dispatch_reported(turn, observer, first, cancellation)
            .await
    }
}

/// Build a conversation source over the live native dataset + prepared chat
/// endpoint path from an inline `multi_turn` conversation array.
pub async fn prepared_source_from_conversations(
    conversations: serde_json::Value,
    model: &str,
    default_output_tokens: usize,
) -> Box<dyn ConversationSource> {
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(conversations)),
            &ComposeConfig::new(model, RngRoot::new(Some(1))),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint_id = EndpointId::new("chat").unwrap();
    let endpoint = registry
        .prepare(
            &endpoint_id,
            RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let reference = PreparedEndpointReference { key, endpoint_id };
    let resolver: Rc<dyn PreparedTurnEndpointResolver> =
        Rc::new(PreparedEndpointTableResolver::single(std::rc::Rc::new(table), reference).unwrap());
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        model,
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            aiperf_workloads::dataset::ResidentDatasetView::full(resident),
            model,
            default_output_tokens,
            resolver,
        )
        .unwrap(),
    )
}

/// Synthetic multi-turn conversation source.
pub async fn synthetic_prepared_source(
    turns: usize,
    input_tokens: usize,
    output_tokens: usize,
    think_time_ms: Option<u64>,
    model: &str,
) -> Box<dyn ConversationSource> {
    let mut turn_objs = Vec::new();
    for index in 0..turns.max(1) {
        let mut turn = serde_json::json!({
            "text": format!("turn {index}: {}", vec!["lorem"; input_tokens].join(" ")),
            "output_length": output_tokens,
        });
        if index > 0 {
            turn["delay"] = serde_json::json!(think_time_ms.unwrap_or(0));
        }
        turn_objs.push(turn);
    }
    prepared_source_from_conversations(
        serde_json::json!([{"session_id":"synthetic","turns": turn_objs}]),
        model,
        output_tokens,
    )
    .await
}

/// Trace-timestamped single-turn conversation source: `(session_id, timestamp_ms)`.
pub async fn timestamped_prepared_source(
    entries: &[(&str, f64)],
    model: &str,
    default_output_tokens: usize,
) -> Box<dyn ConversationSource> {
    let convs = entries
        .iter()
        .map(|(id, timestamp)| {
            serde_json::json!({
                "session_id": id,
                "turns": [{
                    "text": "hello",
                    "timestamp": timestamp,
                    "output_length": default_output_tokens,
                }],
            })
        })
        .collect::<Vec<_>>();
    prepared_source_from_conversations(serde_json::json!(convs), model, default_output_tokens).await
}

/// A prepared-endpoint table with the builtin streaming `chat` endpoint at key
/// 0 — the endpoint `synthetic_prepared_source`/`prepared_source_from_conversations`
/// bind. Attach it to the dispatching `TransportSink` so prepared turns resolve.
pub fn chat_dispatch_table() -> Rc<PreparedEndpointTable> {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &EndpointId::new("chat").unwrap(),
            RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    table.push(endpoint).unwrap();
    Rc::new(table)
}

fn scheduled_policies(seed: u64, base_urls: &[String]) -> ScheduledAncillaryPolicies {
    ScheduledAncillaryPolicies {
        cancellation_policy: AncillaryTimingConfig::default()
            .cancellation_policy(seed)
            .unwrap(),
        url_selector: url_selector(base_urls).unwrap(),
        phase: Phase::Profiling,
    }
}

/// Run a fixed-schedule workload against an HTTP endpoint.
pub async fn run_fixed_schedule_online(
    base_url: String,
    model: String,
    conversations: Box<dyn ConversationSource>,
    config: FixedScheduleConfig,
    http2: bool,
) -> anyhow::Result<ScheduledRunReport> {
    run_fixed_schedule_online_with_ancillary(
        base_url,
        model,
        conversations,
        config,
        http2,
        AncillaryTimingConfig::default(),
        0,
    )
    .await
}

/// Run a fixed-schedule workload with ancillary timing policies.
#[allow(clippy::too_many_arguments)]
pub async fn run_fixed_schedule_online_with_ancillary(
    base_url: String,
    model: String,
    conversations: Box<dyn ConversationSource>,
    config: FixedScheduleConfig,
    http2: bool,
    ancillary: AncillaryTimingConfig,
    seed: u64,
) -> anyhow::Result<ScheduledRunReport> {
    ancillary.validate()?;
    let base_urls = parse_base_urls(&base_url)?;
    let schedule_source = Rc::new(DatasetFixedScheduleSource::new(config)?);
    let workload: Rc<dyn Workload> = Rc::new(FixedScheduleWorkload::new(
        conversations,
        schedule_source,
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
    )?);
    let clock: Rc<dyn Clock> = RealClock::new();
    let start_ns = clock.now_ns();
    let sink = TransportSink::new_multi(clock.clone(), start_ns, &base_urls, model.clone(), http2)?
        .with_prepared_endpoints(chat_dispatch_table());
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(FixtureHttpDispatcher::new(
        sink,
        clock.clone(),
        start_ns,
        model,
    ));
    run_scheduled_workload_with_ancillary(
        workload,
        clock,
        start_ns,
        dispatcher,
        StopConfig::default(),
        false,
        scheduled_policies(seed, &base_urls),
    )
    .await
}

/// Run a user-centric workload against an HTTP endpoint.
pub async fn run_user_centric_online(
    base_url: String,
    model: String,
    conversations: Box<dyn ConversationSource>,
    config: UserCentricConfig,
    stop: StopConfig,
    http2: bool,
) -> anyhow::Result<ScheduledRunReport> {
    let base_urls = parse_base_urls(&base_url)?;
    let clock: Rc<dyn Clock> = RealClock::new();
    let start_ns = clock.now_ns();
    let sink = TransportSink::new_multi(clock.clone(), start_ns, &base_urls, model.clone(), http2)?
        .with_prepared_endpoints(chat_dispatch_table());
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(FixtureHttpDispatcher::new(
        sink,
        clock.clone(),
        start_ns,
        model,
    ));
    let workload: Rc<dyn Workload> = Rc::new(UserCentricWorkload::new(
        config,
        conversations,
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
    )?);
    run_scheduled_workload_with_ancillary(
        workload,
        clock,
        start_ns,
        dispatcher,
        stop,
        true,
        scheduled_policies(0, &base_urls),
    )
    .await
}

/// Run a single-turn dataset workload against an HTTP endpoint.
///
/// `prepared_endpoints` MUST be the same table the source's prepared bindings
/// were built over, so the dispatcher resolves each turn's dense endpoint key to
/// the same configured endpoint (dialect, response field, polling policy).
#[allow(clippy::too_many_arguments)]
pub async fn run_single_turn_dataset_online(
    base_url: String,
    model: String,
    conversations: Box<dyn ConversationSource>,
    concurrency: usize,
    http2: bool,
    record_processors: Vec<Rc<dyn TurnRecordProcessor>>,
    prepared_endpoints: Rc<PreparedEndpointTable>,
) -> anyhow::Result<ScheduledRunReport> {
    let base_urls = parse_base_urls(&base_url)?;
    let clock: Rc<dyn Clock> = RealClock::new();
    let start_ns = clock.now_ns();
    let sink = TransportSink::new_multi(clock.clone(), start_ns, &base_urls, model.clone(), http2)?
        .with_prepared_endpoints(prepared_endpoints);
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(FixtureHttpDispatcher::new(
        sink,
        clock.clone(),
        start_ns,
        model,
    ));
    let workload: Rc<dyn Workload> =
        Rc::new(SingleTurnDatasetWorkload::new(conversations, concurrency)?);
    run_scheduled_workload_with_processors(
        workload,
        clock,
        start_ns,
        dispatcher,
        StopConfig::default(),
        false,
        ScheduledAncillaryPolicies::default(),
        record_processors,
    )
    .await
}
