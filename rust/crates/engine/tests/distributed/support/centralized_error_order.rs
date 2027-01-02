// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Receipt-gated real execution and terminal Store capture for ordering proofs.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    rc::Rc,
    sync::{Arc, Mutex},
    time::Duration,
};

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::endpoints::{
    PreparedEndpointTable, RawEndpointConfig, profile_validation::ValidatedEndpointProfileV2,
};
use aiperf_core::model::exchange::{
    credit::PreparedEndpointReference,
    dispatch::{ReplayTerminalStatus, RequestObserver},
    measure::{ErrorDetails, ModelResponseMetadata, TurnDispatchOutcome, TurnResponseObserver},
};
use aiperf_core::model::metrics::{MetricsConfig, ModelEndpoint, RecordIngest};
use aiperf_core::protocol::{
    protocol_dto::{ArtifactSpec, MetricsSpec, ModelsSpec, TokenizerSpec},
    sidecar_input::{BuiltinRunnerSidecarInputAdapterResolver, SidecarInputAdapterResolver},
};
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::{
    credit::CreditTransport,
    dispatch::{
        DispatchResult, Dispatcher, ExecutionWorker, MeasuredContext, MeasuredOutcome,
        PayloadAbsenceReason, PendingRequestReport, PreparedGrpcDispatch, PreparedTurn, Request,
        RequestExecutor, RequestReportDelivery, RequestReportDestination,
    },
};
use aiperf_core::rng::RngRoot;
use aiperf_engine::kernel::distributed_hooks::{
    DistributedExecutionHooks, DistributedOtelDrainRelease, DistributedRecordsShipper,
    DistributedWorkerGroupLiveSink, WorkerGroupPartitionPayload, WorkerGroupPhaseSignal,
};
use aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan;
use anyhow::{Context, Result, bail, ensure};
use async_trait::async_trait;
use serde_json::json;
use tokio::sync::{Barrier, oneshot};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use {
    aiperf_engine::phase::execute::plan::NativeStaticAccuracyPlan,
    aiperf_engine::phase::execute::plan::NativeWorkloadPlanExtension,
    aiperf_engine::request::turn_execution::CreditMaterializerFactory,
    aiperf_engine::request::turn_execution::ExecutionBackendConfig,
    aiperf_engine::request::turn_execution::ExecutionSinkBuilder,
    aiperf_engine::request::turn_execution::RequestExecutorFactory,
    aiperf_engine::request::turn_execution::WorkerSink,
    aiperf_engine::request::turn_execution::integration_support::build_native_for_probe,
    aiperf_engine::runtime::execute::entrypoints::execute_prepared_native_plan_uncommitted_selected,
    aiperf_engine::runtime::execute::plan_inputs_for_probe::NativeWorkloadPlanParts,
    aiperf_engine::runtime::execution_factories::native_execution_factories,
    aiperf_engine::runtime::extensions::AIPerfRegistry,
    aiperf_engine::runtime::registry::TestPreparedRunTransaction,
    aiperf_workloads::input::dataset_builders::SyntheticDatasetBuildContext,
    aiperf_workloads::input::dataset_builders::build_synthetic_dataset,
    aiperf_workloads::input::dataset_input::integration_support::PreparedDatasetInputProbeParts,
    aiperf_workloads::input::dataset_input::integration_support::ResidentDatasetEndpointBindingProbe,
    aiperf_workloads::plan::{CanonicalDatasetPlan, CanonicalSidecarPlan, CanonicalWorkloadPlan},
};

type NativeDatasetPlan = CanonicalDatasetPlan<NativeStaticAccuracyPlan>;
type NativeWorkloadPlan =
    CanonicalWorkloadPlan<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>;

const WORKERS: usize = 3;
// A watchdog diagnoses broken fixture custody; elapsed time is never an assertion.
const WATCHDOG: Duration = Duration::from_secs(20);

type Gate = oneshot::Receiver<()>;
type Relay = tokio::task::JoinHandle<Result<()>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReadyWitness {
    pub worker: usize,
    pub uuid: Uuid,
    pub terminal: ReplayTerminalStatus,
    pub errored: bool,
    pub canceled: bool,
    pub label: Option<String>,
}

#[derive(Debug)]
struct OrderingState {
    started: Barrier,
    arrivals: Mutex<Vec<(usize, Uuid)>>,
    ready: Mutex<Vec<ReadyWitness>>,
    accepted: Mutex<Vec<usize>>,
    gates: Mutex<[Option<Gate>; WORKERS]>,
    releases: Mutex<[Option<oneshot::Sender<()>>; WORKERS]>,
    relays: Mutex<Vec<Relay>>,
    failures: Mutex<Vec<String>>,
    detail_only: bool,
}

impl OrderingState {
    fn new(detail_only: bool) -> Arc<Self> {
        let (release_zero, wait_zero) = oneshot::channel();
        let (release_one, wait_one) = oneshot::channel();
        Arc::new(Self {
            started: Barrier::new(WORKERS),
            arrivals: Mutex::new(Vec::new()),
            ready: Mutex::new(Vec::new()),
            accepted: Mutex::new(Vec::new()),
            gates: Mutex::new([Some(wait_zero), Some(wait_one), None]),
            releases: Mutex::new([Some(release_zero), Some(release_one), None]),
            relays: Mutex::new(Vec::new()),
            failures: Mutex::new(Vec::new()),
            detail_only,
        })
    }

    fn fail(&self, error: impl ToString) {
        self.failures.lock().unwrap().push(error.to_string());
        // A rejected receipt must wake every dependent operation with failure.
        self.releases.lock().unwrap().iter_mut().for_each(|gate| {
            gate.take();
        });
    }

    fn accepted(&self, worker: usize) -> Result<()> {
        self.accepted.lock().unwrap().push(worker);
        let next = match worker {
            2 => Some(0),
            0 => Some(1),
            1 => None,
            _ => bail!("unexpected worker {worker}"),
        };
        if let Some(next) = next {
            self.releases.lock().unwrap()[next]
                .take()
                .context("receipt release was already consumed")?
                .send(())
                .map_err(|_| anyhow::anyhow!("dependent worker gate closed"))?;
        }
        Ok(())
    }

    async fn join_relays(&self) -> Result<()> {
        let relays = std::mem::take(&mut *self.relays.lock().unwrap());
        for mut relay in relays {
            match tokio::time::timeout(WATCHDOG, &mut relay).await {
                Ok(Ok(Ok(()))) => {}
                Ok(Ok(Err(error))) => self.fail(error),
                Ok(Err(error)) => self.fail(error),
                Err(error) => {
                    self.fail(error);
                    relay.abort();
                    let _ = relay.await;
                }
            }
        }
        let failures = self.failures.lock().unwrap();
        ensure!(failures.is_empty(), "receipt relay failures: {failures:?}");
        Ok(())
    }
}

struct OrderedSinkBuilder {
    state: Arc<OrderingState>,
    materializer: Option<Arc<dyn CreditMaterializerFactory>>,
}

impl ExecutionSinkBuilder for OrderedSinkBuilder {
    type Sink = OrderedSink;

    fn label(&self) -> &'static str {
        "ordered-errors"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, worker: usize) -> Result<Self::Sink> {
        // The backend also builds a coordinator dimension sink with worker=0.
        // Consume gates only on actual dispatch, never during construction.
        Ok(OrderedSink {
            clock,
            worker,
            state: self.state.clone(),
        })
    }

    fn build_credit_materializer(
        &self,
    ) -> Result<Option<Box<dyn aiperf_workloads::multiturn::CreditMaterializer>>> {
        self.materializer
            .as_ref()
            .map(|factory| factory.build_worker())
            .transpose()
    }
}

struct OrderedSink {
    clock: Rc<dyn Clock>,
    worker: usize,
    state: Arc<OrderingState>,
}

#[async_trait(?Send)]
impl WorkerSink for OrderedSink {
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
impl Dispatcher for OrderedSink {
    fn inference_dimensions(&self, _request: &Request) -> ModelEndpoint {
        ModelEndpoint::default()
    }

    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let uuid = turn.request.uuid;
        self.state
            .arrivals
            .lock()
            .unwrap()
            .push((self.worker, uuid));
        let waiting = async {
            self.state.started.wait().await;
            let gate = self.state.gates.lock().unwrap()[self.worker].take();
            if let Some(gate) = gate {
                gate.await.context("preceding processor receipt failed")?;
            }
            Ok::<_, anyhow::Error>(())
        };
        if let Err(error) = tokio::time::timeout(WATCHDOG, waiting)
            .await
            .context("ordered workers failed to reach their receipt gates")
            .and_then(|result| result)
        {
            self.state.fail(&error);
            return Err(error);
        }

        let (code, message, cause) = match self.worker {
            0 => (500, "distinct", "C"),
            1 => (503, "unavailable", "A"),
            2 => (503, "unavailable", "B"),
            _ => bail!("unexpected execution worker"),
        };
        let mut details = ErrorDetails::http(code, message);
        details.cause = Some(format!("cause {cause}"));
        details.cause_chain = Some(vec!["HttpError".into(), cause.into()]);
        report.freeze_control(Some(&details))?;
        report.error_details = Some(details);
        report.prove_exchange_absent(PayloadAbsenceReason::NoExchangeProduced)?;
        report.prove_response_absent(PayloadAbsenceReason::NoResponseProduced)?;
        observer.on_admit(uuid, 0, 0);
        observer.on_token(uuid, 0);
        observer.on_response_settled(uuid);
        let now = self.clock.now_ns();
        Ok(DispatchResult {
            grpc_commit: None,
            provider_origin: None,
            outcome: TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                chat_capture: None,
                start_ns: now,
                end_ns: now,
                last_content_ns: None,
                terminal: if self.state.detail_only {
                    ReplayTerminalStatus::Completed
                } else {
                    ReplayTerminalStatus::Failed
                },
                response_text: String::new(),
                model_response: ModelResponseMetadata::default(),
                prompt_tokens: None,
                completion_tokens: None,
                http: aiperf_core::model::exchange::measure::RequestTrace::default(),
            },
        })
    }
}

struct ReceiptDestination {
    inner: Arc<dyn RequestReportDestination>,
    state: Arc<OrderingState>,
    worker: usize,
}

impl RequestReportDestination for ReceiptDestination {
    fn deliver(&self, mut delivery: RequestReportDelivery) -> Result<(), RequestReportDelivery> {
        if let Ok(ready) = &delivery.result
            && let Some(ingest) = &ready.ingest
        {
            self.state.ready.lock().unwrap().push(ReadyWitness {
                worker: self.worker,
                uuid: delivery.uuid,
                terminal: ready.settlement.terminal,
                errored: ingest.errored,
                canceled: ingest.canceled,
                label: ingest.worker_id.as_deref().map(str::to_owned),
            });
        }
        let (relay_sender, receipt) = oneshot::channel();
        let original = std::mem::replace(&mut delivery.accepted, relay_sender);
        if let Err(mut delivery) = self.inner.deliver(delivery) {
            delivery.accepted = original;
            self.state.fail("real processor rejected its delivery");
            return Err(delivery);
        }
        let state = self.state.clone();
        let worker = self.worker;
        let relay = tokio::spawn(async move {
            let result = async {
                let result = tokio::time::timeout(WATCHDOG, receipt)
                    .await
                    .context("processor receipt timed out")?
                    .context("processor receipt sender closed")?;
                let accepted = result.is_ok();
                original
                    .send(result)
                    .map_err(|_| anyhow::anyhow!("original receipt receiver closed"))?;
                ensure!(accepted, "processor rejected report acceptance");
                // Real folded acceptance requires the coordinator's terminal
                // disposition. Its error READY notice was enqueued before the
                // processor saw the payload, so the next worker cannot overtake
                // this join even when the coordinator reader has not polled yet.
                state.accepted(worker)
            }
            .await;
            if let Err(error) = &result {
                state.fail(error);
            }
            result
        });
        self.state.relays.lock().unwrap().push(relay);
        Ok(())
    }

    fn transfer_records(&self, records: Vec<(Uuid, RecordIngest)>) -> Result<()> {
        self.inner.transfer_records(records)
    }
}

struct OrderedFactory(Arc<OrderingState>);

impl RequestExecutorFactory for OrderedFactory {
    fn build(&self, config: ExecutionBackendConfig) -> Result<Rc<dyn RequestExecutor>> {
        ensure!(
            config.workers == WORKERS,
            "fixture requires three real workers"
        );
        ensure!(
            !config.coordinator_clock.is_virtual(),
            "fixture requires real placement"
        );
        let inner = build_native_for_probe(
            OrderedSinkBuilder {
                state: self.0.clone(),
                materializer: config.credit_materializer,
            },
            config.workers,
            config.coordinator_clock,
            config.real_clock_anchor,
            config.worker_labels,
        )?;
        Ok(Rc::new(ReceiptExecutor {
            inner,
            state: self.0.clone(),
        }))
    }
}

struct ReceiptExecutor {
    inner: Rc<dyn RequestExecutor>,
    state: Arc<OrderingState>,
}

// This delegates placement, measurement, credit routing and lifecycle intact.
// In particular, the trait defaults for execution_workers/credit_transport would
// silently bypass sibling processors or replace native centralized routing.
#[async_trait(?Send)]
impl RequestExecutor for ReceiptExecutor {
    fn execution_workers(&self) -> &[ExecutionWorker] {
        self.inner.execution_workers()
    }
    fn close_session(&self, session: &str) {
        self.inner.close_session(session);
    }
    fn set_run_origin(&self, origin: i64) -> Result<()> {
        self.inner.set_run_origin(origin)
    }
    fn supports_response_streaming(&self) -> bool {
        self.inner.supports_response_streaming()
    }
    fn inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint {
        self.inner.inference_dimensions(turn)
    }
    fn configure_measurement(
        &self,
        config: MetricsConfig,
        origin: i64,
        reports: tokio::sync::mpsc::UnboundedSender<RequestReportDelivery>,
    ) -> Result<()> {
        self.inner.configure_measurement(config, origin, reports)
    }
    fn configure_worker_measurement(
        &self,
        config: MetricsConfig,
        origin: i64,
        reports: Vec<Arc<dyn RequestReportDestination>>,
    ) -> Result<()> {
        ensure!(
            reports.len() == WORKERS,
            "paired destinations must cover every worker"
        );
        let reports = reports
            .into_iter()
            .enumerate()
            .map(|(worker, inner)| {
                Arc::new(ReceiptDestination {
                    inner,
                    worker,
                    state: self.state.clone(),
                }) as Arc<dyn RequestReportDestination>
            })
            .collect();
        self.inner
            .configure_worker_measurement(config, origin, reports)
    }
    fn is_response_settled(&self, uuid: Uuid) -> bool {
        self.inner.is_response_settled(uuid)
    }
    fn credit_transport(self: Rc<Self>) -> Option<Rc<dyn CreditTransport>> {
        self.inner.clone().credit_transport()
    }
    async fn execute_measured(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.inner.execute_measured(turn, context, first).await
    }
    async fn execute_turn_measured(
        &self,
        turn: TurnToSend,
        model: &str,
        context: MeasuredContext,
        first: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.inner
            .execute_turn_measured(turn, model, context, first)
            .await
    }
    async fn execute_turn_measured_cancellable(
        &self,
        turn: TurnToSend,
        model: &str,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.inner
            .execute_turn_measured_cancellable(turn, model, context, first, cancellation)
            .await
    }
    async fn execute_prepared_grpc_measured(
        &self,
        dispatch: PreparedGrpcDispatch,
        context: MeasuredContext,
        first: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.inner
            .execute_prepared_grpc_measured(dispatch, context, first)
            .await
    }
    async fn execute_prepared_grpc_measured_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.inner
            .execute_prepared_grpc_measured_cancellable(dispatch, context, first, cancellation)
            .await
    }
    async fn execute_measured_streaming(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
    ) -> Result<MeasuredOutcome> {
        self.inner
            .execute_measured_streaming(turn, context, first, responses)
            .await
    }
    async fn execute_measured_streaming_cancellable(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.inner
            .execute_measured_streaming_cancellable(turn, context, first, responses, cancellation)
            .await
    }
    async fn execute_measured_cancellable(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.inner
            .execute_measured_cancellable(turn, context, first, cancellation)
            .await
    }
    async fn finish_reports(&self) -> Result<()> {
        self.inner.finish_reports().await
    }
    async fn seal_reports(&self) -> Result<()> {
        self.inner.seal_reports().await
    }
    fn drain_records(&self, end: i64) -> Result<Vec<(Uuid, RecordIngest)>> {
        self.inner.drain_records(end)
    }
    fn transfer_records(&self, end: i64) -> Result<()> {
        self.inner.transfer_records(end)
    }
    async fn shutdown(&self) -> Result<()> {
        let backend = self.inner.shutdown().await;
        let relays = self.state.join_relays().await;
        backend.and(relays)
    }
}

impl Drop for ReceiptExecutor {
    fn drop(&mut self) {
        // Normally shutdown has joined every relay. Startup/unwind paths must
        // still revoke gates and abort retained tasks rather than detach them.
        self.state
            .releases
            .lock()
            .unwrap()
            .iter_mut()
            .for_each(|gate| {
                gate.take();
            });
        for relay in self.state.relays.lock().unwrap().drain(..) {
            relay.abort();
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CapturingHooks(Arc<Mutex<Vec<WorkerGroupPartitionPayload>>>);

#[async_trait(?Send)]
impl DistributedRecordsShipper for CapturingHooks {
    fn ship(&self, payload: WorkerGroupPartitionPayload) -> Result<()> {
        self.0.lock().unwrap().push(payload);
        Ok(())
    }
    async fn ship_waiting_for_report_commit(
        &self,
        _payload: WorkerGroupPartitionPayload,
    ) -> Result<Box<dyn DistributedOtelDrainRelease>> {
        bail!("ordering fixture must not enable OTEL drain")
    }
}

#[async_trait(?Send)]
impl DistributedExecutionHooks for CapturingHooks {
    async fn ship_artifacts_if_enabled(
        &self,
        _directory: &Path,
        _artifacts: &ArtifactSpec,
        _additional: &[PathBuf],
    ) -> Result<()> {
        Ok(())
    }
    fn records_shipper_from_env(&self) -> Result<Option<Box<dyn DistributedRecordsShipper>>> {
        Ok(Some(Box::new(self.clone())))
    }
    fn worker_group_live_sink_from_env(
        &self,
        _benchmark_id: &str,
    ) -> Result<Option<Arc<dyn DistributedWorkerGroupLiveSink>>> {
        Ok(None)
    }
    fn controller_resolved_tokenizer_repository(&self, _name: &str) -> Option<String> {
        None
    }
    async fn await_controller_phase_advance(&self, _phase: &str) -> Result<()> {
        Ok(())
    }
    async fn send_controller_phase_signal(
        &self,
        _phase: &str,
        _signal: WorkerGroupPhaseSignal,
    ) -> Result<()> {
        Ok(())
    }
    async fn connect_credit_work_source(
        &self,
        _slots: u32,
    ) -> Result<Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>> {
        Ok(None)
    }
}

fn plan(registry: &AIPerfRegistry, directory: &Path, sketch: bool) -> Result<NativeWorkloadPlan> {
    let models: ModelsSpec = serde_json::from_value(json!({
        "strategy": "round_robin", "items": [{"name": "mock-model"}]
    }))?;
    let synthetic = serde_json::from_value(json!({
        "entries": WORKERS, "random_seed": 7, "sampling": "sequential",
        "prompts": { "batch_size": 1, "sequence_distribution": [{
            "isl": {"value": 12.0}, "osl": {"value": 6.0}, "probability": 100.0
        }] }
    }))?;
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let dataset = tokio::task::LocalSet::new().block_on(
        &reactor,
        build_synthetic_dataset(
            &synthetic,
            SyntheticDatasetBuildContext {
                cancellation: None,
                dataset_formats: registry.dataset_formats(),
                models: &models,
                rng_root: RngRoot::new(Some(7)),
                tokenizer: &tokenizer,
                rankings: false,
                media_generator_factory: Arc::new(
                    aiperf_workloads::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory::default(),
                ),
                prompt_budget: Default::default(),
                requires_raw_token_ids: false,
                token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
                load_timing: None,
            },
        ),
    )?;
    let endpoint_id = EndpointId::new("chat")?;
    let config = RawEndpointConfig {
        urls: vec!["http://127.0.0.1:1".into()],
        ..Default::default()
    };
    let endpoint = registry.endpoints().prepare(&endpoint_id, config.clone())?;
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint)?;
    let binding = ResidentDatasetEndpointBindingProbe::new(
        Arc::new(table),
        PreparedEndpointReference {
            key,
            endpoint_id: endpoint_id.clone(),
        },
    );
    let dataset = aiperf_workloads::multiturn::prepare_resident_dataset(
        dataset,
        binding.resolver()?.as_ref(),
        "mock-model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )?;
    let dataset = PreparedDatasetInputProbeParts {
        dataset,
        resident_endpoint_binding: Some(binding),
        random_seed: Some(7),
        default_output_tokens: 6,
        skip_inputs_json: true,
        cache_bust_target: None,
        agentic_cache_bust_target: None,
        agentic_trees: Arc::default(),
        agentic_lanes: Arc::default(),
        warmup_handoff: aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
        end_conversation_on_truncation: false,
    }
    .into_prepared_input();
    let sidecars = BuiltinRunnerSidecarInputAdapterResolver::new().prepare(&[])?;
    Ok(NativeWorkloadPlanParts {
        benchmark_id: "coupled-error-order".into(),
        random_seed: Some(7),
        planned_replay_traces: BTreeSet::new(),
        workers: WORKERS,
        artifact_dir: directory.to_owned(),
        models,
        endpoint: CanonicalEndpointPlan::Prepared(Arc::new(vec![ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id,
            config,
            connection_reuse:
                aiperf_core::model::exchange::measure::ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        }])),
        dataset: NativeDatasetPlan::PreparedLinear(dataset),
        tokenizer: TokenizerSpec {
            name: "builtin".into(),
            apply_chat_template: false,
            server_url: None,
            per_model: Default::default(),
            identity: Default::default(),
            per_model_identity: Default::default(),
        },
        phases: vec![serde_json::from_value(json!({
            "type": "concurrency", "name": "profiling", "exclude_from_results": false,
            "requests": WORKERS, "concurrency": WORKERS,
        }))?],
        authored_phase_indices: vec![Some(0)],
        metrics: MetricsSpec {
            sketch,
            tdigest_compression: Some(100),
            ..Default::default()
        },
        live_stats_interval: Duration::from_secs(30),
        artifacts: ArtifactSpec::default(),
        export: Default::default(),
        sidecars: CanonicalSidecarPlan::Prepared(Arc::new(sidecars)),
        user_files: Vec::new(),
        failure_policy: Some(aiperf_core::config::failure::OnFailure::Continue),
        ignore_trace_delays: false,
        transport: None,
        dispatch_mode: aiperf_core::config::model::DispatchMode::Centralized,
        virtual_worker_width: None,
        scenario: None,
        requested_workers: WORKERS,
        worker_reduction_reasons: Vec::new(),
        recorded_replay_provenance: None,
        live_sweeps: true,
    }
    .into_plan())
}

pub(crate) struct CapturedRun {
    pub payload: WorkerGroupPartitionPayload,
    pub ready: Vec<ReadyWitness>,
    pub accepted: Vec<usize>,
}

/// Execute the complete scheduled plan, retaining only its actual shipped payload.
pub(crate) fn execute(sketch: bool, detail_only: bool) -> Result<CapturedRun> {
    if !sketch {
        ensure!(
            aiperf_engine::phase::execute::plan::exact_fold_enabled_by_env(),
            "exact-fold proof requires the default enabled mode; fixture does not mutate environment"
        );
    }
    let directory = tempfile::tempdir()?;
    let hooks = CapturingHooks::default();
    let mut registry = AIPerfRegistry::builtin()?;
    registry.register_distributed_hooks(Arc::new(hooks.clone()))?;
    let plan = plan(&registry, directory.path(), sketch)?;
    let state = OrderingState::new(detail_only);
    let mut transaction = TestPreparedRunTransaction::new();
    execute_prepared_native_plan_uncommitted_selected(
        plan,
        Arc::new(OrderedFactory(state.clone())),
        &native_execution_factories(),
        &registry,
        None,
        &mut transaction,
        aiperf_core::model::report::report_output::ReportPairRunFacts::new(),
        BTreeMap::new(),
        None,
        None,
        None,
    )?;
    let _report = transaction.take_report();
    ensure!(
        state.relays.lock().unwrap().is_empty(),
        "execution shutdown must join all receipt relays"
    );
    ensure!(
        state.failures.lock().unwrap().is_empty(),
        "receipt failure must prevent publication"
    );
    let arrivals = state.arrivals.lock().unwrap();
    ensure!(
        arrivals.len() == WORKERS,
        "expected exactly three dispatched requests"
    );
    ensure!(
        arrivals
            .iter()
            .map(|(worker, _)| *worker)
            .collect::<BTreeSet<_>>()
            == BTreeSet::from([0, 1, 2]),
        "all three actual workers must participate"
    );
    ensure!(
        arrivals
            .iter()
            .map(|(_, uuid)| *uuid)
            .collect::<BTreeSet<_>>()
            .len()
            == WORKERS,
        "request identities must be distinct"
    );
    let ready = state.ready.lock().unwrap().clone();
    ensure!(
        ready
            .iter()
            .map(|row| (row.worker, row.uuid))
            .collect::<BTreeSet<_>>()
            == arrivals.iter().copied().collect(),
        "READY evidence must cover the actual worker/UUID assignments"
    );
    let accepted = state.accepted.lock().unwrap().clone();
    let mut shipped = hooks.0.lock().unwrap();
    ensure!(
        shipped.len() == 1,
        "compose must ship exactly one terminal partition"
    );
    Ok(CapturedRun {
        payload: shipped.pop().unwrap(),
        ready,
        accepted,
    })
}
