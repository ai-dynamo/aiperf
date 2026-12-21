// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Characterization tests for `workers > 1` execution.
//!
//! Rate-based phases partition request budgets; `user_centric` and
//! `fixed_schedule` partition conversations. Static-accuracy evaluators remain
//! coordinator-local while dispatch and capture are sharded.
//!
//! HTTP multi-worker execution uses real clocks because `SimClock` advances only
//! its own reactor. Exact pacing is checked separately with a single-reactor
//! dry-run executor; HTTP timing cannot promise minimum throughput under load.

use aiperf_engine::runtime as worker_runtime;
use {
    aiperf_engine::runtime::execute::entrypoints::execute_prepared_native_plan_uncommitted_selected,
    aiperf_workloads::input::dataset_builders::SyntheticDatasetBuildContext,
    aiperf_workloads::input::dataset_builders::build_synthetic_dataset,
};
#[path = "../support/worker_inputs.rs"]
mod worker_inputs;
use worker_inputs::*;

#[cfg(feature = "distributed")]
use std::cell::RefCell;
use std::convert::Infallible;
use std::io::Read;
use std::net::TcpListener as StdTcpListener;
use std::path::{Path, PathBuf};
#[cfg(feature = "distributed")]
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use futures::stream;
use http_body::Frame;
use http_body_util::StreamBody;
use hyper::service::service_fn;
use hyper::{Request, Response as HttpResponse};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};

use aiperf_core::protocol::protocol_dto::{ArtifactSpec, MetricsSpec, PhaseSpec, TokenizerSpec};
use aiperf_engine::phase::execute::plan::{NativeStaticAccuracyPlan, NativeWorkloadPlanExtension};
use aiperf_engine::runtime::execution_factories::native_execution_factories;
use aiperf_engine::runtime::extensions::AIPerfRegistry;
use aiperf_engine::runtime::registry::TestPreparedRunTransaction;
use aiperf_workloads::plan::{CanonicalDatasetPlan, CanonicalSidecarPlan, CanonicalWorkloadPlan};
use aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan;

use aiperf_core::rng::RngRoot;
use aiperf_engine::request::turn_execution::{HttpExecutionFactory, RequestExecutorFactory};

type NativeDatasetPlan = CanonicalDatasetPlan<NativeStaticAccuracyPlan>;
type NativeWorkloadPlan =
    CanonicalWorkloadPlan<NativeStaticAccuracyPlan, NativeWorkloadPlanExtension>;

const MOCK_TTFT_MS: u64 = 8;
const MOCK_ITL_MS: u64 = 2;
// These wall-clock characterizations each launch several worker runtimes. Running
// them together measures harness contention rather than dispatch pacing.
static PACING_TEST_LOCK: Mutex<()> = Mutex::new(());
use aiperf_engine::capture::execute::worker_group_live::WORKER_GROUP_ENV_LOCK;

#[derive(Debug, Default)]
struct RecordingWorkerGroupLiveSink {
    offers:
        Mutex<Vec<aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation>>,
    finishes:
        Mutex<Vec<aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation>>,
    events: Mutex<Vec<WorkerGroupLiveEvent>>,
}

#[derive(Debug, PartialEq, Eq)]
enum WorkerGroupLiveEvent {
    Offer {
        completed: u64,
        phase_names: Vec<String>,
    },
    Finish {
        completed: u64,
        phase_names: Vec<String>,
    },
}

impl WorkerGroupLiveEvent {
    fn offer(
        observation: &aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation,
    ) -> Self {
        Self::Offer {
            completed: observation.heartbeat.counters.completed,
            phase_names: observation
                .phases
                .iter()
                .map(|phase| phase.phase_name.clone())
                .collect(),
        }
    }

    fn finish(
        observation: &aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation,
    ) -> Self {
        Self::Finish {
            completed: observation.heartbeat.counters.completed,
            phase_names: observation
                .phases
                .iter()
                .map(|phase| phase.phase_name.clone())
                .collect(),
        }
    }
}

fn has_phase_names(phase_names: &[String], expected: &[&str]) -> bool {
    phase_names
        .iter()
        .map(String::as_str)
        .eq(expected.iter().copied())
}

struct ForceResultsFirstGuard;

impl ForceResultsFirstGuard {
    fn enable() -> Self {
        aiperf_engine::capture::execute::sharded_live::set_force_results_first_for_tests(true);
        Self
    }
}

impl Drop for ForceResultsFirstGuard {
    fn drop(&mut self) {
        aiperf_engine::capture::execute::sharded_live::set_force_results_first_for_tests(false);
    }
}

impl aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupLiveSink
    for RecordingWorkerGroupLiveSink
{
    fn offer(
        &self,
        observed_at_ns: i64,
        phases: Vec<aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupPhaseState>,
        records_folded: u64,
        heartbeat: &mut dyn FnMut() -> aiperf_core::model::distributed::heartbeat::MetricsHeartbeat,
    ) {
        let observation =
            aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation {
                observed_at_ns,
                phases,
                heartbeat: heartbeat(),
                records_folded,
            };
        self.events
            .lock()
            .unwrap()
            .push(WorkerGroupLiveEvent::offer(&observation));
        self.offers.lock().unwrap().push(observation);
    }

    fn finish(
        &self,
        observation: aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation,
    ) {
        self.events
            .lock()
            .unwrap()
            .push(WorkerGroupLiveEvent::finish(&observation));
        self.finishes.lock().unwrap().push(observation);
    }

    fn offer_memory_inventory(
        &self,
        _census: aiperf_core::protocol::runner_v2::event::MemoryInventoryV2,
    ) {
    }
}

#[derive(Debug)]
struct RecordingWorkerGroupLiveHooks {
    sink: Arc<RecordingWorkerGroupLiveSink>,
}

#[async_trait::async_trait(?Send)]
impl aiperf_engine::kernel::distributed_hooks::DistributedExecutionHooks
    for RecordingWorkerGroupLiveHooks
{
    async fn ship_artifacts_if_enabled(
        &self,
        _worker_group_dir: &Path,
        _artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
        _additional_relatives: &[PathBuf],
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn records_shipper_from_env(
        &self,
    ) -> anyhow::Result<
        Option<Box<dyn aiperf_engine::kernel::distributed_hooks::DistributedRecordsShipper>>,
    > {
        Ok(None)
    }

    fn worker_group_live_sink_from_env(
        &self,
        _benchmark_id: &str,
    ) -> anyhow::Result<
        Option<Arc<dyn aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>>,
    > {
        Ok(Some(self.sink.clone()))
    }

    fn controller_resolved_tokenizer_repository(&self, _name: &str) -> Option<String> {
        None
    }

    async fn await_controller_phase_advance(&self, _phase: &str) -> anyhow::Result<()> {
        Ok(())
    }

    async fn send_controller_phase_signal(
        &self,
        _phase: &str,
        _signal: aiperf_engine::kernel::distributed_hooks::WorkerGroupPhaseSignal,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    #[cfg(feature = "distributed")]
    async fn connect_credit_work_source(
        &self,
        _worker_slots: u32,
    ) -> anyhow::Result<Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>>
    {
        Ok(None)
    }
}

/// Fixed-latency OpenAI-compatible SSE server.
///
/// A multi-threaded runtime accepts concurrent worker connections. Responses
/// contain `FIXED_OSL` timed chunks, authoritative usage, and `[DONE]`.
///
/// Tracks the peak number of requests concurrently mid-response (from first
/// scheduled byte through `[DONE]`) via `current`/`peak`, so a test can
/// prove the actually-observed concurrency at the wire never exceeded an
/// admission cap — independent of what the client-side admission bookkeeping
/// itself claims.
struct FixedMock {
    base_url: String,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
    // Held only so `Drop`/reuse keeps a live handle; the increment/decrement
    // pair in `serve_sse` is the actual instrumentation, `peak` is what
    // tests read.
    #[allow(dead_code)]
    current: Arc<std::sync::atomic::AtomicUsize>,
    peak: Arc<std::sync::atomic::AtomicUsize>,
    // Every request the mock started serving, wire-observed — the dispatch
    // progress witness for the off-thread live-summary tests.
    total: Arc<std::sync::atomic::AtomicUsize>,
    // The Nth request's response streams only once this latch is cleared
    // (0 = none held): the admission is wire-observable immediately, but
    // no completion credit returns to the issuer — the deterministic stage
    // barrier for the off-thread live-summary dispatch test.
    hold_ordinal: Arc<std::sync::atomic::AtomicUsize>,
    // Nonzero when a response gate gave up waiting for its admission count
    // and released anyway. The gate exists to make admission order
    // deterministic; if it can never be satisfied the tests must fail, not
    // block until the job timeout, so the wait is bounded and this records
    // that the bound was hit.
    gate_fallback: Arc<std::sync::atomic::AtomicUsize>,
}

impl FixedMock {
    fn spawn() -> Self {
        Self::spawn_with_response_gate(0)
    }

    /// Hold every response until `response_gate` admissions reach the wire,
    /// separating open-loop admission from completion-driven continuations.
    fn spawn_with_response_gate(response_gate: usize) -> Self {
        let listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let current = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let total = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hold_ordinal = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let gate_fallback = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let thread = std::thread::Builder::new()
            .name("fixed-mock".into())
            .spawn({
                let current = current.clone();
                let peak = peak.clone();
                let total = total.clone();
                let hold_ordinal = hold_ordinal.clone();
                let gate_fallback = gate_fallback.clone();
                move || {
                    let runtime = tokio::runtime::Builder::new_multi_thread()
                        .worker_threads(2)
                        .enable_all()
                        .build()
                        .unwrap();
                    runtime.block_on(async move {
                        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                        let mut shutdown_rx = shutdown_rx;
                        loop {
                            tokio::select! {
                                _ = &mut shutdown_rx => break,
                                accepted = listener.accept() => {
                                    let Ok((stream, _)) = accepted else { continue };
                                    let current = current.clone();
                                    let peak = peak.clone();
                                    let total = total.clone();
                                    let hold_ordinal = hold_ordinal.clone();
                                    let gate_fallback = gate_fallback.clone();
                                    tokio::spawn(async move {
                                        let service = service_fn(move |request| {
                                            serve_sse(
                                                request,
                                                current.clone(),
                                                peak.clone(),
                                                total.clone(),
                                                hold_ordinal.clone(),
                                                response_gate,
                                                gate_fallback.clone(),
                                            )
                                        });
                                        let _ = hyper::server::conn::http1::Builder::new()
                                            .serve_connection(TokioIo::new(stream), service)
                                            .await;
                                    });
                                }
                            }
                        }
                    });
                }
            })
            .unwrap();
        Self {
            base_url,
            shutdown: Some(shutdown_tx),
            thread: Some(thread),
            current,
            peak,
            total,
            hold_ordinal,
            gate_fallback,
        }
    }

    /// The maximum number of requests observed concurrently mid-response
    /// (server-side, wire-observed — not the client's own admission
    /// bookkeeping) since this mock was spawned or last reset.
    fn peak_concurrent(&self) -> usize {
        self.peak.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Shareable wire-observed served counter for a watcher thread: every
    /// request the mock started serving since spawn.
    fn served_counter(&self) -> Arc<std::sync::atomic::AtomicUsize> {
        self.total.clone()
    }

    /// How many responses gave up waiting for the gate and released anyway.
    /// Tests that depend on the gate assert this is zero, so a gate that
    /// can never be satisfied fails loudly instead of blocking.
    fn gate_fallback_count(&self) -> usize {
        self.gate_fallback.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Shareable response-hold latch: while it holds N > 0, the Nth
    /// request's admission is wire-observable but its response never
    /// streams, so no completion credit returns to the issuer; store 0 to
    /// release.
    fn response_hold_latch(&self) -> Arc<std::sync::atomic::AtomicUsize> {
        self.hold_ordinal.clone()
    }

    /// Reset the peak-concurrency high-water mark so the same mock (and its
    /// already-warm connection pool) can be reused for a second run without
    /// carrying over the first run's peak.
    fn reset_peak(&self) {
        self.peak.store(0, std::sync::atomic::Ordering::SeqCst);
    }
}

impl Drop for FixedMock {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

async fn serve_sse(
    _request: Request<hyper::body::Incoming>,
    current: Arc<std::sync::atomic::AtomicUsize>,
    peak: Arc<std::sync::atomic::AtomicUsize>,
    total: Arc<std::sync::atomic::AtomicUsize>,
    hold_ordinal: Arc<std::sync::atomic::AtomicUsize>,
    response_gate: usize,
    gate_fallback: Arc<std::sync::atomic::AtomicUsize>,
) -> Result<
    HttpResponse<StreamBody<impl stream::Stream<Item = Result<Frame<Bytes>, Infallible>>>>,
    Infallible,
> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Frame<Bytes>, Infallible>>();
    tokio::spawn(async move {
        let ordinal = total.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        let now = current.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        peak.fetch_max(now, std::sync::atomic::Ordering::SeqCst);
        // The stage barrier: the admission is already wire-observable
        // (total/current/peak), but the latched request's response does
        // not stream while the test holds it, so the issuer's completion
        // credit never returns and every later admission stays owed.
        //
        // Bounded, but only for the admission count. The hold latch is
        // owned by the test's own release guard and must stay unbounded:
        // `centralized_live_summary_offload_never_stalls_wire_dispatch`
        // holds an ordinal and waits up to 30s for a live tick, so capping
        // the latch would release it early on a stalled host and fail that
        // test with a misleading message.
        const GATE_WAIT_POLLS: usize = 10_000;
        let mut waited = 0usize;
        while hold_ordinal.load(std::sync::atomic::Ordering::SeqCst) == ordinal
            || total.load(std::sync::atomic::Ordering::SeqCst) < response_gate
        {
            // Only the gate wait is capped; a held ordinal keeps waiting.
            if response_gate > 0
                && hold_ordinal.load(std::sync::atomic::Ordering::SeqCst) != ordinal
                && waited >= GATE_WAIT_POLLS
            {
                gate_fallback.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                break;
            }
            waited += 1;
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        tokio::time::sleep(Duration::from_millis(MOCK_TTFT_MS)).await;
        for index in 0..FIXED_OSL {
            if index > 0 {
                tokio::time::sleep(Duration::from_millis(MOCK_ITL_MS)).await;
            }
            let chunk = json!({
                "id": "chatcmpl-fixed",
                "object": "chat.completion.chunk",
                "model": "mock-model",
                "choices": [{
                    "index": 0,
                    "delta": {"content": "x"},
                    "finish_reason": Value::Null,
                }],
            });
            let frame = format!("data: {chunk}\n\n");
            if tx.send(Ok(Frame::data(Bytes::from(frame)))).is_err() {
                current.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                return;
            }
        }
        let usage = json!({
            "id": "chatcmpl-fixed",
            "object": "chat.completion.chunk",
            "model": "mock-model",
            "choices": [],
            "usage": {
                "prompt_tokens": FIXED_ISL,
                "completion_tokens": FIXED_OSL,
                "total_tokens": FIXED_ISL + FIXED_OSL as u64,
            },
        });
        let _ = tx.send(Ok(Frame::data(Bytes::from(format!("data: {usage}\n\n")))));
        let _ = tx.send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
        current.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    });
    let body = StreamBody::new(tokio_stream::wrappers::UnboundedReceiverStream::new(rx));
    Ok(HttpResponse::builder()
        .status(200)
        .header("content-type", "text/event-stream")
        .body(body)
        .unwrap())
}

fn build_mooncake_dataset(
    registry: &AIPerfRegistry,
    entries: usize,
) -> aiperf_workloads::input::dataset_input::PreparedDatasetInput {
    let rows: Vec<Value> = (0..entries)
        .map(|index| {
            json!({
                "timestamp": (index as f64) * 5.0,
                "input_length": FIXED_ISL,
                "output_length": FIXED_OSL,
                "session_id": format!("conv-{index}"),
            })
        })
        .collect();
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let mut compose = aiperf_workloads::dataset::loaders::compose::ComposeConfig::new(
        "mock-model",
        RngRoot::new(Some(7)),
    );
    compose.models = vec![aiperf_workloads::dataset::model::ModelId::from(
        "mock-model",
    )];
    let mut load = aiperf_workloads::dataset::loader::LoadConfig::new(
        aiperf_workloads::dataset::loader::DatasetSource::Inline(json!(rows)),
    );
    load.sampling_strategy = Some("sequential".into());
    let dataset = block_on_local(registry.dataset_formats().build_dataset(
        Some("mooncake_trace"),
        &load,
        &compose,
        &tokenizer,
    ))
    .unwrap();
    prepare_for_scheduled_execution(
        registry,
        aiperf_workloads::input::dataset_input::integration_support::PreparedDatasetInputProbeParts {
            dataset: Arc::new(dataset),
            resident_endpoint_binding: None,
            random_seed: Some(7),
            default_output_tokens: FIXED_OSL,
            skip_inputs_json: true,
            cache_bust_target: None,
            agentic_cache_bust_target: None,
            agentic_trees: std::sync::Arc::default(),
            agentic_lanes: std::sync::Arc::default(),
            warmup_handoff:
                aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
            end_conversation_on_truncation: false,
        }
        .into_prepared_input(),
    )
}

fn plan(
    base_url: &str,
    artifact_dir: &Path,
    workers: usize,
    dataset: aiperf_workloads::input::dataset_input::PreparedDatasetInput,
    phase: PhaseSpec,
) -> NativeWorkloadPlan {
    plan_with_dispatch(
        base_url,
        artifact_dir,
        workers,
        dataset,
        phase,
        aiperf_core::config::model::DispatchMode::Independent,
    )
}

fn execute_test_plan(
    spec: NativeWorkloadPlan,
    request_executor: Arc<dyn RequestExecutorFactory>,
    factories: &aiperf_engine::runtime::execution_factories::ExecutionFactories,
    registry: &AIPerfRegistry,
) -> anyhow::Result<aiperf_core::model::metrics::NativeReport> {
    let mut transaction = TestPreparedRunTransaction::new();
    execute_prepared_native_plan_uncommitted_selected(
        spec,
        request_executor,
        factories,
        registry,
        None,
        &mut transaction,
        aiperf_core::model::report::report_output::ReportPairRunFacts::new(),
        std::collections::BTreeMap::new(),
        None,
        None,
        None,
    )?;
    Ok(transaction.take_report())
}

fn run_and_read_records(
    registry: &AIPerfRegistry,
    mock: &FixedMock,
    workers: usize,
    dataset: aiperf_workloads::input::dataset_input::PreparedDatasetInput,
    phase: PhaseSpec,
) -> Vec<Value> {
    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let spec = plan(&mock.base_url, artifact_dir.path(), workers, dataset, phase);
    let report = execute_test_plan(spec, request_executor, &factories, registry)
        .expect("native run must complete");
    assert!(
        report_error_count(&report) == 0,
        "expected zero profiling errors, report: {report:?}"
    );
    read_records(artifact_dir.path())
}

#[test]
fn execute_native_inner_composes_worker_group_live_sink_from_registry() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::execute_native_inner_composes_worker_group_live_sink_from_registry"
        ),
        &[],
    ) {
        return;
    }
    let _env_guard = WORKER_GROUP_ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let previous_id = std::env::var_os(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV);
    let previous_count = std::env::var_os(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV);
    // SAFETY: WORKER_GROUP_ENV_LOCK excludes concurrent mutation of this pair.
    unsafe {
        std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV, "0");
        std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV, "1");
    }

    let sink = Arc::new(RecordingWorkerGroupLiveSink::default());
    let mut registry = AIPerfRegistry::builtin().unwrap();
    registry
        .register_distributed_hooks(Arc::new(RecordingWorkerGroupLiveHooks {
            sink: sink.clone(),
        }))
        .unwrap();
    let mock = FixedMock::spawn();
    let artifact_dir = tempfile::tempdir().unwrap();
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 1,
        "concurrency": 1,
    }))
    .unwrap();
    let plan = plan(
        &mock.base_url,
        artifact_dir.path(),
        1,
        build_dataset(&registry, 1, 1),
        phase,
    );
    let factories = native_execution_factories();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let result = execute_test_plan(plan, request_executor, &factories, &registry);

    // SAFETY: restore both variables before releasing WORKER_GROUP_ENV_LOCK.
    unsafe {
        match previous_id {
            Some(value) => {
                std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV, value)
            }
            None => std::env::remove_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV),
        }
        match previous_count {
            Some(value) => std::env::set_var(
                aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV,
                value,
            ),
            None => std::env::remove_var(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV),
        }
    }

    let report = result.expect("prepared native run must complete");
    assert_eq!(
        report_error_count(&report),
        0,
        "fixture must produce one successful profiling record"
    );
    let offers = sink.offers.lock().unwrap();
    let initial = offers
        .first()
        .expect("production composition must register the worker group");
    assert_eq!(initial.observed_at_ns, 0);
    assert!(initial.phases.is_empty());
    assert_eq!(
        initial.heartbeat.counters,
        aiperf_core::model::distributed::heartbeat::HeartbeatCounters::default()
    );
    assert_eq!(
        offers
            .iter()
            .filter(|observation| {
                observation.observed_at_ns == 0
                    && observation.phases.is_empty()
                    && observation.heartbeat.counters
                        == aiperf_core::model::distributed::heartbeat::HeartbeatCounters::default()
            })
            .count(),
        1,
        "the first offer must be the unique empty worker-group registration"
    );
    assert!(
        offers.len() >= 3,
        "production composition must register, observe phase/record progress, and offer updates"
    );
    assert!(
        offers
            .iter()
            .any(|observation| observation.heartbeat.counters.completed >= 1),
        "the sink must receive the completed record folded by the real live fanout"
    );
    assert!(
        offers.iter().any(|observation| {
            observation.heartbeat.counters.completed >= 1
                && observation
                    .phases
                    .iter()
                    .map(|phase| phase.phase_name.as_str())
                    .eq(["profiling"])
        }),
        "the direct production path must offer its complete profiling phase"
    );
    drop(offers);
    let finishes = sink.finishes.lock().unwrap();
    let final_observation = finishes
        .first()
        .expect("execute_native_inner must finish the live sink after its scheduled run");
    let final_phase_names: Vec<_> = final_observation
        .phases
        .iter()
        .map(|phase| phase.phase_name.as_str())
        .collect();
    assert_eq!(final_phase_names, ["profiling"]);
    drop(finishes);
    let events = sink.events.lock().unwrap();
    let phase_offer = events.iter().position(|event| {
        matches!(
            event,
            WorkerGroupLiveEvent::Offer {
                completed,
                phase_names,
            } if *completed >= 1 && has_phase_names(phase_names, &["profiling"])
        )
    });
    let finish = events.iter().position(|event| {
        matches!(
            event,
            WorkerGroupLiveEvent::Finish {
                phase_names,
                ..
            } if has_phase_names(phase_names, &["profiling"])
        )
    });
    assert!(
        phase_offer.is_some_and(|offer| finish.is_some_and(|finish| offer < finish)),
        "the direct production path must offer phase progress before terminal finish"
    );
}

/// A lone multithread centralized issuer must start each same-role phase at
/// its own draw frontier, not the later phase's last-wins role base. Compare
/// actual dataset conversation ids with slices of a single-issuer reference.
#[test]
fn lone_multithread_same_role_phases_draw_their_own_dataset_windows() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::lone_multithread_same_role_phases_draw_their_own_dataset_windows"
        ),
        &[
            (aiperf_core::model::distributed::WORKER_GROUP_ID_ENV, None),
            (
                aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV,
                None,
            ),
            (
                aiperf_core::model::distributed::WORKER_GROUP_PHASE_ORDINAL_BASES_ENV,
                None,
            ),
        ],
    ) {
        return;
    }
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let phases: Vec<PhaseSpec> = serde_json::from_value(json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "requests": 8, "concurrency": 2},
        {"type": "concurrency", "name": "profiling_a", "exclude_from_results": false, "requests": 10, "concurrency": 2},
        {"type": "concurrency", "name": "profiling_b", "exclude_from_results": false, "requests": 10, "concurrency": 2}
    ]))
    .unwrap();
    let reference: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency", "name": "reference", "exclude_from_results": false,
        "requests": 28, "concurrency": 2
    }))
    .unwrap();
    let mut baseline = run_dispatch_records(
        &registry,
        &mock,
        1,
        build_dataset(&registry, 28, 1),
        reference,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    baseline.sort_by_key(|row| row["metadata"]["global_dispatch_index"].as_u64().unwrap());
    assert_eq!(baseline.len(), 28);
    let artifact_dir = tempfile::tempdir().unwrap();
    let mut parts = plan_parts_with_dispatch(
        &mock.base_url,
        artifact_dir.path(),
        2,
        build_dataset(&registry, 28, 1),
        phases[0].clone(),
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    parts.phases = phases;
    parts.authored_phase_indices = vec![Some(0), Some(1), Some(2)];
    let report = execute_test_plan(
        parts.into_plan(),
        Arc::new(HttpExecutionFactory),
        &native_execution_factories(),
        &registry,
    )
    .expect("lone multithread phased run completes");
    assert_eq!(report_error_count(&report), 0);
    let rows = worker_inputs::read_all_records(artifact_dir.path());
    assert_eq!(rows.len(), 28);
    let workers: std::collections::BTreeSet<_> = rows.iter().map(worker_id).collect();
    assert_eq!(
        workers.len(),
        2,
        "the sampler must actually run multithreaded"
    );
    for (name, range) in [
        ("warmup", 0..8),
        ("profiling_a", 8..18),
        ("profiling_b", 18..28),
    ] {
        let phase_rows: Vec<_> = rows
            .iter()
            .filter(|row| row["metadata"]["phase_name"] == name)
            .cloned()
            .collect();
        assert_eq!(
            sorted_conversation_ids(&phase_rows),
            sorted_conversation_ids(&baseline[range]),
            "{name} must draw its own authored window, not a role-shared frontier"
        );
    }
}

/// A cross-host worker group (two groups, one worker each, so `shardable` is
/// false and the single-thread arm runs) whose authored phases are NOT literally
/// named `warmup`/`profiling` must still capture the controller's run-global
/// ordinal bases.
///
/// The capture's per-phase base is what the autonomous issuer adds to a turn's
/// phase-local slot. The lossy `{warmup, profiling}`-only projection leaves the
/// second phase at base 0, so it stamps its ordinals inside the first phase's
/// `[0, W)` span and the controller merge fails with `DuplicateOrdinal`. The
/// exact by-name resolver must key `prime`/`measure` to their own bases.
#[test]
fn cross_host_capture_keeps_ordinal_bases_for_noncanonical_phase_names() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::cross_host_capture_keeps_ordinal_bases_for_noncanonical_phase_names"
        ),
        &[
            (
                aiperf_core::model::distributed::WORKER_GROUP_ID_ENV,
                Some("0"),
            ),
            (
                aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV,
                Some("2"),
            ),
        ],
    ) {
        return;
    }
    // The controller's authenticated join-reply bases, keyed by the authored
    // phase names. `prime` reserved the whole warmup span, so `measure` starts
    // at the run-global warmup count (2: one turn per group).
    aiperf_engine::kernel::distributed_hooks::install_controller_phase_ordinal_bases(
        std::collections::BTreeMap::from([
            ("prime".to_owned(), 0_u64),
            ("measure".to_owned(), 2_u64),
        ]),
    );
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let artifact_dir = tempfile::tempdir().unwrap();
    let prime: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "prime",
        "kind": "warmup",
        "exclude_from_results": true,
        "requests": 1,
        "concurrency": 1,
    }))
    .unwrap();
    let measure: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "measure",
        "exclude_from_results": false,
        "requests": 1,
        "concurrency": 1,
    }))
    .unwrap();
    let mut parts = plan_parts_with_dispatch(
        &mock.base_url,
        artifact_dir.path(),
        // One worker in this group: `request.workers > 1` is false, so the
        // single-thread arm — the one that builds the capture — runs.
        1,
        build_dataset(&registry, 2, 1),
        prime.clone(),
        aiperf_core::config::model::DispatchMode::Independent,
    );
    parts.phases = vec![prime, measure];
    parts.authored_phase_indices = vec![Some(0), Some(1)];
    let factories = native_execution_factories();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let report = execute_test_plan(parts.into_plan(), request_executor, &factories, &registry)
        .expect("cross-host single-thread-arm run must complete");
    assert_eq!(
        report_error_count(&report),
        0,
        "fixture must produce one successful record per phase"
    );

    let rows = read_all_records(artifact_dir.path());
    let ordinal_of = |phase: &str| -> Option<u64> {
        rows.iter()
            .find(|row| row["metadata"]["benchmark_phase"] == json!(phase))
            .and_then(|row| row["metadata"]["global_dispatch_index"].as_u64())
    };
    assert_eq!(
        ordinal_of("warmup"),
        Some(0),
        "the first phase owns slot 0 of the merged ordinal space"
    );
    assert_eq!(
        ordinal_of("profiling"),
        Some(2),
        "the second phase must start at the controller's run-global base, not 0 \
         (0 would collide with the first phase's [0, 2) span)"
    );
}

#[test]
fn execute_native_inner_merges_sharded_worker_group_live_sink_from_registry() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::execute_native_inner_merges_sharded_worker_group_live_sink_from_registry"
        ),
        &[],
    ) {
        return;
    }
    worker_group_live_capture_boundary(aiperf_core::config::model::DispatchMode::Independent);
}

#[test]
fn centralized_processors_merge_worker_group_only_live_and_warmup_artifacts() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::centralized_processors_merge_worker_group_only_live_and_warmup_artifacts"
        ),
        &[],
    ) {
        return;
    }
    worker_group_live_capture_boundary(aiperf_core::config::model::DispatchMode::Centralized);
}

fn worker_group_live_capture_boundary(mode: aiperf_core::config::model::DispatchMode) {
    let _env_guard = WORKER_GROUP_ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let previous_id = std::env::var_os(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV);
    let previous_count = std::env::var_os(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV);
    // SAFETY: WORKER_GROUP_ENV_LOCK excludes concurrent mutation of this pair.
    unsafe {
        std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV, "0");
        std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV, "1");
    }

    let sink = Arc::new(RecordingWorkerGroupLiveSink::default());
    let mut registry = AIPerfRegistry::builtin().unwrap();
    registry
        .register_distributed_hooks(Arc::new(RecordingWorkerGroupLiveHooks {
            sink: sink.clone(),
        }))
        .unwrap();
    let mock = FixedMock::spawn();
    let artifact_dir = tempfile::tempdir().unwrap();
    let warmup: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "warmup",
        "exclude_from_results": true,
        "requests": 4,
        "concurrency": 2,
    }))
    .unwrap();
    let profiling: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 4,
        "concurrency": 2,
    }))
    .unwrap();
    let mut plan = plan_with_dispatch(
        &mock.base_url,
        artifact_dir.path(),
        2,
        build_dataset(&registry, 8, 1),
        warmup,
        mode,
    );
    plan.phases.push(profiling);
    plan.authored_phase_indices.push(Some(1));
    let factories = native_execution_factories();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let _results_first = ForceResultsFirstGuard::enable();
    let result = execute_test_plan(plan, request_executor, &factories, &registry);

    // SAFETY: restore both variables before releasing WORKER_GROUP_ENV_LOCK.
    unsafe {
        match previous_id {
            Some(value) => {
                std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV, value)
            }
            None => std::env::remove_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV),
        }
        match previous_count {
            Some(value) => std::env::set_var(
                aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV,
                value,
            ),
            None => std::env::remove_var(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV),
        }
    }

    let report = result.expect("sharded prepared native run must complete");
    assert_eq!(
        report_error_count(&report),
        0,
        "fixture must produce successful profiling records"
    );
    let records = read_all_records(artifact_dir.path());
    assert_eq!(records.len(), 8);
    let ordinals = records
        .iter()
        .map(dispatch_index)
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(ordinals, (0..8).collect());
    assert_eq!(
        records
            .iter()
            .filter(|row| row["metadata"]["phase_name"] == "warmup")
            .count(),
        4
    );
    assert_eq!(
        records
            .iter()
            .filter(|row| row["metadata"]["phase_name"] == "profiling")
            .count(),
        4
    );
    let offers = sink.offers.lock().unwrap();
    let initial = offers
        .first()
        .expect("sharded composition must register the worker group");
    assert_eq!(initial.observed_at_ns, 0);
    assert!(initial.phases.is_empty());
    assert_eq!(
        initial.heartbeat.counters,
        aiperf_core::model::distributed::heartbeat::HeartbeatCounters::default()
    );
    assert_eq!(
        offers
            .iter()
            .filter(|observation| {
                observation.observed_at_ns == 0
                    && observation.phases.is_empty()
                    && observation.heartbeat.counters
                        == aiperf_core::model::distributed::heartbeat::HeartbeatCounters::default()
            })
            .count(),
        1,
        "the first offer must be the unique empty worker-group registration"
    );
    assert!(
        offers.iter().any(|observation| {
            observation.heartbeat.counters.completed >= 8
                && observation
                    .phases
                    .iter()
                    .map(|phase| phase.phase_name.as_str())
                    .eq(["warmup", "profiling"])
        }),
        "the forced results-first production path must drain every terminal shard update into one full observation"
    );
    drop(offers);
    let finishes = sink.finishes.lock().unwrap();
    let final_observation = finishes
        .first()
        .expect("sharded coordinator must finish the worker-group sink");
    let final_phase_names: Vec<_> = final_observation
        .phases
        .iter()
        .map(|phase| phase.phase_name.as_str())
        .collect();
    assert_eq!(
        final_phase_names,
        ["warmup", "profiling"],
        "the real sharded composition must retain warmup while every shard reaches profiling"
    );
    assert_eq!(final_observation.heartbeat.counters.completed, 8);
    drop(finishes);
    let events = sink.events.lock().unwrap();
    let terminal_offer = events.iter().position(|event| {
        matches!(
            event,
            WorkerGroupLiveEvent::Offer {
                completed,
                phase_names,
            } if *completed >= 8
                && has_phase_names(phase_names, &["warmup", "profiling"])
        )
    });
    let finish = events.iter().position(|event| {
        matches!(
            event,
            WorkerGroupLiveEvent::Finish {
                completed,
                phase_names,
            } if *completed >= 8
                && has_phase_names(phase_names, &["warmup", "profiling"])
        )
    });
    assert!(
        terminal_offer.is_some_and(|offer| finish.is_some_and(|finish| offer < finish)),
        "the real results-first coordinator path must offer the fully drained terminal state before finish"
    );
}

fn metric(row: &Value, tag: &str) -> Option<f64> {
    row.get("metrics")
        .and_then(|metrics| metrics.get(tag))
        .and_then(|metric| metric.get("value"))
        .and_then(Value::as_f64)
}

fn data_key(row: &Value) -> (i64, i64) {
    (
        metric(row, "input_sequence_length").unwrap().round() as i64,
        metric(row, "output_sequence_length").unwrap().round() as i64,
    )
}

/// `(turn_index, output_sequence_length)` shape key.
///
/// Unlike [`data_key`], this is stable for multi-turn conversations: real
/// ISL counts each request's exact sent body after its response
/// (`record_token_accounting`, the endpoint-aware post-response counter), so a later turn's ISL depends on
/// the specific random synthetic words at each conversation-history join --
/// content that varies per conversation even though every turn is generated
/// to the same nominal target length. `turn_index` captures conversation
/// position without that content-dependent BPE-boundary noise.
fn turn_shape_key(row: &Value) -> (i64, i64) {
    (
        row.get("metadata")
            .and_then(|m| m.get("turn_index"))
            .and_then(Value::as_i64)
            .expect("metadata.turn_index present"),
        metric(row, "output_sequence_length").unwrap().round() as i64,
    )
}

/// Visible OSL is now tokenizer output over the reconstructed response
/// text, not one count per SSE chunk: `FixedMock` emits `FIXED_OSL`
/// chunks of the single character `"x"`, which the run's tokenizer folds
/// into fewer tokens than chunks once concatenated.
fn expected_visible_osl() -> usize {
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    aiperf_core::model::exchange::TextTokenizer::count(&tokenizer, &"x".repeat(FIXED_OSL))
        .expect("tokenizing the fixed mock response text")
}

fn assert_pinned_records(rows: &[Value], expected_count: usize, expect_fixed_isl: bool) {
    assert_eq!(
        rows.len(),
        expected_count,
        "profiling record count must equal the dispatched request budget"
    );
    let expected_osl = expected_visible_osl();
    for row in rows {
        assert!(
            row.get("error").map(Value::is_null).unwrap_or(true),
            "no record may carry an error: {row}"
        );
        assert_eq!(
            metric(row, "output_sequence_length").unwrap().round() as usize,
            expected_osl,
            "OSL is reconciled to the tokenizer's count over the mock's reconstructed response text"
        );
        let isl = metric(row, "input_sequence_length").expect("input_sequence_length present");
        if expect_fixed_isl {
            assert_eq!(
                isl.round() as u64,
                FIXED_ISL,
                "single-turn ISL is the fixed synthetic input length"
            );
        } else {
            assert!(isl > 0.0, "ISL must be positive: {isl}");
        }
        let latency = metric(row, "request_latency").expect("request_latency present");
        assert!(latency > 0.0, "request_latency must be positive: {latency}");
        assert!(
            metric(row, "inter_token_latency").is_some(),
            "inter_token_latency present for multi-token records"
        );
        assert!(
            metric(row, "time_to_first_token")
                .map(|t| t > 0.0)
                .unwrap_or(false),
            "time_to_first_token present and positive"
        );
    }
}

fn sorted_data_keys(rows: &[Value]) -> Vec<(i64, i64)> {
    let mut keys: Vec<(i64, i64)> = rows.iter().map(data_key).collect();
    keys.sort_unstable();
    keys
}

/// The recorded `(turn_index, output_sequence_length)` multiset, sorted and
/// NOT deduplicated, so dropped or duplicated turn positions remain visible.
fn turn_shape_multiset(rows: &[Value]) -> Vec<(i64, i64)> {
    let mut keys: Vec<(i64, i64)> = rows.iter().map(turn_shape_key).collect();
    keys.sort_unstable();
    keys
}

/// The conversation identities a run actually drew, as a sorted multiset.
///
/// `sorted_data_keys` cannot express this: `synthetic_spec` pins every
/// conversation to the same ISL/OSL, so a `(ISL, OSL)` multiset is blind to
/// WHICH conversation each record came from.
fn sorted_conversation_ids(rows: &[Value]) -> Vec<String> {
    let mut ids: Vec<String> = rows
        .iter()
        .map(|row| {
            row.get("metadata")
                .and_then(|metadata| metadata.get("conversation_id"))
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("row missing metadata.conversation_id: {row}"))
                .to_string()
        })
        .collect();
    ids.sort();
    ids
}

/// Proves both `DispatchMode::Centralized` and `DispatchMode::Independent`
/// hold the TRUE aggregate concurrency cap even when it does NOT evenly
/// divide `workers` (`concurrency = 3`, `workers = 4`). `Independent`
/// mode's per-thread `owned_positions(cap, t, workers).max(1)` floor
/// would over-subscribe on its own — one thread's share would round
/// down to `0`, which the `.max(1)` floor bumps back up to `1` — but
/// `admitting_workers` (`sharded_scheduled.rs`) clamps the number of
/// worker OS threads actually spawned to the smallest statically
/// authored cap first, so every spawned thread gets a genuine non-zero
/// share and the floor is never reached with a cap this large.
/// `Centralized` mode instead admits every request from ONE issuer holding
/// the full cap, so the wire-observed peak concurrency across all worker
/// threads combined never exceeds the authored cap of 3.
///
/// Peak concurrency is measured server-side (`FixedMock::peak_concurrent`),
/// not from client-side admission bookkeeping, so this is a true
/// end-to-end proof of the aggregate cap actually enforced on the wire,
/// at the full `ScheduledRuntime`/`ShardedShared` integration level via HTTP
/// execution against this file's own [`FixedMock`] server.
#[test]
fn independent_and_centralized_hold_true_aggregate_concurrency_cap() {
    // See the doc comment above: both dispatch modes must hold the
    // authored aggregate cap of 3 across 4 worker threads.
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 24;
    let requests = 24u64;
    let phase = |concurrency: usize| -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "concurrency": concurrency,
        }))
        .unwrap()
    };
    let run = |dispatch_mode: aiperf_core::config::model::DispatchMode| {
        let artifact_dir = tempfile::tempdir().unwrap();
        let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
        let factories = native_execution_factories();
        let spec = plan_with_dispatch(
            &mock.base_url,
            artifact_dir.path(),
            4,
            build_dataset(&registry, entries, 1),
            phase(3),
            dispatch_mode,
        );
        let report = execute_test_plan(spec, request_executor, &factories, &registry)
            .expect("native run must complete");
        assert!(
            report_error_count(&report) == 0,
            "expected zero profiling errors, report: {report:?}"
        );
    };

    run(aiperf_core::config::model::DispatchMode::Independent);
    let sharded_peak = mock.peak_concurrent();
    assert!(
        sharded_peak <= 3,
        "Independent mode must hold the true aggregate concurrency cap (3), the same bound \
         Centralized mode is held to below: the `admitting_workers` participating-thread clamp \
         narrows the spawned thread count so a cap that does not evenly divide the worker \
         count is never floored past the authored value \
         (observed wire-side peak concurrent requests: {sharded_peak})"
    );

    mock.reset_peak();
    run(aiperf_core::config::model::DispatchMode::Centralized);
    let global_peak = mock.peak_concurrent();
    assert!(
        global_peak <= 3,
        "Centralized dispatch must enforce the true aggregate concurrency cap (3) \
         across all 4 worker threads combined, never exceeding it \
         (observed wire-side peak concurrent requests: {global_peak})"
    );
    assert_eq!(
        global_peak, 3,
        "the cap must actually be reached (proves this test exercises real \
         contention across all 4 worker threads, not an under-subscribed run); \
         got {global_peak}"
    );
}

/// Exercise a genuine worker-group process over HTTP. The scalar control
/// runs four OS-thread issuers; a flat rate series is reduced to one issuer
/// per process (which applies to worker groups as well as local
/// runs), and must still deliver the authored aggregate rate. The authored
/// rate here is worker-group-local; outer multi-group series partitioning
/// is a separate contract. Inspect records, including executing-worker IDs.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn independent_worker_group_flat_series_preserves_authored_aggregate_rate() {
    let _pacing_test = PACING_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(independent_worker_group_flat_series_preserves_authored_aggregate_rate)
        ),
        &[],
    ) {
        return;
    }
    let _env_guard = WORKER_GROUP_ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let previous_id = std::env::var_os(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV);
    let previous_count = std::env::var_os(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV);
    // SAFETY: the worker-group environment lock excludes sibling writers;
    // all spawned workers join before restoration and lock release below.
    unsafe {
        std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV, "0");
        std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV, "1");
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut registry = AIPerfRegistry::builtin().unwrap();
        registry
            .register_distributed_hooks(Arc::new(RecordingWorkerGroupLiveHooks {
                sink: Arc::new(RecordingWorkerGroupLiveSink::default()),
            }))
            .unwrap();
        let mock = FixedMock::spawn();
        let mut counts = Vec::new();
        for (dispatch, series) in [
            (aiperf_core::config::model::DispatchMode::Independent, false),
            (aiperf_core::config::model::DispatchMode::Independent, true),
        ] {
            let mut value = json!({"type": "constant", "name": "profiling",
                "exclude_from_results": false, "rate": 64.0, "duration": 1.0});
            if series {
                value["rate_series"] = json!({"points": [
                    {"time_s": 0.0, "qps": 64.0}, {"time_s": 1.0, "qps": 64.0},
                ]});
            }
            let phase: PhaseSpec = serde_json::from_value(value).unwrap();
            let rows = run_dispatch_records(
                &registry,
                &mock,
                4,
                build_dataset(&registry, 256, 1),
                phase,
                dispatch,
            );
            let ids: std::collections::BTreeSet<_> = rows.iter().map(worker_id).collect();
            // A rate series retargets ONE renewal frontier, so an
            // autonomous worker group runs one issuer for it; the scalar
            // control keeps its four real issuers. Either way the delivered
            // aggregate rate is asserted below.
            let expected_issuers = if series { 1 } else { 4 };
            assert_eq!(
                ids.len(),
                expected_issuers,
                "{dispatch:?} series={series}: unexpected issuer count (scalar must exercise \
                 four real issuers; a series reduces to one issuer per process)"
            );
            assert!(rows.iter().all(|row| {
                row["metadata"]["credit_issued_monotonic_ns"]
                    .as_i64()
                    .is_some()
            }));
            eprintln!(
                "worker-group W=4 64QPS 1s {dispatch:?} series={series}: records={}",
                rows.len()
            );
            counts.push(rows.len());
        }
        counts
    }));
    // SAFETY: restore on both success and panic while holding the lock.
    unsafe {
        match previous_id {
            Some(value) => {
                std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV, value)
            }
            None => std::env::remove_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV),
        }
        match previous_count {
            Some(value) => std::env::set_var(
                aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV,
                value,
            ),
            None => std::env::remove_var(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV),
        }
    }
    let counts = result.unwrap();
    for count in &counts {
        assert!(
            (48..=72).contains(count),
            "64QPS must remain aggregate, not four full-rate copies: {counts:?}"
        );
    }
    assert!(
        counts[0].abs_diff(counts[1]) <= 8,
        "flat series must track scalar control: {counts:?}"
    );
}

/// The `Independent`-dispatch half of the constant-pattern parity story:
/// with the per-thread arrival stagger in place, the merged
/// `credit_issued_ns` timeline of a `Constant` phase must approximate the
/// single-issuer `1/R` grid (inter-arrival CV near 0), not the
/// shape of W coincident batches per thread-period (CV = sqrt(W-1) ~ 1.73
/// at W=4).
///
/// The band is generous because each thread anchors its schedule at its
/// own spawn-time phase start: cross-thread spawn skew shifts each
/// thread's grid by a fixed sub-millisecond-to-few-millisecond offset, so
/// the merged stream is the exact grid plus a small fixed per-thread
/// jitter. Even a pathological few-ms skew stays far below 1.73. The
/// aggregate-rate band also proves the stagger leaves the
/// delivered throughput unchanged.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn independent_paces_constant_arrivals_on_the_single_issuer_grid() {
    let _pacing_test = PACING_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    const WORKERS: usize = 4;
    // 50/s global slices to 12.5/s per thread at W=4: 80ms thread period, 20ms grid step.
    const RATE_PER_SEC: f64 = 50.0;
    const REQUESTS: u64 = 40; // 10 per thread at W=4.

    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "constant",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": REQUESTS,
        "rate": RATE_PER_SEC,
    }))
    .unwrap();

    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let spec = plan_with_dispatch(
        &mock.base_url,
        artifact_dir.path(),
        WORKERS,
        build_dataset(&registry, REQUESTS as usize, 1),
        phase.clone(),
        aiperf_core::config::model::DispatchMode::Independent,
    );
    let report = execute_test_plan(spec, request_executor, &factories, &registry)
        .expect("native run must complete");
    assert!(
        report_error_count(&report) == 0,
        "expected zero profiling errors, report: {report:?}"
    );
    let rows = read_records(artifact_dir.path());
    assert_eq!(
        rows.len(),
        REQUESTS as usize,
        "every issued request must produce one profiling record"
    );
    let mut issued: Vec<i64> = rows
        .iter()
        .map(|row| {
            row.get("metadata")
                .and_then(|m| m.get("credit_issued_monotonic_ns"))
                .and_then(Value::as_i64)
                .expect("record carries credit_issued_ns for a rate phase")
        })
        .collect();
    issued.sort_unstable();

    let gaps: Vec<f64> = issued.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
    let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
    let variance = gaps.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / gaps.len() as f64;
    let cv = variance.sqrt() / mean;
    eprintln!(
        "independent constant merged-timeline inter-arrival CV across {WORKERS} \
         threads: {cv:.3} (bursty shape: ~1.73; single-issuer grid: 0)"
    );
    assert!(
        cv < 0.5,
        "Independent dispatch must interleave the {WORKERS} sliced constant streams \
         onto the single-issuer grid (CV near 0 with per-thread spawn-skew jitter), \
         not the coincident-batch shape (CV ~1.73); measured {cv:.3}"
    );

    let span_ns = (issued.last().unwrap() - issued.first().unwrap()).max(1);
    let aggregate_rate = (REQUESTS as f64 - 1.0) / (span_ns as f64 / 1e9);
    eprintln!(
        "independent-mode aggregate rate across {WORKERS} threads: \
         {aggregate_rate:.1}/s (configured {RATE_PER_SEC}/s)"
    );
    assert!(
        (RATE_PER_SEC * 0.65..=RATE_PER_SEC * 1.35).contains(&aggregate_rate),
        "the stagger must not change the delivered aggregate rate; measured \
         {aggregate_rate:.1}/s vs configured {RATE_PER_SEC}/s"
    );
}

/// Run one prepared native plan under `dispatch_mode`/`workers` and return
/// its profiling records. Shared by the `Centralized` proofs below.
fn run_dispatch_records(
    registry: &AIPerfRegistry,
    mock: &FixedMock,
    workers: usize,
    dataset: aiperf_workloads::input::dataset_input::PreparedDatasetInput,
    phase: PhaseSpec,
    dispatch_mode: aiperf_core::config::model::DispatchMode,
) -> Vec<Value> {
    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let spec = plan_with_dispatch(
        &mock.base_url,
        artifact_dir.path(),
        workers,
        dataset,
        phase,
        dispatch_mode,
    );
    let report = execute_test_plan(spec, request_executor, &factories, registry)
        .expect("native run must complete");
    assert!(
        report_error_count(&report) == 0,
        "expected zero profiling errors, report: {report:?}"
    );
    read_records(artifact_dir.path())
}

/// Proves the whole point of `DispatchMode::Centralized`: ONE issuer loop
/// routes every turn as a credit to `W` worker threads over the
/// thread-per-core executor and dispatches every request EXACTLY ONCE.
///
/// Exactly-once is proven end-to-end by data equivalence to the authoritative
/// single-thread (`workers = 1`) run: the `Centralized` `workers = 4` record
/// stream must carry the SAME per-request `(ISL, OSL)` multiset as the single
/// dispatcher, with no dropped or duplicated turn. Retained records themselves
/// remain in completion order.
#[test]
fn centralized_dispatches_every_request_exactly_once() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 24;
    let requests = 24u64;
    let phase = || -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "concurrency": 4,
        }))
        .unwrap()
    };

    // Authoritative single dispatcher: workers=1 issues every turn from one
    // loop in exact global order.
    let baseline = run_dispatch_records(
        &registry,
        &mock,
        1,
        build_dataset(&registry, entries, 1),
        phase(),
        aiperf_core::config::model::DispatchMode::Independent,
    );
    let baseline_keys = sorted_data_keys(&baseline);

    // The issuer routes a credit and returns; the worker returns that
    // credit out of band. A lost credit, a doubly-routed one, or a merge
    // ordered by completion timing would each break one of the three
    // assertions below.
    let push = run_dispatch_records(
        &registry,
        &mock,
        4,
        build_dataset(&registry, entries, 1),
        phase(),
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    assert_eq!(
        push.len(),
        requests as usize,
        "Centralized must produce exactly one record per routed credit \
         (every credit routed once and returned once — no loss, no duplicate)"
    );
    assert_eq!(
        sorted_data_keys(&push),
        baseline_keys,
        "Centralized's record stream must carry the same per-request multiset \
         the single dispatcher does (exactly once)"
    );
}

#[test]
fn centralized_processor_deterministic_records_match_workers_one_two_and_four() {
    centralized_deterministic_record_parity();
}

#[test]
fn centralized_retained_deterministic_records_match_workers_one_two_and_four() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(centralized_retained_deterministic_records_match_workers_one_two_and_four)
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", Some("0"))],
    ) {
        return;
    }
    assert!(!aiperf_engine::phase::execute::plan::exact_fold_enabled_by_env());
    centralized_deterministic_record_parity();
}

fn centralized_deterministic_record_parity() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requests = 24;
    let mut baseline = None;
    for workers in [1, 2, 4] {
        let phase = serde_json::from_value(json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "concurrency": 4,
        }))
        .unwrap();
        let records = run_dispatch_records(
            &registry,
            &mock,
            workers,
            build_dataset(&registry, requests, 1),
            phase,
            aiperf_core::config::model::DispatchMode::Centralized,
        );
        assert_eq!(records.len(), requests);
        let ordinals: std::collections::BTreeSet<_> = records.iter().map(dispatch_index).collect();
        assert_eq!(ordinals, (0..requests as u64).collect());
        let canonical = canonical_deterministic_bytes(&records);
        if let Some(expected) = &baseline {
            assert_eq!(&canonical, expected, "record parity at workers={workers}");
        } else {
            baseline = Some(canonical);
        }
    }
}

/// A shared byte sink capturing the engine's live event stream for the
/// off-thread summary tests (the writer thread appends; the test reads).
struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for SharedBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The exact live-summary tick computes OFF the single issuer's thread: a
/// real `Centralized` run with a real live publisher keeps putting
/// requests on the wire while the first summary job is parked on the
/// blocking pool, every tick during the park coalesces without spawning
/// another job, and after release the run drains (recovering the fold
/// through the done path) and completes with the exact record multiset.
///
/// The stage barrier is deterministic, never wall-ordered: concurrency 1
/// plus the mock's held SECOND response pins the wire at 2 served requests
/// with the third admission owed, so the watcher proves (a) the issuer
/// still owes an admission when the summary job confirms parked entry,
/// (b) once the response is released the NEW wire admission arrives while
/// the summary job is STILL parked (the guard releases the job only after
/// the wire move), and (c) the run then completes exactly. The final live
/// fold's exactness is proven by the driver-level drain test in
/// `sharded_scheduled` — the production terminal intentionally discards
/// pending coalesced offers, so no last-frame claim is made here.
///
/// Process-global gate ⇒ child-isolated. The engine runs on the test
/// thread; a watcher thread holds the gate and observes the mock's
/// wire-side served counter, releasing both the mock latch and the summary
/// job on every exit path (including assertion failure) via `Drop`.
#[test]
fn centralized_live_summary_offload_never_stalls_wire_dispatch() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(centralized_live_summary_offload_never_stalls_wire_dispatch)
        ),
        &[],
    ) {
        return;
    }
    let gate = aiperf_engine::phase::sharded_scheduled::test_summary_gate::install();
    let aiperf_engine::phase::sharded_scheduled::test_summary_gate::Gate { entered, release } =
        gate;
    // Every exit path (assertion failure, timeout, panic) frees BOTH the
    // latched mock response and the parked summary job, so the engine run
    // can never wedge behind a failed watcher.
    struct ReleaseOnDrop {
        release: Option<std::sync::mpsc::Sender<()>>,
        hold: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            self.hold.store(0, std::sync::atomic::Ordering::SeqCst);
            drop(self.release.take());
        }
    }

    const REQUESTS: u64 = 3;
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let served = mock.served_counter();
    let hold = mock.response_hold_latch();
    // Hold the SECOND response: under concurrency 1 the wire pins at 2
    // served requests with the third admission owed, and no tick/wall
    // interleaving can change that until the latch clears.
    hold.store(2, std::sync::atomic::Ordering::SeqCst);
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": REQUESTS,
        "concurrency": 1,
    }))
    .unwrap();
    let artifact_dir = tempfile::tempdir().unwrap();

    // A real duplex live publisher over a capturing event writer, so the
    // run takes the production `drive_centralized_live` join arm.
    let buffer = Arc::new(Mutex::new(Vec::new()));
    let (events, _writer_join) = aiperf_engine::kernel::event_writer::spawn(
        SharedBuffer(buffer),
        aiperf_core::clock::SimClock::new(),
        aiperf_engine::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let live_publisher = aiperf_engine::capture::execute::live_publisher::LivePublisherInputs {
        events,
        sequencer: Arc::new(aiperf_engine::kernel::event_writer::Sequencer::new()),
        live_gpu_telemetry: aiperf_engine::kernel::control_reader::LiveGpuTelemetry::new(
            false, false,
        ),
        owned_tree: None,
        memory_census_trigger: None,
        defer_complete_readiness_to_caller: false,
        complete_readiness: std::sync::Arc::new(std::sync::OnceLock::new()),
    };
    let mut spec = plan_with_dispatch(
        &mock.base_url,
        artifact_dir.path(),
        4,
        build_dataset(&registry, REQUESTS as usize, 1),
        phase,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    // Short injected cadence: a tick lands while the second response is
    // held (the run cannot complete before the watcher acts).
    spec.live_stats_interval = std::time::Duration::from_millis(50);

    let watcher = std::thread::spawn(move || {
        let _release_guard = ReleaseOnDrop {
            release: Some(release),
            hold: hold.clone(),
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        // The held second response pins the wire at 2 regardless of when
        // the tick fires relative to dispatch.
        while served.load(std::sync::atomic::Ordering::SeqCst) < 2 {
            assert!(
                std::time::Instant::now() < deadline,
                "the held stage never received its second request"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // The first tick parks the exact-summary job on the blocking pool
        // while the issuer still owes the third admission.
        entered
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the first live tick parks its summary job");
        assert_eq!(
            served.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the issuer must still owe the third admission while the \
             second response is held and the summary job is parked"
        );
        // Release the held RESPONSE only: the new wire admission must
        // arrive while the SUMMARY job stays parked.
        hold.store(0, std::sync::atomic::Ordering::SeqCst);
        while served.load(std::sync::atomic::Ordering::SeqCst) < REQUESTS as usize {
            assert!(
                std::time::Instant::now() < deadline,
                "dispatch stalled behind the off-thread live summary"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // Every tick during the park coalesced: still exactly one job.
        assert_eq!(
            aiperf_engine::phase::sharded_scheduled::test_summary_gate::spawns(),
            1
        );
        // Guard drop here releases the parked summary job, after the new
        // wire admission was observed.
    });

    let report = execute_test_plan_with_live_publisher(spec, &registry, live_publisher);
    assert_eq!(report_error_count(&report), 0);
    let records = read_records(artifact_dir.path());
    assert_eq!(records.len(), REQUESTS as usize);
    watcher.join().expect("gate watcher");
    // No post-release spawn bound: the decisive single-flight assertion is
    // the watcher's in-park spawns==1 — after release an ordinary tick may
    // legitimately coalesce further refreshes under slow scheduling.
}

/// `execute_test_plan` with a live publisher attached (the production
/// `Centralized` + duplex-publisher arm of `compose_sidecars`).
fn execute_test_plan_with_live_publisher(
    spec: NativeWorkloadPlan,
    registry: &AIPerfRegistry,
    live_publisher: aiperf_engine::capture::execute::live_publisher::LivePublisherInputs,
) -> aiperf_core::model::metrics::NativeReport {
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let mut transaction = TestPreparedRunTransaction::new();
    execute_prepared_native_plan_uncommitted_selected(
        spec,
        request_executor,
        &factories,
        registry,
        None,
        &mut transaction,
        aiperf_core::model::report::report_output::ReportPairRunFacts::new(),
        std::collections::BTreeMap::new(),
        None,
        Some(live_publisher),
        None,
    )
    .expect("native run must complete");
    transaction.take_report()
}

/// `Centralized` aggregate-concurrency exactness.
///
/// The property most at risk in a credit router: the issuer does not hold
/// a future per in-flight request, so the ONLY thing bounding aggregate
/// concurrency is that the admission slot is released when the worker
/// RETURNS the credit. Release it anywhere earlier — at routing, at the
/// queue hand-off, at first token — and the wire peak blows straight past
/// the authored cap while every summary metric still looks plausible.
/// Measured server-side, across all 4 worker threads combined.
#[test]
fn centralized_enforces_true_aggregate_concurrency_cap() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 24;
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 24u64,
        "concurrency": 3,
    }))
    .unwrap();

    mock.reset_peak();
    let rows = run_dispatch_records(
        &registry,
        &mock,
        4,
        build_dataset(&registry, entries, 1),
        phase,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    assert_eq!(rows.len(), 24, "every request must produce one record");
    let peak = mock.peak_concurrent();
    assert!(
        peak <= 3,
        "Centralized must enforce the true aggregate concurrency cap (3) across all \
         4 worker threads combined — the credit's admission slot is released only \
         on credit return (observed wire peak: {peak})"
    );
    assert_eq!(
        peak, 3,
        "the cap must actually be reached (proves real cross-thread contention, \
         not an under-subscribed run); got {peak}"
    );
}

/// `Centralized` aggregate-rate ceiling across real worker threads.
///
/// One issuer paces the FULL global rate through the local per-phase
/// interval grid, without any cross-thread admission gate. Routing credits
/// instead of awaiting replies must not let issuance run `W ×` too fast.
/// Minimum throughput is not a wall-clock invariant: CPU starvation can
/// exceed the bounded catch-up window and legitimately re-anchor the grid.
/// `centralized_paces_full_rate_on_sim_clock` checks exact pacing separately.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn centralized_paces_true_aggregate_rate() {
    let _pacing_test = PACING_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    const WORKERS: usize = 4;
    const RATE_PER_SEC: f64 = 50.0;
    const REQUESTS: u64 = 40;

    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "constant",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": REQUESTS,
        "rate": RATE_PER_SEC,
    }))
    .unwrap();

    let rows = run_dispatch_records(
        &registry,
        &mock,
        WORKERS,
        build_dataset(&registry, REQUESTS as usize, 1),
        phase,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    assert_eq!(
        rows.len(),
        REQUESTS as usize,
        "every issued request must produce one profiling record"
    );
    let mut issued: Vec<i64> = rows
        .iter()
        .map(|row| {
            row.get("metadata")
                .and_then(|m| m.get("credit_issued_monotonic_ns"))
                .and_then(Value::as_i64)
                .expect("record carries credit_issued_ns for a rate phase")
        })
        .collect();
    issued.sort_unstable();
    let span_ns = (issued.last().unwrap() - issued.first().unwrap()).max(1);
    let push_rate = (REQUESTS as f64 - 1.0) / (span_ns as f64 / 1e9);
    eprintln!(
        "centralized aggregate rate across {WORKERS} threads: {push_rate:.1}/s \
         (configured global rate {RATE_PER_SEC}/s)"
    );
    assert!(
        push_rate < RATE_PER_SEC * 1.35,
        "Centralized must pace the AGGREGATE rate across all {WORKERS} worker threads \
         at the global {RATE_PER_SEC}/s, NOT ~{WORKERS}x too fast; measured {push_rate:.1}/s"
    );
}

/// A multi-turn `Centralized` run must complete every turn of every session.
///
/// Continuations are the case a credit router can silently break: the next
/// turn is scheduled from the completion callback, which the credit-return
/// loop runs INLINE. If that loop parked, dropped an entry, or settled a
/// credit twice, sessions would stall short of their turn count and the
/// phase would hang on its drain barrier rather than fail loudly.
#[test]
fn centralized_completes_every_turn_of_a_multi_turn_session() {
    const SESSIONS: usize = 6;
    const TURNS: usize = 3;

    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    // Bounded by SESSIONS, not by a request budget: under a request budget
    // a session slot frees at each session's final turn, so sessions that
    // finish out of lockstep legitimately start a seventh session before
    // the budget runs out (still exactly the budgeted turn count, but not
    // whole sessions). The session bound stops starting sessions at
    // SESSIONS and runs every started one to its last turn.
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "sessions": SESSIONS as u64,
        "concurrency": 3,
    }))
    .unwrap();

    let rows = run_dispatch_records(
        &registry,
        &mock,
        4,
        build_dataset(&registry, SESSIONS, TURNS),
        phase,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    assert_eq!(
        rows.len(),
        SESSIONS * TURNS,
        "every turn of every session must reach a record under Centralized"
    );
    let mut turn_indices: Vec<u64> = rows
        .iter()
        .map(|row| {
            row.get("metadata")
                .and_then(|m| m.get("turn_index"))
                .and_then(Value::as_u64)
                .expect("record carries its turn index")
        })
        .collect();
    turn_indices.sort_unstable();
    let mut expected: Vec<u64> = (0..SESSIONS).flat_map(|_| 0..TURNS as u64).collect();
    expected.sort_unstable();
    assert_eq!(
        turn_indices, expected,
        "Centralized must dispatch each session's turns 0..{TURNS} exactly once"
    );
}

/// The executor must HONOR `CentralizedRouterAdapter`'s placement, not
/// merely report a worker id.
///
/// The adapter's own unit tests
/// (`worker_runtime::centralized_router`) prove its decisions in isolation, and
/// the engine centralized-sticky-reuse e2e suite proves the
/// sticky half through a real backend. Neither asserts the
/// LOAD-BALANCING half at this layer: that the router spreads distinct
/// sessions across the whole worker grid AND that the real dispatch runs
/// each of them on the worker it named.
///
/// `metadata.worker_id` is the independent witness that makes this an
/// executor-level proof rather than a router-level one. It is stamped by
/// the executing worker thread itself, from the per-thread `record_label`
/// that thread captured at spawn (`turn_execution.rs`'s
/// `attribute_worker`), never from the adapter's own bookkeeping — so a
/// command that was routed to worker N but ran somewhere else would show
/// up here as a session split across two ids.
///
/// Both assertions are deterministic under the router's tie-break chain,
/// not timing-dependent. Every worker starts with equal load,
/// `active_sessions`, and `virtual_sent_credits`, and a session's first
/// turn is non-final, so it binds a sticky root and increments
/// `active_sessions` on the worker it picked. Whether or not earlier turns
/// have completed by then, a worker that already owns a session loses the
/// `active_sessions` tie (and then the `virtual_sent_credits` tie) to one
/// that does not, so the first `WORKERS` sessions land on `WORKERS`
/// distinct workers.
#[test]
fn centralized_executes_each_session_on_the_worker_the_router_balanced_it_onto() {
    const WORKERS: usize = 4;
    const SESSIONS: usize = 8;
    const TURNS: usize = 3;

    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": (SESSIONS * TURNS) as u64,
        "concurrency": WORKERS,
    }))
    .unwrap();

    let rows = run_dispatch_records(
        &registry,
        &mock,
        WORKERS,
        build_dataset(&registry, SESSIONS, TURNS),
        phase,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    assert_eq!(rows.len(), SESSIONS * TURNS);

    let mut executed_on: std::collections::BTreeMap<&str, std::collections::BTreeSet<&str>> =
        std::collections::BTreeMap::new();
    for row in &rows {
        let session = row
            .get("metadata")
            .and_then(|metadata| metadata.get("conversation_id"))
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("record missing metadata.conversation_id: {row}"));
        executed_on
            .entry(session)
            .or_default()
            .insert(worker_id(row));
    }
    assert_eq!(
        executed_on.len(),
        SESSIONS,
        "every session must appear in the record stream"
    );

    // Sticky placement honored by the real dispatch: the router pinned each
    // session to one worker, and every turn of it EXECUTED there.
    for (session, workers) in &executed_on {
        assert_eq!(
            workers.len(),
            1,
            "session {session} executed on {workers:?}; the router pinned it to one \
             worker, so a second executing id means the dispatch did not honor the \
             placement"
        );
    }

    // Load balancing honored: the router spread the sessions over the whole
    // grid, and every one of those workers really did execute work. A
    // degenerate run that funnelled everything onto one thread would still
    // satisfy the sticky assertion above.
    let used: std::collections::BTreeSet<&str> = executed_on.values().flatten().copied().collect();
    assert_eq!(
        used.len(),
        WORKERS,
        "with {SESSIONS} sessions over {WORKERS} workers the router must place on \
         every worker and the executor must run on every one of them; saw {used:?}"
    );
}

#[test]
fn concurrency_workers_gt_1_independent_data_matches_single_thread() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 16;
    let requests = 16u64;
    let phase = |concurrency: usize| -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "concurrency": concurrency,
        }))
        .unwrap()
    };

    let baseline = run_and_read_records(
        &registry,
        &mock,
        1,
        build_dataset(&registry, entries, 1),
        phase(4),
    );
    assert_pinned_records(&baseline, requests as usize, true);

    let sharded = run_and_read_records(
        &registry,
        &mock,
        4,
        build_dataset(&registry, entries, 1),
        phase(4),
    );
    assert_pinned_records(&sharded, requests as usize, true);

    assert_eq!(
        sorted_data_keys(&baseline),
        sorted_data_keys(&sharded),
        "sharded workers>1 must be DATA-identical to the single-thread baseline"
    );
}

/// `Centralized`-mode twin of
/// `concurrency_workers_gt_1_independent_data_matches_single_thread`:
/// the same single-thread-baseline data-multiset assertion, but with
/// `workers = 4` dispatched under `DispatchMode::Centralized` instead of
/// `Independent`. Proves `Centralized` mode is data-identical to the
/// authoritative single dispatcher for the `concurrency` phase shape,
/// not just an approximation of it.
#[test]
fn concurrency_workers_gt_1_centralized_data_matches_single_thread() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 16;
    let requests = 16u64;
    let phase = |concurrency: usize| -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "concurrency": concurrency,
        }))
        .unwrap()
    };

    let baseline = run_dispatch_records(
        &registry,
        &mock,
        1,
        build_dataset(&registry, entries, 1),
        phase(4),
        aiperf_core::config::model::DispatchMode::Independent,
    );
    assert_pinned_records(&baseline, requests as usize, true);

    let global = run_dispatch_records(
        &registry,
        &mock,
        4,
        build_dataset(&registry, entries, 1),
        phase(4),
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    assert_pinned_records(&global, requests as usize, true);

    assert_eq!(
        sorted_data_keys(&baseline),
        sorted_data_keys(&global),
        "Centralized workers>1 must be DATA-identical to the single-thread baseline"
    );
}

/// `Centralized` at `workers > 1` must draw the SAME conversation multiset a
/// single unpartitioned issuer draws.
///
/// Its one issuer walks the whole corpus and recycles once at the end of it,
/// so `entries = 5`, `workers = 2`, `requests = 8` draws `0, 1, 2, 3, 4, 0, 1,
/// 2` exactly as the single-thread baseline does. Per-shard residue classes
/// would instead recycle inside each shard (`{0, 2, 4}` walking `0, 2, 4, 0`
/// and `{1, 3}` walking `1, 3, 1, 3`) and change the multiplicities; 2 does
/// not divide 5, so the fixture exposes that.
///
/// The oracle sorts, so this pins the drawn MULTISET, not the draw order.
///
/// `sorted_data_keys` cannot see this (every conversation has the same
/// ISL/OSL), which is why the identity oracle exists.
#[test]
fn centralized_workers_gt_1_draws_the_single_issuer_conversation_multiset() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 5;
    let requests = 8u64;
    let phase = || -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "concurrency": 2,
        }))
        .unwrap()
    };

    // The authority: one issuer over the whole corpus, recycling once at the
    // end of it.
    let baseline = run_dispatch_records(
        &registry,
        &mock,
        1,
        build_dataset(&registry, entries, 1),
        phase(),
        aiperf_core::config::model::DispatchMode::Independent,
    );
    assert_pinned_records(&baseline, requests as usize, true);

    let global = run_dispatch_records(
        &registry,
        &mock,
        2,
        build_dataset(&registry, entries, 1),
        phase(),
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    assert_pinned_records(&global, requests as usize, true);

    assert_eq!(
        sorted_conversation_ids(&global),
        sorted_conversation_ids(&baseline),
        "Centralized at workers>1 must draw the single issuer's conversation \
         multiset, not W interleaved per-shard recycle cycles"
    );
}

#[test]
fn poisson_workers_gt_1_independent_data_matches_single_thread() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 12;
    let requests = 12u64;
    let phase = || -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "poisson",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "rate": 200.0,
        }))
        .unwrap()
    };

    let baseline = run_and_read_records(
        &registry,
        &mock,
        1,
        build_dataset(&registry, entries, 1),
        phase(),
    );
    assert_pinned_records(&baseline, requests as usize, true);

    let sharded = run_and_read_records(
        &registry,
        &mock,
        4,
        build_dataset(&registry, entries, 1),
        phase(),
    );
    assert_pinned_records(&sharded, requests as usize, true);

    assert_eq!(
        sorted_data_keys(&baseline),
        sorted_data_keys(&sharded),
        "sharded Poisson workers>1 must be DATA-identical to the baseline"
    );
}

/// `Centralized`-mode twin of
/// `poisson_workers_gt_1_independent_data_matches_single_thread`.
#[test]
fn poisson_workers_gt_1_centralized_data_matches_single_thread() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 12;
    let requests = 12u64;
    let phase = || -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "poisson",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "rate": 200.0,
        }))
        .unwrap()
    };

    let baseline = run_dispatch_records(
        &registry,
        &mock,
        1,
        build_dataset(&registry, entries, 1),
        phase(),
        aiperf_core::config::model::DispatchMode::Independent,
    );
    assert_pinned_records(&baseline, requests as usize, true);

    let global = run_dispatch_records(
        &registry,
        &mock,
        4,
        build_dataset(&registry, entries, 1),
        phase(),
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    assert_pinned_records(&global, requests as usize, true);

    assert_eq!(
        sorted_data_keys(&baseline),
        sorted_data_keys(&global),
        "Centralized Poisson workers>1 must be DATA-identical to the baseline"
    );
}

fn assert_user_centric_session_shapes(dispatch_mode: aiperf_core::config::model::DispatchMode) {
    // Keep these multi-runtime runs from contending with the neighboring
    // rate-bound proofs, even though this oracle has no wall-clock bound.
    let _pacing_test = PACING_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let registry = AIPerfRegistry::builtin().unwrap();
    let sessions = 12;
    let osl = expected_visible_osl() as i64;
    for workers in [1, 4] {
        // No response can complete before all sessions start. This is the
        // adverse ordering a request-bound oracle cannot see,
        // not an assumption that the mock is fast enough to see turn 1.
        let mock = FixedMock::spawn_with_response_gate(sessions);
        let phase: PhaseSpec = serde_json::from_value(json!({
            "type": "user_centric",
            "name": "profiling",
            "exclude_from_results": false,
            "sessions": sessions,
            "rate": 200.0,
            "users": 4,
        }))
        .unwrap();
        let rows = run_dispatch_records(
            &registry,
            &mock,
            workers,
            build_dataset(&registry, sessions, 2),
            phase,
            if workers == 1
                && dispatch_mode != aiperf_core::config::model::DispatchMode::Centralized
            {
                aiperf_core::config::model::DispatchMode::Independent
            } else {
                dispatch_mode
            },
        );
        // The gate exists to fix admission order, so it must have opened on
        // its count. A fallback release means the run never admitted
        // `sessions` sessions and the ordering this proof rests on did not
        // hold -- fail rather than let the bounded wait quietly substitute.
        assert_eq!(
            mock.gate_fallback_count(),
            0,
            "the admission gate must open on its count, not time out"
        );
        // The authored plan's aged users are 2/3/4, each with one remaining
        // turn; the fresh user and all replacements have two. Sharded ids
        // map local_id * workers + thread_id (phase scope is the identity).
        // An overdue replacement pump can beat an initial user's timer to
        // the session cap, so do not require all three aged users to start.
        let aged_ids: &[u64] = if workers == 1
            || dispatch_mode == aiperf_core::config::model::DispatchMode::Centralized
        {
            &[2, 3, 4]
        } else {
            &[8, 13, 18]
        };
        let mut by_session = std::collections::BTreeMap::<u64, Vec<(i64, i64)>>::new();
        for row in &rows {
            let id = row["metadata"]["x_correlation_id"]
                .as_str()
                .expect("session correlation id present")
                .parse::<u64>()
                .expect("user-centric correlation id is numeric");
            by_session.entry(id).or_default().push(turn_shape_key(row));
        }
        assert_eq!(
            by_session.len(),
            sessions,
            "every admitted session has a unique id"
        );
        if dispatch_mode == aiperf_core::config::model::DispatchMode::Centralized {
            assert!(
                by_session.contains_key(&5),
                "workers={workers}: centralized transport must retain the fresh authored user"
            );
        }
        let mut expected_count = 0;
        for (id, shapes) in &mut by_session {
            shapes.sort_unstable();
            let expected = if aged_ids.contains(id) {
                vec![(0, osl)]
            } else {
                vec![(0, osl), (1, osl)]
            };
            expected_count += expected.len();
            assert_eq!(
                *shapes, expected,
                "workers={workers}, mode={dispatch_mode:?}, session={id}: every admitted session must drain exactly its planned turns"
            );
        }
        assert_pinned_records(&rows, expected_count, false);
        // At most three of twelve sessions can be aged, so both authored
        // turn positions are exercised even if initial timers are starved.
        assert!(by_session.values().any(|shapes| shapes.len() == 2));
    }
}

#[test]
fn user_centric_workers_gt_1_independent_sessions_match_the_authored_plan() {
    assert_user_centric_session_shapes(aiperf_core::config::model::DispatchMode::Independent);
}

#[test]
fn user_centric_request_budget_can_exclude_all_continuations() {
    let _pacing_test = PACING_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let registry = AIPerfRegistry::builtin().unwrap();
    let requests = 12;
    for (workers, dispatch_mode) in [
        (1, aiperf_core::config::model::DispatchMode::Independent),
        (4, aiperf_core::config::model::DispatchMode::Independent),
    ] {
        // Replacements are open-loop (user_centric::execute), whereas
        // continuations wait for terminal responses (issue_user_turn).
        // Exhaust the request cap before releasing any response: the product
        // promises a wire budget, not coverage of every authored turn shape.
        let mock = FixedMock::spawn_with_response_gate(requests);
        let phase: PhaseSpec = serde_json::from_value(json!({
            "type": "user_centric",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "rate": 200.0,
            "users": 4,
        }))
        .unwrap();
        let rows = run_dispatch_records(
            &registry,
            &mock,
            workers,
            build_dataset(&registry, requests, 2),
            phase,
            dispatch_mode,
        );
        assert_eq!(
            mock.gate_fallback_count(),
            0,
            "the admission gate must open on its count, not time out"
        );
        assert_pinned_records(&rows, requests, false);
        assert_eq!(
            turn_shape_multiset(&rows),
            vec![(0, expected_visible_osl() as i64); requests],
            "workers={workers}, mode={dispatch_mode:?}: a late response cannot issue a continuation past the request cap"
        );
    }
}

#[test]
fn fixed_schedule_workers_gt_1_thread_per_core_data_matches_single_thread() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 10;
    let phase = || -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "fixed_schedule",
            "name": "profiling",
            "exclude_from_results": false,
        }))
        .unwrap()
    };

    let baseline = run_and_read_records(
        &registry,
        &mock,
        1,
        build_mooncake_dataset(&registry, entries),
        phase(),
    );
    let threaded = run_and_read_records(
        &registry,
        &mock,
        4,
        build_mooncake_dataset(&registry, entries),
        phase(),
    );

    assert_eq!(
        baseline.len(),
        entries,
        "fixed_schedule dispatches one first turn per conversation"
    );
    assert_pinned_records(&baseline, entries, true);
    assert_pinned_records(&threaded, entries, true);
    assert_eq!(
        sorted_data_keys(&baseline),
        sorted_data_keys(&threaded),
        "ThreadPerCore fixed_schedule workers>1 must be DATA-identical to the baseline"
    );
}

/// Centralized keeps the authored cohort at every transport width. Each
/// admitted session drains its planned turns, independent of whether an overdue
/// replacement pump beats an initial timer to the session cap.
#[test]
fn centralized_user_centric_workers_gt_1_matches_the_single_issuer() {
    assert_user_centric_session_shapes(aiperf_core::config::model::DispatchMode::Centralized);
}

/// `Centralized`-mode twin of
/// `fixed_schedule_workers_gt_1_thread_per_core_data_matches_single_thread`.
#[test]
fn fixed_schedule_workers_gt_1_centralized_data_matches_single_thread() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 10;
    let phase = || -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "fixed_schedule",
            "name": "profiling",
            "exclude_from_results": false,
        }))
        .unwrap()
    };

    let baseline = run_dispatch_records(
        &registry,
        &mock,
        1,
        build_mooncake_dataset(&registry, entries),
        phase(),
        aiperf_core::config::model::DispatchMode::Independent,
    );
    let global = run_dispatch_records(
        &registry,
        &mock,
        4,
        build_mooncake_dataset(&registry, entries),
        phase(),
        aiperf_core::config::model::DispatchMode::Centralized,
    );

    assert_eq!(
        baseline.len(),
        entries,
        "fixed_schedule dispatches one first turn per conversation"
    );
    assert_pinned_records(&baseline, entries, true);
    assert_pinned_records(&global, entries, true);
    assert_eq!(
        sorted_data_keys(&baseline),
        sorted_data_keys(&global),
        "Centralized fixed_schedule workers>1 must be DATA-identical to the baseline"
    );
}

/// A second mock, distinct from `FixedMock`, whose per-request TTFT
/// alternates between a short and a long delay (round-robin over
/// arrival order) so that completion times across concurrently
/// in-flight requests are deliberately UNEVEN — unlike `FixedMock`,
/// where every request takes the same fixed time and so every worker
/// thread's local admission slots free up in lockstep.
///
/// Uneven completion times are the condition under which `Independent`
/// mode's static `1/workers` partition of the concurrency budget is
/// most visibly wrong: a thread stuck behind a slow request cannot
/// borrow spare capacity from a thread whose fast requests already
/// completed, so the true, wire-observed aggregate concurrency drifts
/// away from what one full-cap pool (`Centralized`) would allow.
struct VariableLatencyMock {
    base_url: String,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
    #[allow(dead_code)]
    current: Arc<std::sync::atomic::AtomicUsize>,
    peak: Arc<std::sync::atomic::AtomicUsize>,
}

impl VariableLatencyMock {
    fn spawn() -> Self {
        let listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let current = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let arrival = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let thread = std::thread::Builder::new()
            .name("variable-latency-mock".into())
            .spawn({
                let current = current.clone();
                let peak = peak.clone();
                move || {
                    let runtime = tokio::runtime::Builder::new_multi_thread()
                        .worker_threads(2)
                        .enable_all()
                        .build()
                        .unwrap();
                    runtime.block_on(async move {
                        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                        let mut shutdown_rx = shutdown_rx;
                        loop {
                            tokio::select! {
                                _ = &mut shutdown_rx => break,
                                accepted = listener.accept() => {
                                    let Ok((stream, _)) = accepted else { continue };
                                    let current = current.clone();
                                    let peak = peak.clone();
                                    let arrival = arrival.clone();
                                    tokio::spawn(async move {
                                        let service = service_fn(move |request| {
                                            serve_variable_sse(
                                                request,
                                                current.clone(),
                                                peak.clone(),
                                                arrival.clone(),
                                            )
                                        });
                                        let _ = hyper::server::conn::http1::Builder::new()
                                            .serve_connection(TokioIo::new(stream), service)
                                            .await;
                                    });
                                }
                            }
                        }
                    });
                }
            })
            .unwrap();
        Self {
            base_url,
            shutdown: Some(shutdown_tx),
            thread: Some(thread),
            current,
            peak,
        }
    }

    fn peak_concurrent(&self) -> usize {
        self.peak.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl Drop for VariableLatencyMock {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

async fn serve_variable_sse(
    _request: Request<hyper::body::Incoming>,
    current: Arc<std::sync::atomic::AtomicUsize>,
    peak: Arc<std::sync::atomic::AtomicUsize>,
    arrival: Arc<std::sync::atomic::AtomicUsize>,
) -> Result<
    HttpResponse<StreamBody<impl stream::Stream<Item = Result<Frame<Bytes>, Infallible>>>>,
    Infallible,
> {
    // Every third arrival is a "slow" request (long TTFT + long ITL);
    // the rest are "fast". This uneven mix, combined with `Independent`'s
    // static round-robin request-to-thread assignment, concentrates
    // slow requests unevenly across worker threads.
    let index = arrival.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let slow = index.is_multiple_of(3);
    let (ttft_ms, itl_ms) = if slow { (60, 10) } else { (4, 1) };
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Frame<Bytes>, Infallible>>();
    tokio::spawn(async move {
        let now = current.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        peak.fetch_max(now, std::sync::atomic::Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(ttft_ms)).await;
        for index in 0..FIXED_OSL {
            if index > 0 {
                tokio::time::sleep(Duration::from_millis(itl_ms)).await;
            }
            let chunk = json!({
                "id": "chatcmpl-variable",
                "object": "chat.completion.chunk",
                "model": "mock-model",
                "choices": [{
                    "index": 0,
                    "delta": {"content": "x"},
                    "finish_reason": Value::Null,
                }],
            });
            let frame = format!("data: {chunk}\n\n");
            if tx.send(Ok(Frame::data(Bytes::from(frame)))).is_err() {
                current.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                return;
            }
        }
        let usage = json!({
            "id": "chatcmpl-variable",
            "object": "chat.completion.chunk",
            "model": "mock-model",
            "choices": [],
            "usage": {
                "prompt_tokens": FIXED_ISL,
                "completion_tokens": FIXED_OSL,
                "total_tokens": FIXED_ISL + FIXED_OSL as u64,
            },
        });
        let _ = tx.send(Ok(Frame::data(Bytes::from(format!("data: {usage}\n\n")))));
        let _ = tx.send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
        current.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    });
    let body = StreamBody::new(tokio_stream::wrappers::UnboundedReceiverStream::new(rx));
    Ok(HttpResponse::builder()
        .status(200)
        .header("content-type", "text/event-stream")
        .body(body)
        .unwrap())
}

/// The admission-parity guard: proves `Independent` and
/// `Centralized` modes both hold the authored aggregate concurrency cap
/// under deliberately uneven per-request completion times, where a
/// naive per-thread admission floor would be most likely to
/// over-subscribe (a slow request stalls one thread's local slot while
/// other threads keep issuing from their own local floor-to-1 slots).
///
/// If `Independent` mode's `admitting_workers` participating-thread
/// clamp (`sharded_scheduled.rs`) were ever broken — e.g. reverted to
/// spawning every authored worker thread regardless of how many the
/// cap can genuinely support — this test would fail on the
/// `sharded_peak <= 3` assertion. If `Centralized` mode's single issuer
/// ever admitted past its full-cap pool, it would fail on
/// `global_peak <= 3`.
#[test]
fn independent_and_centralized_both_hold_cap_under_uneven_completion_times() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let entries = 24;
    let requests = 24u64;
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": requests,
        "concurrency": 3,
    }))
    .unwrap();

    let run = |mock: &VariableLatencyMock,
               dispatch_mode: aiperf_core::config::model::DispatchMode| {
        let artifact_dir = tempfile::tempdir().unwrap();
        let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
        let factories = native_execution_factories();
        let spec = plan_with_dispatch(
            &mock.base_url,
            artifact_dir.path(),
            4,
            build_dataset(&registry, entries, 1),
            phase.clone(),
            dispatch_mode,
        );
        let report = execute_test_plan(spec, request_executor, &factories, &registry)
            .expect("native run must complete");
        assert!(
            report_error_count(&report) == 0,
            "expected zero profiling errors, report: {report:?}"
        );
    };

    let sharded_mock = VariableLatencyMock::spawn();
    run(
        &sharded_mock,
        aiperf_core::config::model::DispatchMode::Independent,
    );
    let sharded_peak = sharded_mock.peak_concurrent();

    let global_mock = VariableLatencyMock::spawn();
    run(
        &global_mock,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    let global_peak = global_mock.peak_concurrent();

    assert!(
        sharded_peak <= 3,
        "Independent mode must hold the authored aggregate concurrency cap of \
         3 even under uneven per-request completion times (a slow \
         request stalls one thread's local slot while other threads \
         keep issuing from their own local slots); observed peak \
         {sharded_peak}"
    );
    assert!(
        global_peak <= 3,
        "Centralized mode's single issuer must never exceed the \
         authored aggregate cap of 3, even under uneven per-request \
         completion times; observed peak {global_peak}"
    );
}

use aiperf_engine::phase::execute::plan::{
    StaticAccuracyEvaluatorFactory, StaticAccuracyEvaluatorProcessSpec,
};
use aiperf_results::accuracy::{
    AccuracyEvaluator, EvaluatorDatasetIdentity, EvaluatorGenerationConfig, EvaluatorGrade,
    EvaluatorGradeBatch, EvaluatorGradeItem, EvaluatorIdentity, EvaluatorLoadConfig,
    EvaluatorLoadResult, EvaluatorMessage, EvaluatorProblem, EvaluatorProblemPage,
    EvaluatorWorkerError, ProblemId,
};
use async_trait::async_trait;

const ACCURACY_PROBLEMS: usize = 4;

fn accuracy_identity() -> EvaluatorIdentity {
    EvaluatorIdentity {
        protocol: 1,
        worker_version: "fixture-worker".into(),
        python_version: "3.fixture".into(),
        python_executable: "/fixture/python".into(),
        packages: std::collections::BTreeMap::from([(
            "lighteval".to_string(),
            Some("fixture".to_string()),
        )]),
        worker_source_sha256: "fixture-source".into(),
        dependency_lock_sha256: Some("fixture-lock".into()),
        container_digest: Some("sha256:fixture".into()),
        capabilities: vec!["grade_batch".into()],
    }
}

fn accuracy_loaded() -> EvaluatorLoadResult {
    EvaluatorLoadResult {
        benchmark: "fixture-bench".into(),
        problem_count: ACCURACY_PROBLEMS,
        dataset: EvaluatorDatasetIdentity {
            provider: "fixture".into(),
            benchmark: None,
            repository: Some("fixture/repo".into()),
            subset: Some("default".into()),
            revision: Some("fixture-revision".into()),
            evaluation_splits: vec!["test".into()],
            task_version: Some(1),
        },
        grader: "fixture grader".into(),
    }
}

struct FixtureEvaluator {
    identity: EvaluatorIdentity,
    loaded: EvaluatorLoadResult,
    problems: Vec<EvaluatorProblem>,
    has_native_export: bool,
    native_export: Option<aiperf_results::accuracy::worker::NativeGradeExport>,
}

impl FixtureEvaluator {
    fn new(has_native_export: bool) -> Self {
        let problems = (0..ACCURACY_PROBLEMS)
            .map(|index| {
                let prompt = format!("fixture problem {index}");
                EvaluatorProblem {
                    problem_id: ProblemId::new(format!("prob-{index}")).unwrap(),
                    task: "demo".into(),
                    prompt: prompt.clone(),
                    messages: vec![EvaluatorMessage {
                        role: "user".into(),
                        content: Value::String(prompt),
                    }],
                    generation: EvaluatorGenerationConfig {
                        max_tokens: 16,
                        temperature: Some(0.0),
                        top_p: Some(1.0),
                        stop: Vec::new(),
                    },
                }
            })
            .collect();
        Self {
            identity: accuracy_identity(),
            loaded: accuracy_loaded(),
            problems,
            has_native_export,
            native_export: None,
        }
    }
}

fn fixture_is_correct(problem_id: &str) -> bool {
    problem_id
        .rsplit('-')
        .next()
        .and_then(|n| n.parse::<usize>().ok())
        .map(|n| n % 2 == 0)
        .unwrap_or(false)
}

#[async_trait(?Send)]
impl AccuracyEvaluator for FixtureEvaluator {
    fn identity(&self) -> &EvaluatorIdentity {
        &self.identity
    }

    async fn load(
        &mut self,
        _benchmark: &str,
        _config: &EvaluatorLoadConfig,
    ) -> Result<EvaluatorLoadResult, EvaluatorWorkerError> {
        Ok(self.loaded.clone())
    }

    async fn next_problems(
        &mut self,
        offset: usize,
        limit: usize,
    ) -> Result<EvaluatorProblemPage, EvaluatorWorkerError> {
        let end = offset.saturating_add(limit).min(self.problems.len());
        Ok(EvaluatorProblemPage {
            items: self.problems[offset..end].to_vec(),
            next_offset: end,
            done: end == self.problems.len(),
        })
    }

    async fn grade_batch(
        &mut self,
        items: &[EvaluatorGradeItem],
    ) -> Result<EvaluatorGradeBatch, EvaluatorWorkerError> {
        let batch = EvaluatorGradeBatch {
            items: items
                .iter()
                .map(|item| {
                    let correct = fixture_is_correct(item.problem_id.as_str());
                    EvaluatorGrade {
                        problem_id: item.problem_id.clone(),
                        task: "demo".into(),
                        correct,
                        unparsed: false,
                        confidence: if correct { 1.0 } else { 0.0 },
                        reasoning: "fixture grade".into(),
                        extracted_answer: Some(item.response.clone()),
                    }
                })
                .collect(),
            raised: Vec::new(),
        };
        if self.has_native_export {
            self.native_export = Some(aiperf_results::accuracy::worker::NativeGradeExport {
                grader_name: "fixture",
                items: batch
                    .items
                    .iter()
                    .map(|grade| {
                        let mut result = aiperf_results::accuracy::grading_result(grade.clone());
                        result.ground_truth = Some("fixture expected".into());
                        aiperf_results::accuracy::worker::NativeGradeExportItem {
                            problem_id: grade.problem_id.clone(),
                            task: grade.task.clone(),
                            result,
                            grader_elapsed_ms: None,
                        }
                    })
                    .collect(),
            });
        }
        Ok(batch)
    }

    fn supports_native_grade_export(&self) -> bool {
        self.has_native_export
    }

    fn take_native_grade_export(
        &mut self,
    ) -> Option<aiperf_results::accuracy::worker::NativeGradeExport> {
        self.native_export.take()
    }

    fn grader_engine_report(
        &self,
    ) -> Option<aiperf_core::model::report::report_output::GraderEngineReportInfo> {
        self.has_native_export.then(|| {
            aiperf_core::model::report::report_output::GraderEngineReportInfo {
                engine: "native".into(),
                python_pool: None,
                native: Some(
                    aiperf_core::model::report::report_output::NativeEngineIdentityInfo {
                        crate_version: "fixture".into(),
                        disclosure:
                            aiperf_core::model::report::report_output::NATIVE_ENGINE_DISCLOSURE
                                .into(),
                    },
                ),
                grader_routes: Default::default(),
            }
        })
    }

    async fn shutdown(&mut self) -> Result<(), EvaluatorWorkerError> {
        Ok(())
    }
}

struct FixtureEvaluatorFactory {
    has_native_export: bool,
}

#[async_trait(?Send)]
impl StaticAccuracyEvaluatorFactory for FixtureEvaluatorFactory {
    async fn spawn(
        &self,
        _process: &StaticAccuracyEvaluatorProcessSpec,
    ) -> anyhow::Result<Box<dyn AccuracyEvaluator>> {
        Ok(Box::new(FixtureEvaluator::new(self.has_native_export)))
    }
}

fn accuracy_plan(
    base_url: &str,
    artifact_dir: &Path,
    workers: usize,
    requests: u64,
) -> NativeWorkloadPlan {
    accuracy_plan_with_export(base_url, artifact_dir, workers, requests, false)
}

fn accuracy_plan_with_export(
    base_url: &str,
    artifact_dir: &Path,
    workers: usize,
    requests: u64,
    has_native_export: bool,
) -> NativeWorkloadPlan {
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": requests,
        "concurrency": 4,
    }))
    .unwrap();
    aiperf_engine::runtime::execute::plan_inputs_for_probe::NativeWorkloadPlanParts {
        export: Default::default(),
        benchmark_id: "characterization-accuracy".into(),
        random_seed: Some(7),
        planned_replay_traces: std::collections::BTreeSet::new(),
        workers,
        artifact_dir: artifact_dir.to_path_buf(),
        models: models(),
        endpoint: CanonicalEndpointPlan::Prepared(endpoint_profile(base_url)),
        dataset: NativeDatasetPlan::StaticAccuracy(
            aiperf_engine::runtime::execute::plan_inputs_for_probe::NativeStaticAccuracyPlanParts {
                benchmark: "fixture-bench".into(),
                tasks: None,
                n_shots: None,
                enable_cot: None,
                grader: None,
                system_prompt: None,
                verbose: false,
                process: StaticAccuracyEvaluatorProcessSpec {
                    python_executable: "/usr/bin/python3".into(),
                    worker_module: "fixture".into(),
                    grader_engine: Some(aiperf_core::model::metrics::GraderEngine::Python),
                    grader_pool_start:
                        aiperf_engine::capture::accuracy::native::GraderPoolStart::AtLoad,
                },
                evaluator_factory: Arc::new(FixtureEvaluatorFactory { has_native_export }),
                prepared: None,
            }
            .into_plan(),
        ),
        tokenizer: TokenizerSpec {
            name: "builtin".into(),
            apply_chat_template: false,
            server_url: None,
            per_model: Default::default(),
            identity: Default::default(),
            per_model_identity: Default::default(),
        },
        phases: vec![phase],
        authored_phase_indices: vec![Some(0)],
        metrics: MetricsSpec::default(),
        live_stats_interval: std::time::Duration::from_secs(30),
        artifacts: ArtifactSpec::default(),
        sidecars: CanonicalSidecarPlan::Prepared(Arc::new(empty_sidecars())),
        user_files: Vec::new(),
        failure_policy: None,
        ignore_trace_delays: false,
        transport: None,
        dispatch_mode: aiperf_core::config::model::DispatchMode::Independent,
        virtual_worker_width: None,
        scenario: None,
        requested_workers: workers,
        worker_reduction_reasons: Vec::new(),
        recorded_replay_provenance: None,
        live_sweeps: true,
    }
    .into_plan()
}

fn run_accuracy_tally(
    registry: &AIPerfRegistry,
    mock: &FixedMock,
    workers: usize,
    requests: u64,
) -> (usize, usize) {
    run_accuracy_tally_with_dispatch(
        registry,
        mock,
        workers,
        requests,
        aiperf_core::config::model::DispatchMode::Independent,
    )
}

fn run_accuracy_tally_with_dispatch(
    registry: &AIPerfRegistry,
    mock: &FixedMock,
    workers: usize,
    requests: u64,
    mode: aiperf_core::config::model::DispatchMode,
) -> (usize, usize) {
    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let mut spec = accuracy_plan(&mock.base_url, artifact_dir.path(), workers, requests);
    spec.dispatch_mode = mode;
    let report = execute_test_plan(spec, request_executor, &factories, registry)
        .expect("static-accuracy run must complete");
    let value = serde_json::to_value(&report).unwrap();
    let records = value
        .get("accuracy_records")
        .and_then(Value::as_array)
        .expect("report carries accuracy_records");
    let total = records.len();
    let identities: std::collections::BTreeSet<_> = records
        .iter()
        .map(|record| {
            assert_eq!(record["task"], "demo");
            record["correlation_id"].as_str().unwrap()
        })
        .collect();
    assert_eq!(
        identities.len(),
        total,
        "accuracy metadata must join once per request"
    );
    let correct = records
        .iter()
        .filter(|record| {
            record
                .pointer("/result/correct")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        })
        .count();
    (total, correct)
}

/// The subset of one profiling record's fields that a seeded, deterministic
/// fixture (fixed synthetic dataset + `FixedMock`'s constant per-chunk
/// delays + a seeded RNG) actually promises to reproduce byte-for-byte
/// across repeated runs.
///
/// This file's own module doc says why the OTHER fields cannot be part of
/// that promise: "Multi-worker execution uses real clocks because
/// `SimClock` advances only its own reactor" — `workers > 1` (and, per
/// [`execute_prepared_native_plan_uncommitted_with_runtime_factories`]'s
/// virtual-clock branch, even `workers == 1` unless the run is the
/// `dry_run` transport's own `SimClock`-driven graph path, which this
/// scheduled-dataset harness does not exercise) always drives real wall
/// time. `credit_issued_ns`/`request_start_ns`/`first_token_ns`/
/// `request_end_ns` and every metric computed from them
/// (`request_latency`, `inter_token_latency`, `inter_chunk_latency`,
/// `time_to_first_token`, `time_to_first_output_token`,
/// `time_to_second_token`, `http_req_waiting`,
/// `output_token_throughput_per_user`, `prefill_throughput_per_user`) are
/// therefore real scheduler-jitter-dependent floats — never byte-identical
/// run over run even with fixed `sleep()` durations on the mock side, as
/// verified empirically (dumped record shape shows sub-microsecond-precision
/// floats such as `25.757441` ms that vary between runs).
///
/// What IS byte-exact-reproducible under this deterministic fixture: the
/// dispatched turn identity (`conversation_id`, `turn_index`, `session_num`),
/// its outcome (`error`, `was_cancelled`, `benchmark_phase`), and every
/// data-derived metric that comes from the fixed synthetic dataset and the
/// mock's fixed `usage`/token counts rather than from wall time (ISL, OSL,
/// output token count, usage fields, and the OSL-mismatch/usage-diff
/// percentages, which are ratios of those same fixed counts). Canonicalizing
/// to just this subset and sorting by turn identity turns "assert the two
/// record sets are equal" into a genuine, false-negative-resistant
/// byte-exact comparison (`serde_json` equality on the canonical `Value`,
/// not a length or summary-statistic check) instead of a vacuous one.
fn canonical_deterministic_view(rows: &[Value]) -> Vec<Value> {
    const METRIC_ALLOWLIST: &[&str] = &[
        "input_sequence_length",
        "output_sequence_length",
        "output_token_count",
        "usage_completion_tokens",
        "usage_completion_tokens_diff_pct",
        "usage_prompt_tokens",
        "usage_prompt_tokens_diff_pct",
        "usage_total_tokens",
        "osl_mismatch_diff_pct",
    ];
    let mut canonical: Vec<Value> = rows
        .iter()
        .map(|row| {
            let metadata = row.get("metadata").cloned().unwrap_or(Value::Null);
            let metrics = row.get("metrics").and_then(Value::as_object);
            let canonical_metrics: serde_json::Map<String, Value> = METRIC_ALLOWLIST
                .iter()
                .filter_map(|tag| {
                    metrics
                        .and_then(|m| m.get(*tag))
                        .map(|value| (tag.to_string(), value.clone()))
                })
                .collect();
            json!({
                "conversation_id": metadata.get("conversation_id"),
                "turn_index": metadata.get("turn_index"),
                "session_num": metadata.get("session_num"),
                "benchmark_phase": metadata.get("benchmark_phase"),
                "was_cancelled": metadata.get("was_cancelled"),
                "error": row.get("error"),
                "metrics": canonical_metrics,
            })
        })
        .collect();
    canonical.sort_by(|a, b| {
        let key = |v: &Value| {
            (
                v.get("conversation_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                v.get("turn_index").and_then(Value::as_i64).unwrap_or(0),
            )
        };
        key(a).cmp(&key(b))
    });
    canonical
}

/// Serializes [`canonical_deterministic_view`]'s output to a single
/// canonical JSON string so two record sets can be compared with a single
/// `assert_eq!` on `String` — a genuine byte-exact comparison over the
/// deterministic subset, not a length or summary-statistic check.
fn canonical_deterministic_bytes(rows: &[Value]) -> String {
    serde_json::to_string(&canonical_deterministic_view(rows)).unwrap()
}

/// Proves `DispatchMode::Independent` is deterministic: running the SAME
/// `concurrency`-phase, `workers = 4`, seeded-RNG fixture three times
/// produces byte-identical canonical record output every time (see
/// [`canonical_deterministic_view`] for exactly what "byte-identical"
/// covers and why, given this file's real-clock, `workers > 1`
/// architecture, timestamp-derived fields are excluded from that promise).
///
/// This also establishes the pattern
/// [`dispatch_mode_is_byte_exact_equivalent_at_workers_eq_1`] reuses for
/// `Centralized`/`Independent` cross-mode agreement.
#[test]
fn independent_dispatch_is_byte_exact_deterministic_across_repeated_sim_runs() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 16;
    let requests = 16u64;
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": requests,
        "concurrency": 4,
    }))
    .unwrap();

    let run = || {
        let rows = run_dispatch_records(
            &registry,
            &mock,
            4,
            build_dataset(&registry, entries, 1),
            phase.clone(),
            aiperf_core::config::model::DispatchMode::Independent,
        );
        assert_eq!(
            rows.len(),
            requests as usize,
            "every dispatched request must produce exactly one record"
        );
        canonical_deterministic_bytes(&rows)
    };

    let first = run();
    let second = run();
    let third = run();

    assert_eq!(
        first, second,
        "Independent dispatch's canonical record output must be byte-identical \
         across repeated runs of the identical seeded fixture (run 1 vs 2)"
    );
    assert_eq!(
        second, third,
        "Independent dispatch's canonical record output must be byte-identical \
         across repeated runs of the identical seeded fixture (run 2 vs 3)"
    );
}

/// Cross-mode agreement where static partitioning provably cannot matter:
/// at `workers = 1`, `thread_id = 0`, `slice_phase_for_thread`'s
/// `owned_positions(value, 0, 1)` returns `value` unchanged for the
/// `Independent` per-thread-floor branch, and `Centralized` leaves the phase's
/// concurrency/rate fields at their worker-group-local, i.e. already-unsliced,
/// value — see `sharded_scheduled::slice_phase_for_thread` and
/// `sharded_scheduled::owned_positions`. There is exactly one worker
/// thread to own the full budget either way, so the two dispatch modes
/// resolve to the SAME sliced phase and the SAME single-loop coordinator
/// path (the repository's documented execution model: "`workers == 1` uses
/// one co-located worker sink on the coordinator's current-thread runtime
/// and `LocalSet`"). This is the
/// general shape of "every case NOT affected by static partitioning must
/// produce identical output between modes", verified against the actual
/// partitioning math rather than assumed from intuition.
///
/// The two dispatch modes are therefore asserted byte-identical over the
/// same canonical view [`independent_dispatch_is_byte_exact_deterministic_across_repeated_sim_runs`]
/// uses.
#[test]
fn dispatch_mode_is_byte_exact_equivalent_at_workers_eq_1() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 16;
    let requests = 16u64;
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": requests,
        "concurrency": 4,
    }))
    .unwrap();

    let sharded = run_dispatch_records(
        &registry,
        &mock,
        1,
        build_dataset(&registry, entries, 1),
        phase.clone(),
        aiperf_core::config::model::DispatchMode::Independent,
    );
    assert_eq!(sharded.len(), requests as usize);

    let global = run_dispatch_records(
        &registry,
        &mock,
        1,
        build_dataset(&registry, entries, 1),
        phase,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    assert_eq!(global.len(), requests as usize);

    assert_eq!(
        canonical_deterministic_bytes(&sharded),
        canonical_deterministic_bytes(&global),
        "at workers=1, static partitioning cannot differ between Independent and \
         Centralized (owned_positions(value, 0, 1) == value), so \
         the two dispatch modes must produce byte-identical canonical output"
    );
}

/// A record's `metadata.worker_id`, and the `rust-{n}` suffix parsed out of it.
fn worker_id(row: &Value) -> &str {
    row.get("metadata")
        .and_then(|metadata| metadata.get("worker_id"))
        .and_then(Value::as_str)
        .expect("every record carries metadata.worker_id")
}

/// A record's exported global dispatch ordinal.
fn dispatch_index(row: &Value) -> u64 {
    row.get("metadata")
        .and_then(|metadata| metadata.get("global_dispatch_index"))
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("every dispatched record carries a global ordinal: {row}"))
}

/// Every per-record row must name the worker thread that actually executed it,
/// and carry its dense global dispatch ordinal.
///
/// `Independent` gives each worker thread a co-located sink, so nothing on
/// that path reaches the cross-thread hop worker loop that stamps `worker_id`.
/// Without this field a multi-thread run would report a single worker id.
///
/// The ordinal is the load-bearing half: it is the only field that recovers
/// global issuance order from an `Independent` run, whose `W` threads each
/// stamp their own wall-clock `credit_issued_ns` with nothing ordering those
/// relative to each other. Asserting the ordinals are exactly `0..N` is what
/// makes sorting by them meaningful — and it pins the two fields against each
/// other, since a worker's ordinals are exactly its own residue class.
#[test]
fn independent_records_name_their_executing_worker_and_carry_dense_dispatch_ordinals() {
    const WORKERS: usize = 4;
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requests = 24u64;
    let records = run_dispatch_records(
        &registry,
        &mock,
        WORKERS,
        build_dataset(&registry, requests as usize, 1),
        serde_json::from_value(json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "concurrency": 4,
        }))
        .unwrap(),
        aiperf_core::config::model::DispatchMode::Independent,
    );
    assert_eq!(records.len(), requests as usize);

    let ids: std::collections::BTreeSet<&str> = records.iter().map(worker_id).collect();
    assert!(
        ids.len() > 1,
        "a {WORKERS}-thread Independent run must report more than one executing \
         worker; reporting a single id means the field names a constant rather \
         than the thread that ran each request. Saw: {ids:?}"
    );
    for id in &ids {
        let index: usize = id
            .strip_prefix("rust-")
            .and_then(|suffix| suffix.parse().ok())
            .unwrap_or_else(|| panic!("worker_id must be spelled rust-{{n}}, got {id}"));
        assert!(
            index < WORKERS,
            "worker_id {id} names index {index}, outside the run's 0..{WORKERS} \
             worker grid"
        );
    }

    // Dense and unique over 0..N: the property the shard merge already relies
    // on, and what makes an ordinal sort equal the global issuance order. This
    // single-phase run has a zero phase base, so the range is zero-based.
    let ordinals: std::collections::BTreeSet<u64> = records.iter().map(dispatch_index).collect();
    assert_eq!(
        ordinals,
        (0..requests).collect::<std::collections::BTreeSet<u64>>(),
        "the exported global dispatch ordinals must be exactly 0..{requests} — \
         dense, unique, no gaps — across every shard"
    );

    // The two fields must agree: a shard draws the residue class of its own
    // two-level partition index, so `ordinal % workers` is its worker index.
    for row in &records {
        let id = worker_id(row);
        let expected = format!("rust-{}", dispatch_index(row) % WORKERS as u64);
        assert_eq!(
            id,
            expected,
            "worker {id} reported ordinal {} — every shard issues exactly its \
             own residue class modulo the worker count",
            dispatch_index(row)
        );
    }
}

/// Count actual owned threads and completed joins without OS thread-name probes.
#[test]
fn centralized_processor_thread_inventory_and_production_join_order() {
    use aiperf_engine::kernel::thread_inventory::{ThreadEvent, ThreadInventory, ThreadRole};

    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    for workers in [1, 2, 32] {
        let artifact_dir = tempfile::tempdir().unwrap();
        let phase = serde_json::from_value(json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": 64,
            "concurrency": 32,
        }))
        .unwrap();
        let spec = plan_with_dispatch(
            &mock.base_url,
            artifact_dir.path(),
            workers,
            build_dataset(&registry, 64, 1),
            phase,
            aiperf_core::config::model::DispatchMode::Centralized,
        );
        let inventory = ThreadInventory::default();
        let report = inventory
            .observe(|| {
                execute_test_plan(
                    spec,
                    Arc::new(HttpExecutionFactory),
                    &native_execution_factories(),
                    &registry,
                )
            })
            .unwrap();
        assert_eq!(report_error_count(&report), 0);
        let events = inventory.events();
        let starts = |role| {
            events
                .iter()
                .filter_map(|event| match event {
                    ThreadEvent::Started(actual, id) if *actual == role => Some(*id),
                    _ => None,
                })
                .collect::<std::collections::HashSet<_>>()
        };
        let execution = starts(ThreadRole::Execution);
        let processors = starts(ThreadRole::RecordProcessor);
        let width = if workers == 1 { 0 } else { workers };
        assert_eq!(execution.len(), width, "{events:?}");
        assert_eq!(processors.len(), width, "{events:?}");
        let joined = events
            .iter()
            .filter_map(|event| match event {
                ThreadEvent::Joined(id) => Some(*id),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(joined.len(), width * 2, "{events:?}");
        assert_eq!(
            joined
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            joined.len()
        );
        assert!(
            joined[..width].iter().all(|id| execution.contains(id)),
            "{events:?}"
        );
        assert!(
            joined[width..].iter().all(|id| processors.contains(id)),
            "{events:?}"
        );
    }
}

/// Exercise the real supervisor error path, not a standalone cleanup guard.
/// The artifact TempDir is deliberately still alive at every filesystem assertion.
#[test]
fn centralized_processor_write_failure_cleans_native_shards_after_joins() {
    use aiperf_engine::capture::execute::capture_service::processors::with_record_processor_write_failure;
    use aiperf_engine::kernel::thread_inventory::{ThreadEvent, ThreadInventory, ThreadRole};

    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(centralized_processor_write_failure_cleans_native_shards_after_joins)
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", Some("1"))],
    ) {
        return;
    }
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let artifacts = tempfile::tempdir().unwrap();
    let unrelated = artifacts.path().join(".shard-99");
    std::fs::create_dir(&unrelated).unwrap();
    std::fs::write(unrelated.join("keep"), b"unrelated").unwrap();
    let phase = serde_json::from_value(json!({
        "type": "concurrency", "name": "profiling", "exclude_from_results": false,
        "requests": 8, "concurrency": 2,
    }))
    .unwrap();
    let spec = plan_with_dispatch(
        &mock.base_url,
        artifacts.path(),
        2,
        build_dataset(&registry, 8, 1),
        phase,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    let inventory = ThreadInventory::default();
    let error = inventory
        .observe(|| {
            with_record_processor_write_failure(|| {
                execute_test_plan(
                    spec,
                    Arc::new(HttpExecutionFactory),
                    &native_execution_factories(),
                    &registry,
                )
            })
        })
        .unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("injected") && message.contains("write"),
        "{message}"
    );
    let events = inventory.events();
    for role in [ThreadRole::Execution, ThreadRole::RecordProcessor] {
        let started = events
            .iter()
            .filter_map(|event| match event {
                ThreadEvent::Started(actual, id) if *actual == role => Some(*id),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(started.len(), 2, "{events:?}");
        for id in started {
            assert!(events.contains(&ThreadEvent::Joined(id)), "{events:?}");
        }
    }
    for id in 0..2 {
        assert!(
            !artifacts.path().join(format!(".shard-{id}")).exists(),
            "failed native shard {id} leaked before TempDir drop"
        );
    }
    assert_eq!(std::fs::read(unrelated.join("keep")).unwrap(), b"unrelated");
    assert!(
        !artifacts.path().join("profile_export.jsonl").exists(),
        "failed shards must not be concatenated as complete output"
    );
}

#[test]
fn centralized_shard_admission_rollback_preserves_existing_directory() {
    use aiperf_engine::kernel::thread_inventory::{ThreadEvent, ThreadInventory};

    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(centralized_shard_admission_rollback_preserves_existing_directory)
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", Some("1"))],
    ) {
        return;
    }
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let artifacts = tempfile::tempdir().unwrap();
    let existing = artifacts.path().join(".shard-1");
    std::fs::create_dir(&existing).unwrap();
    std::fs::write(existing.join("keep"), b"prior owner").unwrap();
    let phase = serde_json::from_value(json!({
        "type": "concurrency", "name": "profiling", "exclude_from_results": false,
        "requests": 8, "concurrency": 2,
    }))
    .unwrap();
    let spec = plan_with_dispatch(
        &mock.base_url,
        artifacts.path(),
        2,
        build_dataset(&registry, 8, 1),
        phase,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    let inventory = ThreadInventory::default();
    let error = inventory
        .observe(|| {
            execute_test_plan(
                spec,
                Arc::new(HttpExecutionFactory),
                &native_execution_factories(),
                &registry,
            )
        })
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("reserving per-shard artifact directory 1"),
        "{error:#}"
    );
    let events = inventory.events();
    let started = events
        .iter()
        .filter_map(|event| match event {
            ThreadEvent::Started(_, id) => Some(*id),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(started.len(), 2, "{events:?}");
    for id in started {
        assert!(events.contains(&ThreadEvent::Joined(id)), "{events:?}");
    }
    assert!(!artifacts.path().join(".shard-0").exists());
    assert_eq!(
        std::fs::read(existing.join("keep")).unwrap(),
        b"prior owner"
    );
}

#[test]
fn centralized_virtual_run_spawns_no_execution_or_record_processor_threads() {
    use aiperf_engine::kernel::thread_inventory::ThreadInventory;
    use aiperf_engine::request::transport::dry_run::{
        DryRunTransportConfigV2, dry_run_native_execution_for_probe,
    };

    let registry = AIPerfRegistry::builtin().unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let phase = serde_json::from_value(json!({
        "type": "concurrency", "name": "profiling", "exclude_from_results": false,
        "requests": 8, "concurrency": 4,
    }))
    .unwrap();
    let mut spec = plan_parts_with_dispatch(
        "http://127.0.0.1:9",
        artifacts.path(),
        32,
        build_dataset(&registry, 8, 1),
        phase,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    let config: DryRunTransportConfigV2 = serde_json::from_value(json!({
        "clock": "sim", "ttft_ms": 1.0, "itl_ms": 1.0,
        "ttft_jitter_cv": 0.0, "itl_jitter_cv": 0.0,
    }))
    .unwrap();
    let transport = dry_run_native_execution_for_probe(&config).unwrap();
    let executor = transport.executor_factory();
    spec.transport = Some(transport);
    let inventory = ThreadInventory::default();
    let report = inventory
        .observe(|| {
            execute_test_plan(
                spec.into_plan(),
                executor,
                &native_execution_factories(),
                &registry,
            )
        })
        .unwrap();
    assert_eq!(report_error_count(&report), 0);
    assert_eq!(read_records(artifacts.path()).len(), 8);
    assert!(inventory.events().is_empty(), "{:?}", inventory.events());
}

/// Centralized processor-owned artifacts retain executing worker identity and
/// global ordinals. Placement identity is independent of dataset residue classes.
#[test]
fn centralized_names_its_executing_worker_under_exact_fold() {
    centralized_processor_artifact_identity(false);
}

#[test]
fn centralized_names_its_executing_worker_under_retained_capture() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(centralized_names_its_executing_worker_under_retained_capture)
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", Some("0"))],
    ) {
        return;
    }
    assert!(!aiperf_engine::phase::execute::plan::exact_fold_enabled_by_env());
    centralized_processor_artifact_identity(false);
}

#[test]
fn centralized_names_its_executing_worker_under_sketch_capture() {
    centralized_processor_artifact_identity(true);
}

fn centralized_processor_artifact_identity(sketch: bool) {
    const WORKERS: usize = 4;
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requests = 24u64;
    let phase = || -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "concurrency": 4,
        }))
        .unwrap()
    };

    let mode = aiperf_core::config::model::DispatchMode::Centralized;
    let artifact_dir = tempfile::tempdir().unwrap();
    let mut spec = plan_with_dispatch(
        &mock.base_url,
        artifact_dir.path(),
        WORKERS,
        build_dataset(&registry, requests as usize, 1),
        phase(),
        mode,
    );
    spec.metrics.sketch = sketch;
    if sketch {
        // Sketch deliberately prohibits per-record artifacts; prove the aggregate
        // processor merge without weakening that accepted output contract.
        spec.artifacts = ArtifactSpec::default();
    }
    let report = execute_test_plan(
        spec,
        Arc::new(HttpExecutionFactory),
        &native_execution_factories(),
        &registry,
    )
    .expect("centralized processor capture must complete");
    assert_eq!(report_error_count(&report), 0);
    let value = serde_json::to_value(&report).unwrap();
    assert_eq!(
        value["metrics"]["request_count"]["series"][0]["stats"]["total"].as_f64(),
        Some(requests as f64)
    );
    if sketch {
        assert!(!artifact_dir.path().join("profile_export.jsonl").exists());
        return;
    }
    let records = read_records(artifact_dir.path());
    assert_eq!(records.len(), requests as usize);

    let ids: std::collections::BTreeSet<&str> = records.iter().map(worker_id).collect();
    assert!(
        ids.len() > 1,
        "{mode:?} must report the worker each request was placed on; a single \
         id means the fold path never attributed it. Saw: {ids:?}"
    );
    for id in &ids {
        let index: usize = id
            .strip_prefix("rust-")
            .and_then(|suffix| suffix.parse().ok())
            .unwrap_or_else(|| panic!("{mode:?} must spell worker_id as rust-{{n}}, got {id}"));
        assert!(
            index < WORKERS,
            "{mode:?} reported worker_id {id}, outside the 0..{WORKERS} grid"
        );
    }

    let ordinals: std::collections::BTreeSet<u64> = records.iter().map(dispatch_index).collect();
    assert_eq!(
        ordinals,
        (0..requests).collect::<std::collections::BTreeSet<u64>>(),
        "{mode:?} must carry dense unique dispatch ordinals 0..{requests}"
    );
}

#[test]
fn centralized_processors_publish_selected_text_once_in_session_order() {
    centralized_artifact_width_parity(false);
}

#[test]
fn centralized_processors_preserve_native_output_payloads_including_warmup() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let mut baseline = None;
    for workers in [1, 2, 4] {
        let artifact_dir = tempfile::tempdir().unwrap();
        let phase = |name, excluded, requests| {
            serde_json::from_value(json!({
                "type": "concurrency",
                "name": name,
                "exclude_from_results": excluded,
                "requests": requests,
                "concurrency": 4,
            }))
            .unwrap()
        };
        let mut spec = plan_with_dispatch(
            &mock.base_url,
            artifact_dir.path(),
            workers,
            build_dataset(&registry, 16, 1),
            phase("warmup", true, 4),
            aiperf_core::config::model::DispatchMode::Centralized,
        );
        spec.phases.push(phase("profiling", false, 12));
        spec.authored_phase_indices.push(Some(1));
        spec.artifacts.outputs_path = Some("outputs.json".into());
        let report = execute_test_plan(
            spec,
            Arc::new(HttpExecutionFactory),
            &native_execution_factories(),
            &registry,
        )
        .expect("native output processors must drain and publish");
        assert_eq!(report_error_count(&report), 0);
        let document: Value = serde_json::from_slice(
            &std::fs::read(artifact_dir.path().join("outputs.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(document["schema_version"], "1.1");
        let mut payloads = Vec::new();
        for (key, count) in [("data", 12), ("warmup", 4)] {
            let rows = document[key].as_array().unwrap();
            assert_eq!(rows.len(), count);
            for row in rows {
                assert_eq!(row["response_text"], "x".repeat(FIXED_OSL));
                payloads.push(json!({
                    "phase": key,
                    "session_num": row["session_num"],
                    "turn_index": row["turn_index"],
                    "response_text": row["response_text"],
                    "reasoning_text": row["reasoning_text"],
                    "output_token_ids": row["output_token_ids"],
                }));
            }
        }
        payloads.sort_by_key(|row| {
            (
                row["phase"].as_str().unwrap().to_owned(),
                row["session_num"].as_u64().unwrap(),
                row["turn_index"].as_u64().unwrap(),
            )
        });
        if let Some(expected) = &baseline {
            assert_eq!(&payloads, expected, "native output parity at W={workers}");
        } else {
            baseline = Some(payloads);
        }
    }
}

#[test]
fn centralized_retained_artifacts_match_workers_one_two_and_four() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(centralized_retained_artifacts_match_workers_one_two_and_four)
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", Some("0"))],
    ) {
        return;
    }
    assert!(!aiperf_engine::phase::execute::plan::exact_fold_enabled_by_env());
    centralized_artifact_width_parity(false);
}

#[test]
fn centralized_sketch_artifacts_match_workers_one_two_and_four() {
    centralized_artifact_width_parity(true);
}

fn centralized_artifact_width_parity(sketch: bool) {
    use aiperf_results::report::model::exporter::Exporter as _;

    let mut baseline = None;
    let mut selected_baseline = None;
    let mut records_baseline = None;
    for workers in [1, 2, 4] {
        let registry = AIPerfRegistry::builtin().unwrap();
        let mock = FixedMock::spawn();
        let artifact_dir = tempfile::tempdir().unwrap();
        let warmup: PhaseSpec = serde_json::from_value(json!({
            "type": "concurrency",
            "name": "warmup",
            "exclude_from_results": true,
            "requests": 4,
            "concurrency": 4,
        }))
        .unwrap();
        let profiling: PhaseSpec = serde_json::from_value(json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": 12,
            "concurrency": 4,
        }))
        .unwrap();
        let mut spec = plan_with_dispatch(
            &mock.base_url,
            artifact_dir.path(),
            workers,
            build_dataset(&registry, 16, 1),
            warmup,
            aiperf_core::config::model::DispatchMode::Centralized,
        );
        spec.phases.push(profiling);
        spec.authored_phase_indices.push(Some(1));
        spec.artifacts.profile_contract = Some(
            aiperf_core::model::report::profile_contract::ProfileArtifactContract::AgentX1_0_12,
        );
        spec.artifacts.outputs_path = Some("outputs.json".into());
        spec.metrics.sketch = sketch;
        if sketch {
            spec.artifacts = ArtifactSpec::default();
        }
        spec.export.genai_perf.enabled = true;
        spec.export.genai_perf.json = true;
        spec.export.genai_perf.csv = true;
        let export = spec.export.clone();
        let root = Arc::new(
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(artifact_dir.path())
                .unwrap(),
        );
        let mut transaction = TestPreparedRunTransaction::new();
        execute_prepared_native_plan_uncommitted_selected(
            spec,
            Arc::new(HttpExecutionFactory),
            &native_execution_factories(),
            &registry,
            None,
            &mut transaction,
            aiperf_core::model::report::report_output::ReportPairRunFacts::new(),
            std::collections::BTreeMap::new(),
            None,
            None,
            Some(root),
        )
        .expect("selected processor outputs must drain and publish");
        let report = transaction.take_report();
        assert_eq!(report_error_count(&report), 0);
        aiperf_results::export::genai_perf::GenaiPerfV1Exporter
            .export(&report, artifact_dir.path(), &export)
            .unwrap();
        let mut deterministic = Vec::new();
        for (prefix, requests) in [("", 12), ("phases/warmup/", 4), ("phases/profiling/", 12)] {
            let json_path = artifact_dir
                .path()
                .join(format!("{prefix}profile_export_aiperf.json"));
            let summary: Value =
                serde_json::from_slice(&std::fs::read(json_path).unwrap()).unwrap();
            let count = summary.get("request_count").unwrap();
            assert_eq!(count["avg"].as_f64(), Some(f64::from(requests)));
            let mut metrics = serde_json::Map::new();
            for tag in [
                "request_count",
                "input_sequence_length",
                "output_sequence_length",
                "output_token_count",
            ] {
                if let Some(metric) = summary.get(tag) {
                    let stable: serde_json::Map<String, Value> =
                        ["avg", "min", "max", "sum", "count"]
                            .into_iter()
                            .filter_map(|key| {
                                metric
                                    .get(key)
                                    .map(|value| (key.to_string(), value.clone()))
                            })
                            .collect();
                    assert!(!stable.is_empty(), "empty metric {tag}");
                    metrics.insert(tag.to_string(), Value::Object(stable));
                }
            }
            assert!(metrics.contains_key("input_sequence_length"));
            assert!(metrics.contains_key("output_sequence_length"));
            let csv = std::fs::read_to_string(
                artifact_dir
                    .path()
                    .join(format!("{prefix}profile_export_aiperf.csv")),
            )
            .unwrap();
            assert_eq!(
                csv.lines()
                    .filter(|line| line.starts_with("Metric,avg,"))
                    .count(),
                1
            );
            assert_eq!(
                csv.lines().filter(|line| *line == "Metric,Value").count(),
                1
            );
            let stable_csv: Vec<String> = csv
                .lines()
                .filter(|line| {
                    [
                        "Request Count,",
                        "Completed Request Count,",
                        "Input Sequence Length (",
                        "Output Sequence Length (",
                        "Output Token Count (",
                    ]
                    .iter()
                    .any(|label| line.starts_with(label))
                })
                .map(|line| line.split(',').take(5).collect::<Vec<_>>().join(","))
                .collect();
            assert!(!stable_csv.is_empty());
            deterministic.push(json!({"metrics": metrics, "csv": stable_csv}));
        }
        if let Some(expected) = &baseline {
            assert_eq!(
                &deterministic, expected,
                "artifact parity at workers={workers}, sketch={sketch}"
            );
        } else {
            baseline = Some(deterministic);
        }
        if sketch {
            assert!(!artifact_dir.path().join("outputs.json").exists());
            assert!(!artifact_dir.path().join("profile_export.jsonl").exists());
            continue;
        }
        let selected: Value = serde_json::from_slice(
            &std::fs::read(artifact_dir.path().join("outputs.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(selected["schema_version"], "1.0");
        assert!(selected.get("warmup").is_none());
        let rows = selected["data"].as_array().unwrap();
        assert_eq!(rows.len(), 12);
        let expected_text = "x".repeat(FIXED_OSL);
        let mut previous = None;
        let mut identities = std::collections::BTreeSet::new();
        let mut selected_rows = Vec::new();
        for row in rows {
            assert_eq!(row["response_text"], expected_text);
            let identity = (
                row["session_num"].as_u64().unwrap(),
                row["turn_index"].as_u64().unwrap(),
            );
            assert!(previous.is_none_or(|last| last < identity));
            previous = Some(identity);
            assert!(identities.insert(row["x_request_id"].as_str().unwrap()));
            selected_rows.push((identity, row["response_text"].clone()));
        }
        if let Some(expected) = &selected_baseline {
            assert_eq!(&selected_rows, expected);
        } else {
            selected_baseline = Some(selected_rows);
        }
        let native = read_all_records(artifact_dir.path());
        assert_eq!(native.len(), 16);
        let ordinals: std::collections::BTreeSet<_> = native.iter().map(dispatch_index).collect();
        assert_eq!(ordinals, (0..16).collect());
        let canonical = canonical_deterministic_bytes(&native);
        if let Some(expected) = &records_baseline {
            assert_eq!(&canonical, expected);
        } else {
            records_baseline = Some(canonical);
        }
        let worker_count = native
            .iter()
            .map(worker_id)
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        assert!(worker_count >= if workers == 1 { 1 } else { 2 });
    }
}

#[test]
fn centralized_accuracy_grading_matches_single_worker_control() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requests = 12;
    for workers in [1, 2, 4] {
        assert_eq!(
            run_accuracy_tally_with_dispatch(
                &registry,
                &mock,
                workers,
                requests,
                aiperf_core::config::model::DispatchMode::Centralized,
            ),
            (requests as usize, requests as usize / 2),
            "centralized accuracy must preserve request identity and grading at workers={workers}"
        );
    }
}

#[test]
fn centralized_native_accuracy_export_preserves_finalized_request_metadata() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requests = 12u64;
    let mut baseline = None;
    for workers in [1, 2, 4] {
        let artifact_dir = tempfile::tempdir().unwrap();
        let mut spec =
            accuracy_plan_with_export(&mock.base_url, artifact_dir.path(), workers, requests, true);
        spec.dispatch_mode = aiperf_core::config::model::DispatchMode::Centralized;
        spec.artifacts.records_path = Some("profile_export.jsonl".into());
        let report = execute_test_plan(
            spec,
            Arc::new(HttpExecutionFactory),
            &native_execution_factories(),
            &registry,
        )
        .expect("native accuracy export must adopt finalized processor metadata");
        assert_eq!(report_error_count(&report), 0);
        let exported = report.accuracy_export_records.unwrap();
        assert_eq!(exported.len(), requests as usize);
        let records = read_records(artifact_dir.path());
        assert_eq!(records.len(), requests as usize);
        let by_request: std::collections::BTreeMap<_, _> = records
            .iter()
            .map(|row| (row["metadata"]["x_request_id"].as_str().unwrap(), row))
            .collect();
        assert_eq!(by_request.len(), requests as usize);
        let mut sessions = std::collections::BTreeSet::new();
        let mut identities = std::collections::BTreeSet::new();
        let mut executing = std::collections::BTreeSet::new();
        let mut canonical = Vec::new();
        for row in exported {
            let identity = row.x_request_id.as_deref().unwrap();
            assert!(identities.insert(identity.to_owned()));
            let record = by_request[identity];
            assert_eq!(row.worker_id, worker_id(record));
            let worker: usize = row
                .worker_id
                .strip_prefix("rust-")
                .unwrap()
                .parse()
                .unwrap();
            assert!(worker < workers);
            executing.insert(worker);
            assert_eq!(row.session_num, dispatch_index(record));
            assert!(sessions.insert(row.session_num));
            assert_eq!(
                row.conversation_id.as_deref(),
                record["metadata"]["conversation_id"].as_str()
            );
            assert!(row.conversation_id.is_some());
            assert!(row.timestamp_ns > 0);
            assert_eq!(
                row.timestamp_ns,
                record["metadata"]["request_end_ns"].as_i64().unwrap()
            );
            assert_eq!(row.benchmark_phase, "profiling");
            assert_eq!(row.task.as_deref(), Some("demo"));
            assert_eq!(row.grader_name, "fixture");
            assert_eq!(row.grader_engine, "native");
            assert_eq!(row.grader_elapsed_ms, None);
            assert_eq!(row.expected, "fixture expected");
            let mut value = serde_json::to_value(row).unwrap();
            // Placement, request UUID and wall time are intentionally run-local.
            let object = value.as_object_mut().unwrap();
            for field in ["worker_id", "x_request_id", "timestamp_ns"] {
                object.remove(field);
            }
            canonical.push(value);
        }
        assert_eq!(sessions, (0..requests).collect());
        assert_eq!(executing.len().min(2), workers.min(2));
        canonical.sort_by_key(|row| row["session_num"].as_u64().unwrap());
        if let Some(expected) = &baseline {
            assert_eq!(
                &canonical, expected,
                "native accuracy parity at workers={workers}"
            );
        } else {
            baseline = Some(canonical);
        }
    }
}

#[test]
fn static_accuracy_workers_gt_1_shards_and_tally_matches_single_thread() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requests = 12u64;

    let (baseline_total, baseline_correct) = run_accuracy_tally(&registry, &mock, 1, requests);
    assert_eq!(
        baseline_total, requests as usize,
        "single-worker accuracy grades one record per dispatched request"
    );
    assert_eq!(
        baseline_correct,
        requests as usize / 2,
        "half the dispatched problems (even index) grade correct"
    );

    let (sharded_total, sharded_correct) = run_accuracy_tally(&registry, &mock, 8, requests);
    assert_eq!(
        (sharded_total, sharded_correct),
        (baseline_total, baseline_correct),
        "sharded workers>1 static-accuracy tally must equal the single-thread baseline"
    );
}

/// A small corpus caps `workers` below the authored count so every
/// worker-group thread owns a conversation (see
/// `execute_prepared_native_plan_uncommitted_with_runtime_factories`). The
/// summary must retain the ORIGINAL requested count beside the reduced
/// executed count, with a reason recorded, not just the per-record
/// `worker_id` witness.
#[test]
fn corpus_reduction_records_requested_and_executed_worker_topology() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    // 2 conversations, worker_groups == 1 (no env override) => max_workers == 2,
    // so requesting 4 workers must be capped to 2.
    let entries = 2;
    let requested_workers = 4;
    let requests = 4u64;
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": requests,
        "concurrency": 1,
    }))
    .unwrap();

    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let spec = plan(
        &mock.base_url,
        artifact_dir.path(),
        requested_workers,
        build_dataset(&registry, entries, 1),
        phase,
    );
    let report = execute_test_plan(spec, request_executor, &factories, &registry)
        .expect("native run must complete");
    let value = serde_json::to_value(&report).unwrap();

    assert_eq!(value["run"]["requested_workers"], json!(requested_workers));
    assert_eq!(value["run"]["executed_workers"], json!(2));
    assert_eq!(
        value["run"]["worker_reduction_reasons"],
        json!(["corpus_size"])
    );
}

/// A small warmup budget must not reduce the profiling topology: phase
/// slicing gives surplus workers a zero-budget warmup shard without
/// preventing them from participating in later phases.
#[test]
fn small_warmup_budget_does_not_cap_later_phase_worker_capacity() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requested_workers = 32;
    let phase = |name: &str, requests: u64, exclude_from_results: bool| -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "concurrency",
            "name": name,
            "exclude_from_results": exclude_from_results,
            "requests": requests,
            "concurrency": requested_workers,
        }))
        .unwrap()
    };

    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let mut spec = plan(
        &mock.base_url,
        artifact_dir.path(),
        requested_workers,
        build_dataset(&registry, requested_workers, 1),
        phase("warmup", 1, true),
    );
    spec.phases.push(phase("profiling", 10, false));
    spec.authored_phase_indices.push(Some(1));
    let report = execute_test_plan(spec, request_executor, &factories, &registry)
        .expect("request-bounded native run must complete");
    let value = serde_json::to_value(&report).unwrap();

    assert_eq!(value["run"]["requested_workers"], json!(requested_workers));
    assert_eq!(value["run"]["executed_workers"], json!(requested_workers));
    assert!(value["run"]["worker_reduction_reasons"].is_null());
    assert_pinned_records(&read_records(artifact_dir.path()), 10, true);
}

/// A narrow fixed-schedule window must cap the shared worker grid before its
/// view-backed sources are constructed, while later profiling retains its
/// authored request budget.
#[test]
fn fixed_schedule_window_caps_worker_capacity_before_sources_are_built() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requested_workers = 32;
    let fixed_schedule: PhaseSpec = serde_json::from_value(json!({
        "type": "fixed_schedule",
        "name": "warmup",
        "exclude_from_results": true,
        "auto_offset": false,
        "start_offset": 0.0,
        "end_offset": 0.0,
    }))
    .unwrap();
    let profiling: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 10,
        "concurrency": requested_workers,
    }))
    .unwrap();

    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let mut spec = plan(
        &mock.base_url,
        artifact_dir.path(),
        requested_workers,
        build_mooncake_dataset(&registry, requested_workers),
        fixed_schedule,
    );
    spec.phases.push(profiling);
    spec.authored_phase_indices.push(Some(1));
    let report = execute_test_plan(spec, request_executor, &factories, &registry)
        .expect("fixed-schedule window must not create empty worker sources");
    let value = serde_json::to_value(&report).unwrap();

    assert_eq!(value["run"]["requested_workers"], json!(requested_workers));
    assert_eq!(value["run"]["executed_workers"], json!(1));
    assert_eq!(
        value["run"]["worker_reduction_reasons"],
        json!(["corpus_size"])
    );
    assert_pinned_records(&read_records(artifact_dir.path()), 10, true);
}

/// Centralized dispatch has one issuer over the full worker-group dataset
/// partition, so a fixed-schedule window must not shrink its independent
/// execution-worker pool.
#[test]
fn centralized_fixed_schedule_window_does_not_cap_executor_workers() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requested_workers = 4;
    let fixed_schedule: PhaseSpec = serde_json::from_value(json!({
        "type": "fixed_schedule",
        "name": "warmup",
        "exclude_from_results": true,
        "auto_offset": false,
        "start_offset": 0.0,
        "end_offset": 0.0,
    }))
    .unwrap();
    let profiling: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 10,
        "concurrency": requested_workers,
    }))
    .unwrap();

    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let mut spec = plan_with_dispatch(
        &mock.base_url,
        artifact_dir.path(),
        requested_workers,
        build_mooncake_dataset(&registry, requested_workers),
        fixed_schedule,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    spec.phases.push(profiling);
    spec.authored_phase_indices.push(Some(1));
    let report = execute_test_plan(spec, request_executor, &factories, &registry)
        .expect("centralized fixed-schedule run must complete");
    let value = serde_json::to_value(&report).unwrap();

    assert_eq!(value["run"]["requested_workers"], json!(requested_workers));
    assert_eq!(value["run"]["executed_workers"], json!(requested_workers));
    assert!(value["run"]["worker_reduction_reasons"].is_null());
    assert_pinned_records(&read_records(artifact_dir.path()), 10, true);
}

/// A fixed schedule's `requests` field reserves record ordinals but does not
/// bound its timestamp-authored workload, so it must not shrink the source grid.
#[test]
fn fixed_schedule_requests_do_not_cap_worker_capacity() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requested_workers = 32;
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "fixed_schedule",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 1,
    }))
    .unwrap();

    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let spec = plan(
        &mock.base_url,
        artifact_dir.path(),
        requested_workers,
        build_mooncake_dataset(&registry, requested_workers),
        phase,
    );
    let report = execute_test_plan(spec, request_executor, &factories, &registry)
        .expect("fixed-schedule native run must complete");
    let value = serde_json::to_value(&report).unwrap();

    assert_eq!(value["run"]["requested_workers"], json!(requested_workers));
    assert_eq!(value["run"]["executed_workers"], json!(requested_workers));
}

/// A fixed schedule's request ordinal and another phase's small request
/// budget must not reduce the shared source grid.
#[test]
fn fixed_schedule_does_not_disable_mixed_request_worker_capacity() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requested_workers = 32;
    let fixed_schedule: PhaseSpec = serde_json::from_value(json!({
        "type": "fixed_schedule",
        "name": "warmup",
        "exclude_from_results": true,
        "requests": 1,
    }))
    .unwrap();
    let request_bounded: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 10,
        "concurrency": requested_workers,
    }))
    .unwrap();

    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let mut spec = plan(
        &mock.base_url,
        artifact_dir.path(),
        requested_workers,
        build_mooncake_dataset(&registry, requested_workers),
        fixed_schedule,
    );
    spec.phases.push(request_bounded);
    spec.authored_phase_indices.push(Some(1));
    let report = execute_test_plan(spec, request_executor, &factories, &registry)
        .expect("mixed fixed-schedule native run must complete");
    let value = serde_json::to_value(&report).unwrap();

    assert_eq!(value["run"]["requested_workers"], json!(requested_workers));
    assert_eq!(value["run"]["executed_workers"], json!(requested_workers));
    assert!(value["run"]["worker_reduction_reasons"].is_null());
}

/// A zero request budget creates no work for that phase but must not
/// globally reduce the source grid used by later or repeated phases.
#[test]
fn zero_request_budget_does_not_cap_worker_capacity() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let requested_workers = 32;
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 0,
        "concurrency": requested_workers,
    }))
    .unwrap();

    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let spec = plan(
        &mock.base_url,
        artifact_dir.path(),
        requested_workers,
        build_dataset(&registry, requested_workers, 1),
        phase,
    );
    let report = execute_test_plan(spec, request_executor, &factories, &registry)
        .expect("zero-budget native run must complete");
    let value = serde_json::to_value(&report).unwrap();

    assert_eq!(value["run"]["requested_workers"], json!(requested_workers));
    assert_eq!(value["run"]["executed_workers"], json!(requested_workers));
    assert!(read_records(artifact_dir.path()).is_empty());
}

/// An `adaptive_scale` phase pins execution to a single worker
/// regardless of the authored count (one global controller, one artifact
/// writer). The summary must record why the executed count fell below the
/// requested one.
#[test]
fn adaptive_scale_reduction_records_requested_and_executed_worker_topology() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mock = FixedMock::spawn();
    let entries = 16;
    let requested_workers = 4;
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "duration": 1.5,
        "concurrency": 2,
        "adaptive_scale": {
            "control_variable": "concurrency",
            "minimum": 1.0,
            "maximum": 4.0,
            "assessment_period_seconds": 1.0,
            "sustain_duration_seconds": 1.0,
            "min_completed_requests": 1,
            "strategy_type": "ramp_until_fail",
            "step_policy": "sla_margin",
            "base_step": 1,
            "max_step_multiplier": 1,
            "step_percent": 10.0,
            "sla_filters": [
                {
                    "metric_tag": "request_latency",
                    "stat": "p95",
                    "op": "le",
                    "threshold": 10_000.0,
                },
            ],
        },
    }))
    .unwrap();

    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let spec = plan(
        &mock.base_url,
        artifact_dir.path(),
        requested_workers,
        build_dataset(&registry, entries, 1),
        phase,
    );
    let report = execute_test_plan(spec, request_executor, &factories, &registry)
        .expect("native run must complete");
    let value = serde_json::to_value(&report).unwrap();

    assert_eq!(value["run"]["requested_workers"], json!(requested_workers));
    assert_eq!(value["run"]["executed_workers"], json!(1));
    assert_eq!(
        value["run"]["worker_reduction_reasons"],
        json!(["adaptive_scale"])
    );
}

// ----------------------------------------------------------------------
// Controller-owned routing, through the WHOLE production pipeline.
//
// The credit-driven workload's own module tests drive it through a bare
// `run_scheduled_workload` harness, which proves the driver but proves
// nothing about the plan it is supposed to live inside. These tests run it
// where it actually runs: `execute_prepared_native_plan_uncommitted_selected`
// -> compose_sidecars -> run_centralized -> execute_scheduled_pipeline,
// with the real capture, the real per-record artifact lane, the real
// multi-phase plan loop, and (at `workers > 1`) the real cross-thread
// `CentralizedRouterAdapter` credit-dispatch placement.
// ----------------------------------------------------------------------

/// One phase of a scripted controller-owned run.
#[derive(Clone, Copy, Debug)]
#[cfg(feature = "distributed")]
struct CreditPhaseScript {
    /// Materialization role carried by every credit in this phase.
    profiling: bool,
    /// Credits this phase issues.
    credits: u64,
    /// Dense global dispatch ordinal its first credit carries. Chosen far
    /// from anything a local residue formula could produce, so a record
    /// carrying one proves the CONTROLLER's stamp reached the artifact.
    ordinal_base: u64,
}

/// What the scripted controller observed, readable after the run from the
/// thread that started it.
#[derive(Debug, Default)]
#[cfg(feature = "distributed")]
struct ControllerObservations {
    /// `Connected` events received, over the whole run.
    connected: Mutex<usize>,
    /// Phase boundaries the controller announced, in order.
    phases_completed: Mutex<Vec<u32>>,
    /// Terminal returns, by credit id and kind name.
    returns: Mutex<Vec<(u64, &'static str)>>,
    /// `Dispatchable` transitions, in order.
    dispatchable: Mutex<Vec<bool>>,
}

/// A controller on the far side of the credit seam.
///
/// It is scripted, not faked: it hands out real [`ControllerCredit`]s with
/// real controller-stamped ordinals, observes the real terminal events the
/// worker group's driver reports, and announces a phase boundary only once
/// every credit that phase authored has come back — exactly the rule
/// `ControllerCreditIssuer::run_phase` enforces on the real controller.
#[cfg(feature = "distributed")]
struct ScriptedDistributedController {
    phases: Vec<CreditPhaseScript>,
    conversations: u64,
    pending: RefCell<
        std::collections::VecDeque<
            aiperf_workloads::scheduling::credit_work::ControllerWorkCommand,
        >,
    >,
    wake: tokio::sync::Notify,
    next_credit: std::cell::Cell<u64>,
    phase: std::cell::Cell<usize>,
    issued_in_phase: std::cell::Cell<u64>,
    outstanding: std::cell::Cell<u64>,
    observations: Arc<ControllerObservations>,
}

#[cfg(feature = "distributed")]
impl ScriptedDistributedController {
    fn new(
        phases: Vec<CreditPhaseScript>,
        conversations: u64,
        observations: Arc<ControllerObservations>,
    ) -> Rc<Self> {
        let controller = Rc::new(Self {
            phases,
            conversations,
            pending: RefCell::new(std::collections::VecDeque::new()),
            wake: tokio::sync::Notify::new(),
            next_credit: std::cell::Cell::new(0),
            phase: std::cell::Cell::new(0),
            issued_in_phase: std::cell::Cell::new(0),
            outstanding: std::cell::Cell::new(0),
            observations,
        });
        controller.issue_current_phase();
        controller
    }

    /// Issue every credit of the current phase. The controller's own
    /// concurrency cap is not modelled here: what this test pins is
    /// attribution and ordinals, and admission is proved by the issuer's
    /// own tests.
    fn issue_current_phase(&self) {
        let Some(script) = self.phases.get(self.phase.get()).copied() else {
            return;
        };
        self.issued_in_phase.set(0);
        for index in 0..script.credits {
            let credit = aiperf_workloads::routing::ids::CreditId(self.next_credit.get());
            self.next_credit.set(credit.0 + 1);
            self.outstanding.set(self.outstanding.get() + 1);
            self.issued_in_phase.set(index + 1);
            self.enqueue(
                aiperf_workloads::scheduling::credit_work::ControllerWorkCommand::Credit(Box::new(
                    aiperf_workloads::scheduling::credit_work::ControllerCredit {
                        execution_phase: u32::try_from(self.phase.get())
                            .expect("script phase index fits u32"),
                        profiling: script.profiling,
                        cache_bust: None,
                        credit,
                        x_correlation_id: aiperf_workloads::routing::ids::CorrelationId::from(
                            format!("session-{}", credit.0),
                        ),
                        conversation_index: credit.0 % self.conversations,
                        turn_index: 0,
                        is_final_turn: true,
                        dispatch_ordinal: script.ordinal_base + index,
                        phase_credit_index: index,
                        dispatched_utc_ns: None,
                        agentic: None,
                        graph_loop: None,
                    },
                )),
            );
        }
    }

    fn enqueue(&self, command: aiperf_workloads::scheduling::credit_work::ControllerWorkCommand) {
        self.pending.borrow_mut().push_back(command);
        self.wake.notify_one();
    }

    /// Every credit of the current phase has settled: announce the boundary,
    /// then start the next phase (or retire the group).
    fn advance_phase(&self) {
        let completed = self.phase.get();
        self.observations
            .phases_completed
            .lock()
            .unwrap()
            .push(completed as u32);
        self.enqueue(
            aiperf_workloads::scheduling::credit_work::ControllerWorkCommand::PhaseComplete {
                phase: completed as u32,
            },
        );
        self.phase.set(completed + 1);
        if self.phase.get() < self.phases.len() {
            self.issue_current_phase();
        } else {
            self.enqueue(
                aiperf_workloads::scheduling::credit_work::ControllerWorkCommand::Shutdown,
            );
        }
    }
}

#[async_trait::async_trait(?Send)]
#[cfg(feature = "distributed")]
impl aiperf_workloads::scheduling::credit_work::CreditWorkSource for ScriptedDistributedController {
    async fn recv(
        &self,
    ) -> anyhow::Result<Option<aiperf_workloads::scheduling::credit_work::ControllerWorkCommand>>
    {
        loop {
            if let Some(command) = self.pending.borrow_mut().pop_front() {
                return Ok(Some(command));
            }
            self.wake.notified().await;
        }
    }

    async fn report(
        &self,
        event: aiperf_workloads::scheduling::credit_work::WorkerCreditEvent,
    ) -> anyhow::Result<()> {
        use aiperf_workloads::scheduling::credit_work::WorkerCreditEvent;
        match event {
            WorkerCreditEvent::Connected { .. } => {
                *self.observations.connected.lock().unwrap() += 1;
            }
            WorkerCreditEvent::Dispatchable(dispatchable) => {
                self.observations
                    .dispatchable
                    .lock()
                    .unwrap()
                    .push(dispatchable);
            }
            WorkerCreditEvent::Return { credit, kind, .. } => {
                let kind_name = match kind {
                    aiperf_workloads::routing::events::CreditReturnKind::Normal => "normal",
                    aiperf_workloads::routing::events::CreditReturnKind::Failed => "failed",
                    aiperf_workloads::routing::events::CreditReturnKind::Cancelled => "cancelled",
                    aiperf_workloads::routing::events::CreditReturnKind::Duplicate => "duplicate",
                    aiperf_workloads::routing::events::CreditReturnKind::WorkerLoss => {
                        "worker_loss"
                    }
                };
                self.observations
                    .returns
                    .lock()
                    .unwrap()
                    .push((credit.0, kind_name));
                self.outstanding.set(self.outstanding.get() - 1);
                if self.outstanding.get() == 0 {
                    self.advance_phase();
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn worker_slots(&self) -> u32 {
        1
    }
}

/// Distributed hooks that hand the execution reactor a scripted controller.
///
/// This is the same seam the real `crate::distributed` implementation uses
/// (`connect_credit_work_source`), so the gate under test is the production
/// one; only what sits on the far side of the lane is scripted.
#[derive(Debug)]
#[cfg(feature = "distributed")]
struct ScriptedCreditHooks {
    phases: Vec<CreditPhaseScript>,
    conversations: u64,
    observations: Arc<ControllerObservations>,
}

#[async_trait::async_trait(?Send)]
#[cfg(feature = "distributed")]
impl aiperf_engine::kernel::distributed_hooks::DistributedExecutionHooks for ScriptedCreditHooks {
    async fn ship_artifacts_if_enabled(
        &self,
        _worker_group_dir: &Path,
        _artifacts: &ArtifactSpec,
        _additional_relatives: &[PathBuf],
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn records_shipper_from_env(
        &self,
    ) -> anyhow::Result<
        Option<Box<dyn aiperf_engine::kernel::distributed_hooks::DistributedRecordsShipper>>,
    > {
        Ok(None)
    }

    fn worker_group_live_sink_from_env(
        &self,
        _benchmark_id: &str,
    ) -> anyhow::Result<
        Option<
            std::sync::Arc<
                dyn aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupLiveSink,
            >,
        >,
    > {
        Ok(None)
    }

    fn controller_resolved_tokenizer_repository(&self, _name: &str) -> Option<String> {
        None
    }

    async fn await_controller_phase_advance(&self, _phase: &str) -> anyhow::Result<()> {
        Ok(())
    }

    async fn send_controller_phase_signal(
        &self,
        _phase: &str,
        _signal: aiperf_engine::kernel::distributed_hooks::WorkerGroupPhaseSignal,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    #[cfg(feature = "distributed")]
    async fn connect_credit_work_source(
        &self,
        _worker_slots: u32,
    ) -> anyhow::Result<Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>>
    {
        Ok(Some(ScriptedDistributedController::new(
            self.phases.clone(),
            self.conversations,
            self.observations.clone(),
        )))
    }
}

/// Every record row, warmup included (`read_records` drops warmup on
/// purpose; phase attribution is exactly what these tests pin).
#[cfg(feature = "distributed")]
fn read_all_records(artifact_dir: &Path) -> Vec<Value> {
    let path = artifact_dir.join("profile_export.jsonl");
    let mut contents = String::new();
    std::fs::File::open(&path)
        .unwrap_or_else(|error| panic!("opening {}: {error}", path.display()))
        .read_to_string(&mut contents)
        .unwrap();
    contents
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect()
}

#[cfg(feature = "distributed")]
fn record_phase(row: &Value) -> String {
    row.get("metadata")
        .and_then(|metadata| metadata.get("benchmark_phase"))
        .and_then(Value::as_str)
        .expect("every record names its benchmark phase")
        .to_ascii_lowercase()
}

/// The whole point of the activation: a distributed `Centralized` worker
/// group stops running its own phase loop and executes exactly the credits
/// the controller issues, through the **full** production plan.
///
/// Everything asserted here is only reachable through that plan:
///
/// - the rows come from the real per-record artifact lane, not from an
///   in-memory Vec a test harness kept;
/// - `global_dispatch_index` is the CONTROLLER's ordinal, from a base no
///   local residue formula could produce, so the capture's issuance
///   authority really was replaced;
/// - there are two phases with disjoint record sets, which can only happen
///   if the controller's phase boundary ended phase 0's workload — without
///   it, phase 0 would have swallowed the whole run;
/// - `worker_id` spans more than one thread, so the credit-driven workload
///   really did reach the cross-thread `CentralizedRouterAdapter` placement
///   path rather than executing everything on the issuing loop.
#[cfg(feature = "distributed")]
#[test]
fn a_controller_driven_worker_group_runs_the_whole_plan_on_issued_credits() {
    const WORKERS: usize = 4;
    const WARMUP_CREDITS: u64 = 4;
    const PROFILING_CREDITS: u64 = 16;
    const WARMUP_BASE: u64 = 900_000;
    const PROFILING_BASE: u64 = 5_000;

    let observations = Arc::new(ControllerObservations::default());
    let mut registry = AIPerfRegistry::builtin().unwrap();
    registry
        .register_distributed_hooks(Arc::new(ScriptedCreditHooks {
            phases: vec![
                CreditPhaseScript {
                    profiling: false,
                    credits: WARMUP_CREDITS,
                    ordinal_base: WARMUP_BASE,
                },
                CreditPhaseScript {
                    profiling: true,
                    credits: PROFILING_CREDITS,
                    ordinal_base: PROFILING_BASE,
                },
            ],
            conversations: PROFILING_CREDITS,
            observations: observations.clone(),
        }))
        .expect("registering the scripted credit hooks");

    let mock = FixedMock::spawn();
    let warmup: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "warmup",
        "exclude_from_results": true,
        // Deliberately NOT the controller's budget: a credit-driven worker
        // group owns no request budget, and a run that stopped on this
        // number would prove the local budget was still in charge.
        "requests": 1,
        "concurrency": 2,
    }))
    .unwrap();
    let profiling: PhaseSpec = serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 1,
        "concurrency": 2,
    }))
    .unwrap();

    let artifact_dir = tempfile::tempdir().unwrap();
    let request_executor: Arc<dyn RequestExecutorFactory> = Arc::new(HttpExecutionFactory);
    let factories = native_execution_factories();
    let mut spec = plan_with_dispatch(
        &mock.base_url,
        artifact_dir.path(),
        WORKERS,
        build_dataset(&registry, PROFILING_CREDITS as usize, 1),
        warmup,
        aiperf_core::config::model::DispatchMode::Centralized,
    );
    spec.phases.push(profiling);
    spec.authored_phase_indices.push(Some(1));
    let report = execute_test_plan(spec, request_executor, &factories, &registry)
        .expect("a controller-driven worker group must complete its run");
    assert_eq!(
        report_error_count(&report),
        0,
        "no controller-issued credit may error: {report:?}"
    );

    let rows = read_all_records(artifact_dir.path());
    let (warmup_rows, profiling_rows): (Vec<_>, Vec<_>) = rows
        .iter()
        .partition(|row| record_phase(row).contains("warmup"));

    // One record per issued credit, attributed to the phase that issued it.
    // A missing boundary would put all 20 in one phase.
    assert_eq!(
        warmup_rows.len() as u64,
        WARMUP_CREDITS,
        "warmup executed exactly the credits the controller issued for it"
    );
    assert_eq!(
        profiling_rows.len() as u64,
        PROFILING_CREDITS,
        "profiling executed exactly the credits the controller issued for it"
    );

    // The controller's ordinals, verbatim, in the real artifact. A locally
    // derived ordinal would be a small dense number from zero.
    let warmup_ordinals: std::collections::BTreeSet<u64> =
        warmup_rows.iter().map(|row| dispatch_index(row)).collect();
    assert_eq!(
        warmup_ordinals,
        (WARMUP_BASE..WARMUP_BASE + WARMUP_CREDITS).collect(),
        "warmup records must carry the controller's own dense ordinal span"
    );
    let profiling_ordinals: std::collections::BTreeSet<u64> = profiling_rows
        .iter()
        .map(|row| dispatch_index(row))
        .collect();
    assert_eq!(
        profiling_ordinals,
        (PROFILING_BASE..PROFILING_BASE + PROFILING_CREDITS).collect(),
        "profiling records must carry the controller's own dense ordinal span"
    );

    for (phase_rows, expected) in [
        (&warmup_rows, WARMUP_CREDITS),
        (&profiling_rows, PROFILING_CREDITS),
    ] {
        let numbers: std::collections::BTreeSet<u64> = phase_rows
            .iter()
            .map(|row| row["metadata"]["session_num"].as_u64().unwrap())
            .collect();
        assert_eq!(numbers, (0..expected).collect());
    }

    // Cross-thread placement: the issuing loop routed credits to worker
    // threads through the in-process router, which is the only thing that
    // can attribute a record to a thread other than the issuer's.
    let executing: std::collections::BTreeSet<&str> = rows.iter().map(worker_id).collect();
    assert!(
        executing.len() > 1,
        "a credit-driven worker group must still place across its own worker \
         threads; every record named one worker: {executing:?}"
    );
    for id in &executing {
        let index: usize = id
            .strip_prefix("rust-")
            .and_then(|suffix| suffix.parse().ok())
            .unwrap_or_else(|| panic!("worker_id must be rust-{{n}}, got {id}"));
        assert!(index < WORKERS, "worker_id {id} is outside the thread grid");
    }

    // Real measurements, from the real capture: a plan-detached harness
    // could not produce these.
    for row in &rows {
        assert!(
            row.get("error").map(Value::is_null).unwrap_or(true),
            "no controller-issued credit may carry an error: {row}"
        );
        assert!(
            metric(row, "request_latency").is_some_and(|latency| latency > 0.0),
            "every record carries a positive measured latency: {row}"
        );
        assert!(
            metric(row, "time_to_first_token").is_some_and(|ttft| ttft > 0.0),
            "every record carries a positive measured TTFT: {row}"
        );
    }

    // Lifecycle, as the controller saw it.
    assert_eq!(
        *observations.connected.lock().unwrap(),
        1,
        "`Connected` names the lane coming up, so exactly one phase reports it"
    );
    assert_eq!(
        *observations.phases_completed.lock().unwrap(),
        vec![0, 1],
        "both phase boundaries were announced, in order"
    );
    let returns = observations.returns.lock().unwrap();
    assert_eq!(returns.len() as u64, WARMUP_CREDITS + PROFILING_CREDITS);
    assert!(
        returns.iter().all(|(_, kind)| *kind == "normal"),
        "every credit settled normally: {returns:?}"
    );
    let settled: std::collections::BTreeSet<u64> =
        returns.iter().map(|(credit, _)| *credit).collect();
    assert_eq!(settled.len(), returns.len(), "a credit settled twice");
    assert_eq!(
        *observations.dispatchable.lock().unwrap(),
        vec![true, false, true, false],
        "each phase's workload enters the dispatchable set and leaves it before draining"
    );
}

/// The gate must not fire for a single-process local `centralized` run.
///
/// The distinguishing signal in production is the absence of a controller
/// address, which `connect_credit_work_source` answers `None` for. This
/// pins the *consequence* of that `None` rather than the env read: with no
/// hooks registered at all — the builtin registry's state, and the state of
/// every single-process run — a `Centralized` run must still produce
/// locally-derived dense ordinals from zero and the same record multiset a
/// single dispatcher produces.
#[test]
fn a_local_centralized_run_is_untouched_by_the_controller_credit_gate() {
    const WORKERS: usize = 4;
    let registry = AIPerfRegistry::builtin().unwrap();
    assert!(
        registry.distributed_hooks().is_none(),
        "a single-process run has no distributed hooks to ask for a credit lane"
    );
    let mock = FixedMock::spawn();
    let requests = 12u64;
    let phase = || -> PhaseSpec {
        serde_json::from_value(json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "requests": requests,
            "concurrency": 4,
        }))
        .unwrap()
    };

    let baseline = run_dispatch_records(
        &registry,
        &mock,
        1,
        build_dataset(&registry, requests as usize, 1),
        phase(),
        aiperf_core::config::model::DispatchMode::Independent,
    );
    let local = run_dispatch_records(
        &registry,
        &mock,
        WORKERS,
        build_dataset(&registry, requests as usize, 1),
        phase(),
        aiperf_core::config::model::DispatchMode::Centralized,
    );

    assert_eq!(local.len(), requests as usize);
    assert_eq!(
        sorted_data_keys(&local),
        sorted_data_keys(&baseline),
        "a local centralized run must keep dispatching the single issuer's multiset"
    );
    let ordinals: std::collections::BTreeSet<u64> = local.iter().map(dispatch_index).collect();
    assert_eq!(
        ordinals,
        (0..requests).collect(),
        "a local centralized run keeps its LOCALLY derived dense ordinals from zero, \
         not a controller's span"
    );
}
