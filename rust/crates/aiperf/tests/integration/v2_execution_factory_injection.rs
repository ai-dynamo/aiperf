// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protocol-v2 placement-factory injection coverage.
//!
//! Coordinator tests replace turn or whole-trace placement without changing
//! workload, phase, metrics, artifact or report logic. The origin-failure
//! fixture also verifies its empty report cohort's explicit lifecycle.

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::metrics::{MetricsConfig, ModelEndpoint, RecordIngest};
use aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver;
use aiperf_core::request_execution::dispatch::{
    MeasuredContext, MeasuredOutcome, PreparedTurn, RequestExecutor, RequestReportDelivery,
};
use aiperf_engine::endpoint_control::NativeEndpointControlHttpProviderFactory;
use aiperf_engine::kernel::event_writer::Sequencer;
use aiperf_engine::readiness::{
    NativeReadinessPlanFactory, NativeReadinessTransportFactory, ReadinessTransportFactory,
};
use aiperf_engine::runtime::coordinator::{Coordinator, ResponseV2};
use aiperf_engine::runtime::execution_factories::ExecutionFactories;
use aiperf_engine::runtime::extensions::BuiltinAIPerfRegistryFactory;
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::graph::execution::TracePlacement;
use aiperf_workloads::graph::placement::{GraphPlacementError, TracePlacementFactory};
use aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver;
use aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver;
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use {
    aiperf_engine::graph::execution::GraphPlacementFactory,
    aiperf_engine::graph::execution::NativeRunnerGraphPlacementFactory,
    aiperf_engine::graph::execution::PreparedGraphPlacement,
};
use {
    aiperf_engine::request::turn_execution::ExecutionBackendConfig,
    aiperf_engine::request::turn_execution::HttpExecutionFactory,
    aiperf_engine::request::turn_execution::RequestExecutorFactory,
};

const DISTRIBUTION_ID: &str =
    "blake3:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

struct RecordingGraphPlacement {
    builds: Arc<AtomicUsize>,
    traces: Arc<AtomicUsize>,
    artifact_target: PathBuf,
    expected_workers: usize,
    prepared_workers: usize,
}

impl GraphPlacementFactory for RecordingGraphPlacement {
    fn build(
        &self,
        worker_count: usize,
        _worker_factory: Arc<dyn TracePlacementFactory>,
        _clock: Rc<dyn aiperf_core::clock::Clock>,
    ) -> Result<PreparedGraphPlacement, GraphPlacementError> {
        assert_eq!(worker_count, self.expected_workers);
        assert!(
            self.artifact_target.exists(),
            "BenchmarkRun commits the artifact target before graph placement"
        );
        self.builds.fetch_add(1, Ordering::SeqCst);
        Ok(PreparedGraphPlacement {
            placement: Rc::new(RecordingGraphBackend {
                traces: self.traces.clone(),
            }),
            allocation: aiperf_workloads::graph::placement::PreparedGraphAllocation::new(
                self.prepared_workers,
            )
            .unwrap(),
        })
    }
}

struct RecordingGraphBackend {
    traces: Arc<AtomicUsize>,
}

struct FailingOriginFactory {
    artifact_target: PathBuf,
    shutdowns: Arc<AtomicUsize>,
}

impl RequestExecutorFactory for FailingOriginFactory {
    fn build(&self, _config: ExecutionBackendConfig) -> Result<Rc<dyn RequestExecutor>> {
        // Ordering pin: the engine absolutizes and eagerly creates the run
        // artifact directory at its single execute entry
        // (`prepare_execute_entry_artifact_dir`), before any preparation or
        // executor-factory work.
        assert!(
            self.artifact_target.exists(),
            "execute entry creates the artifact directory before executor-factory build"
        );
        Ok(Rc::new(FailingOriginBackend {
            shutdowns: self.shutdowns.clone(),
            sealed: Cell::new(false),
        }))
    }
}

struct FailingOriginBackend {
    shutdowns: Arc<AtomicUsize>,
    sealed: Cell<bool>,
}

#[async_trait(?Send)]
impl RequestExecutor for FailingOriginBackend {
    fn is_response_settled(&self, _uuid: uuid::Uuid) -> bool {
        // This test or benchmark executor performs no asynchronous response accounting.
        false
    }

    fn set_run_origin(&self, _start_ns: i64) -> Result<()> {
        Err(anyhow!("intentional remote origin failure"))
    }

    fn configure_measurement(
        &self,
        _config: MetricsConfig,
        _origin_ns: i64,
        _reports: tokio::sync::mpsc::UnboundedSender<RequestReportDelivery>,
    ) -> Result<()> {
        // The scheduled pipeline configures the report cohort at capture-service
        // build, BEFORE `set_run_origin` (the engine's
        // `capture_service.rs`'s `CaptureService::build` runs ahead of the
        // shard's origin call). Accept the configuration with an empty cohort:
        // the origin rejection at `set_run_origin` still precedes any dispatch,
        // so no report ever arrives and the cohort stays genuinely empty.
        Ok(())
    }

    fn inference_dimensions(&self, _turn: &TurnToSend) -> ModelEndpoint {
        unreachable!("origin failure prevents dispatch")
    }

    async fn execute_measured(
        &self,
        _turn: PreparedTurn,
        _context: MeasuredContext,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        unreachable!("origin failure prevents dispatch")
    }

    async fn execute_turn_measured_cancellable(
        &self,
        _turn: TurnToSend,
        _model: &str,
        _context: MeasuredContext,
        _on_first_token: &dyn Fn(i64),
        _cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        unreachable!("origin failure prevents dispatch")
    }

    async fn execute_measured_cancellable(
        &self,
        _turn: PreparedTurn,
        _context: MeasuredContext,
        _on_first_token: &dyn Fn(i64),
        _cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        unreachable!("origin failure prevents dispatch")
    }

    async fn execute_measured_streaming_cancellable(
        &self,
        _turn: PreparedTurn,
        _context: MeasuredContext,
        _on_first_token: &dyn Fn(i64),
        _responses: &dyn aiperf_core::model::exchange::measure::TurnResponseObserver,
        _cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        unreachable!("origin failure prevents dispatch")
    }

    async fn finish_reports(&self) -> Result<()> {
        // Origin setup always rejects before any measured dispatch or
        // admission, so the stable cohort is genuinely empty, not an
        // untracked native tail.
        Ok(())
    }

    async fn seal_reports(&self) -> Result<()> {
        self.sealed.set(true);
        Ok(())
    }

    fn drain_records(&self, _end_ns: i64) -> Result<Vec<(uuid::Uuid, RecordIngest)>> {
        anyhow::ensure!(
            self.sealed.get(),
            "origin-failure cohort must be sealed before drain"
        );
        Ok(Vec::new())
    }

    async fn shutdown(&self) -> Result<()> {
        self.shutdowns.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[async_trait(?Send)]
impl TracePlacement for RecordingGraphBackend {
    async fn execute_trace(
        &self,
        _plan: aiperf_core::model::graph::model::GraphTraceProgram,
        cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<aiperf_workloads::graph::execution::TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        self.traces.fetch_add(1, Ordering::SeqCst);
        Ok(aiperf_workloads::graph::execution::TraceCompletion::Exhausted)
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<aiperf_workloads::graph::execution::TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        // execute_trace only records placement plumbing; it creates no request,
        // observer, evidence or reporting task whose completion could remain.
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }
}

#[tokio::test(flavor = "current_thread")]
async fn origin_failure_has_only_an_empty_sealed_report_cohort() {
    let shutdowns = Arc::new(AtomicUsize::new(0));
    let backend = Rc::new(FailingOriginBackend {
        shutdowns: shutdowns.clone(),
        sealed: Cell::new(false),
    });
    // The pipeline's order: measurement configuration succeeds at
    // capture-service build, then origin setup rejects.
    let (reports, _receiver) = tokio::sync::mpsc::unbounded_channel();
    backend
        .configure_measurement(MetricsConfig::default(), 0, reports)
        .unwrap();
    assert!(backend.set_run_origin(0).is_err());
    assert!(backend.clone().credit_transport().is_none());
    assert!(backend.drain_records(0).is_err());
    backend.finish_reports().await.unwrap();
    assert!(
        backend.drain_records(0).is_err(),
        "stable finish must not seal"
    );
    backend.seal_reports().await.unwrap();
    backend.finish_reports().await.unwrap();
    assert!(backend.drain_records(0).unwrap().is_empty());
    backend.shutdown().await.unwrap();
    assert_eq!(shutdowns.load(Ordering::SeqCst), 1);
}

fn coordinator(
    http: Arc<dyn RequestExecutorFactory>,
    graph: Arc<dyn GraphPlacementFactory>,
) -> Coordinator {
    coordinator_with_readiness(http, graph, Arc::new(NativeReadinessTransportFactory))
}

fn coordinator_with_readiness(
    http: Arc<dyn RequestExecutorFactory>,
    graph: Arc<dyn GraphPlacementFactory>,
    readiness_transport: Arc<dyn ReadinessTransportFactory>,
) -> Coordinator {
    Coordinator::new(
        DISTRIBUTION_ID,
        &BuiltinAIPerfRegistryFactory,
        ExecutionFactories::new(
            http,
            graph,
            Arc::new(NativeReadinessPlanFactory),
            readiness_transport,
            Arc::new(NativeEndpointControlHttpProviderFactory::default()),
        ),
        Arc::new(BuiltinRunnerGraphInputAdapterResolver::new()),
        Arc::new(BuiltinRunnerDatasetInputAdapterResolver::new()),
        Arc::new(BuiltinRunnerSidecarInputAdapterResolver::new()),
    )
    .unwrap()
}

fn benchmark_run(source: Value) -> Value {
    let mut endpoint = source["resources"]["endpoints"]["profiles"][0].clone();
    endpoint.as_object_mut().unwrap().remove("id");
    json!({
        "benchmark_id": source["identity"]["benchmark_id"],
        "artifact_dir": source["artifact_target"],
        "cli_command": null,
        "label": source["identity"]["benchmark_id"],
        "random_seed": source["identity"]["random_seed"],
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
        "cfg": {
            "models": source["resources"]["models"],
            "endpoint": endpoint,
            "datasets": [source["workload"]["config"]["dataset"]],
            "phases": source["workload"]["config"]["phases"],
            "tokenizer": source["workload"]["config"]["tokenizer"],
            "transport": {"type": source["transport"]["type"]},
            "runtime": {"workers": source["workload"]["config"]["worker_count"], "workers_min": source["runtime"]["workers_min"], "worker_groups": 1, "ui": "none"}
        }
    })
}

fn execute(
    coordinator: &Coordinator,
    run: Value,
) -> aiperf_engine::runtime::coordinator::ProcessResultV2 {
    let envelope = serde_json::from_value(json!({
        "protocol_version": 2,
        "operation": "execute",
        "run": benchmark_run(run),
    }))
    .unwrap();
    coordinator.handle(envelope, &Sequencer::new())
}

#[test]
fn v2_graph_run_uses_injected_whole_trace_placement() {
    // Preserve phase-concurrency clamping and the explicit worker floor while
    // proving report width comes from the injected prepared placement.
    assert_graph_placement(1, None, 3, 1, 1);
    assert_graph_placement(3, None, 3, 3, 2);
    assert_graph_placement(1, Some(8), 1, 8, 2);
}

fn assert_graph_placement(
    concurrency: usize,
    workers_min: Option<usize>,
    sessions: usize,
    expected_workers: usize,
    prepared_workers: usize,
) {
    let root = tempfile::tempdir().unwrap();
    let artifact_target = root.path().join("graph");
    let builds = Arc::new(AtomicUsize::new(0));
    let traces = Arc::new(AtomicUsize::new(0));
    let coordinator = coordinator(
        Arc::new(HttpExecutionFactory),
        Arc::new(RecordingGraphPlacement {
            builds: builds.clone(),
            traces: traces.clone(),
            artifact_target: artifact_target.clone(),
            expected_workers,
            prepared_workers,
        }),
    );
    let result = execute(
        &coordinator,
        graph_run(
            &artifact_target,
            workers_min,
            json!([{
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false,
                "seamless": false,
                "sessions": sessions,
                "concurrency": concurrency
            }]),
        ),
    );

    // `RecordingGraphBackend::execute_trace` is a placement-injection stub: it
    // never dispatches a turn through the real transport/metrics pipeline, so
    // the run legitimately records zero requests. The zero-success guard
    // correctly fails that outcome now, so this test asserts the
    // placement plumbing ran rather than a stubbed backend's success.
    assert_eq!(result.exit_code, 1, "{:?}", result.response);
    match &result.response {
        ResponseV2::Terminal(terminal) => {
            assert!(!terminal.success);
            assert_eq!(terminal.errors.len(), 1);
            assert_eq!(terminal.errors[0].code, "no_requests_completed");
        }
        ResponseV2::Validation(_) => panic!("execute returned a validation response"),
    }
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    assert_eq!(traces.load(Ordering::SeqCst), sessions);
    let raw: Value =
        serde_json::from_slice(&std::fs::read(root.path().join("graph/aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(raw["run"]["requested_workers"], expected_workers);
    assert_eq!(raw["run"]["executed_workers"], prepared_workers);
    assert_eq!(raw["run"]["graph"]["worker_count"], prepared_workers);
    assert_eq!(raw["run"]["graph"]["input_format"], "dag_jsonl");
    assert_eq!(raw["run"]["graph"]["root_count"], 3);
    assert_eq!(raw["run"]["graph"]["node_count"], 3);
    assert_eq!(raw["run"]["graph"]["phase_count"], 1);
    assert!(raw["run"].get("graph_facts_omission").is_none());
}

/// One inline three-root `dag_jsonl` graph run with the given phases.
fn graph_run(
    artifact_target: &std::path::Path,
    workers_min: Option<usize>,
    phases: Value,
) -> Value {
    json!({
        "identity": {"benchmark_id": "v2-remote-graph-placement", "random_seed": 19},
        "runtime": {"workers_min": workers_min},
        "artifact_target": artifact_target,
        "resources": {
            "models": {"strategy": "round_robin", "items": [{"name": "remote-model"}]},
            "endpoints": {"profiles": [{
                "id": "default",
                "type": "chat",
                "urls": ["http://must-not-be-contacted.invalid"],
                "url_strategy": "round_robin",
                "streaming": true,
                "use_legacy_max_tokens": false,
                "use_server_token_count": true,
                "per_chunk_usage": false,
                "timeout_seconds": 21600.0,
                "connection_reuse": "pooled",
                "ssl_verify": true,
                "connection_limit": 2500,
                "keepalive_timeout": 300.0,
                "download_video_content": false,
                "polling_interval_seconds": 0.1,
                "extra": {},
                "headers": {},
                "http2": false,
                "wait_for_model_timeout": 0.0,
                "wait_for_model_interval": 5.0,
                "wait_for_model_mode": "inference",
                "proxy_from_env": false
            }]}
        },
        "transport": {"type": "http", "config": {}},
        "workload": {"type": "graph", "config": {
            "worker_count": 8,
            "dataset": {
                "type": "file",
                "format": "dag_jsonl",
                "sampling": "sequential",
                "options": {},
                "records": [{
                    "session_id": "root",
                    "turns": [{
                        "messages": [{"role": "user", "content": "hello"}],
                        "timestamp": 0,
                        "max_tokens": 1
                    }]
                }, {
                    "session_id": "sibling-a",
                    "turns": [{
                        "messages": [{"role": "user", "content": "hello"}],
                        "timestamp": 0,
                        "max_tokens": 1
                    }]
                }, {
                    "session_id": "sibling-b",
                    "turns": [{
                        "messages": [{"role": "user", "content": "hello"}],
                        "timestamp": 0,
                        "max_tokens": 1
                    }]
                }]
            },
            "tokenizer": {
                "name": "cl100k_base",
                "revision": "main",
                "trust_remote_code": false,
                "apply_chat_template": false
            },
            "phases": phases
        }}
    })
}

/// Runtime negative with placement-count control: a warmup fixed schedule
/// over the same inline `dag_jsonl` run is refused before any placement is
/// built or any trace placed, while the concurrency control in
/// [`v2_graph_run_uses_injected_whole_trace_placement`] builds once. This pins
/// the end-to-end refusal ordering; the prepared-bundle gap itself is covered
/// by the engine's prepared-bundle placement-count test.
#[test]
fn v2_graph_warmup_fixed_schedule_is_refused_before_placement() {
    let root = tempfile::tempdir().unwrap();
    let artifact_target = root.path().join("graph");
    let builds = Arc::new(AtomicUsize::new(0));
    let traces = Arc::new(AtomicUsize::new(0));
    let coordinator = coordinator(
        Arc::new(HttpExecutionFactory),
        Arc::new(RecordingGraphPlacement {
            builds: builds.clone(),
            traces: traces.clone(),
            artifact_target: artifact_target.clone(),
            expected_workers: 1,
            prepared_workers: 1,
        }),
    );
    let result = execute(
        &coordinator,
        graph_run(
            &artifact_target,
            None,
            json!([{
                "type": "fixed_schedule",
                "name": "warmup",
                "kind": "warmup",
                "exclude_from_results": true,
                "auto_offset": true,
                "seamless": false
            }, {
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false,
                "seamless": false,
                "sessions": 1,
                "concurrency": 1
            }]),
        ),
    );
    assert_ne!(result.exit_code, 0, "{:?}", result.response);
    assert!(
        format!("{:?}", result.response)
            .contains(aiperf_core::config::validate::DAG_WARMUP_FIXED_SCHEDULE_REFUSAL),
        "{:?}",
        result.response
    );
    assert_eq!(builds.load(Ordering::SeqCst), 0, "refused before placement");
    assert_eq!(traces.load(Ordering::SeqCst), 0, "no trace placed");
}

#[test]
fn v2_backend_shutdown_runs_after_pre_artifact_origin_failure() {
    let root = tempfile::tempdir().unwrap();
    let artifact_target = root.path().join("origin-failure");
    let shutdowns = Arc::new(AtomicUsize::new(0));
    let coordinator = coordinator(
        Arc::new(FailingOriginFactory {
            artifact_target: artifact_target.clone(),
            shutdowns: shutdowns.clone(),
        }),
        Arc::new(NativeRunnerGraphPlacementFactory),
    );
    let result = execute(
        &coordinator,
        json!({
            "identity": {"benchmark_id": "v2-origin-failure", "random_seed": 23},
            "artifact_target": artifact_target,
            "resources": {
                "models": {"strategy": "round_robin", "items": [{"name": "remote-model"}]},
                "endpoints": {"profiles": [{
                    "id": "default",
                    "type": "chat",
                    "urls": ["http://must-not-be-contacted.invalid"],
                    "url_strategy": "round_robin",
                    "streaming": true,
                    "use_legacy_max_tokens": false,
                    "use_server_token_count": true,
                    "per_chunk_usage": false,
                    "timeout_seconds": 21600.0,
                    "connection_reuse": "pooled",
                    "ssl_verify": true,
                    "connection_limit": 2500,
                    "keepalive_timeout": 300.0,
                    "download_video_content": false,
                    "polling_interval_seconds": 0.1,
                    "extra": {},
                    "headers": {},
                    "http2": false,
                    "wait_for_model_timeout": 0.0,
                    "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference",
                    "proxy_from_env": false
                }]}
            },
            "transport": {"type": "http", "config": {}},
            "workload": {"type": "scheduled", "config": {
                "worker_count": 1,
                "dataset": {"turn_delay_ratio": 1.0,
                    "type": "synthetic",
                    "entries": 1,
                    "sampling": "sequential",
                    "prompts": {
                        "batch_size": 1,
                        "random_corpus_style": "vllm",
                        "isl": {"value": 4.0},
                        "osl": {"value": 1.0}
                    }
                },
                "tokenizer": {
                    "name": "cl100k_base",
                    "revision": "main",
                    "trust_remote_code": false,
                    "apply_chat_template": false
                },
                "phases": [{
                    "type": "concurrency",
                    "name": "profiling",
                    "exclude_from_results": false,
                    "seamless": false,
                    "requests": 1,
                    "concurrency": 1
                }]
            }}
        }),
    );

    assert_eq!(result.exit_code, 1);
    match result.response {
        ResponseV2::Terminal(terminal) => {
            assert!(!terminal.success);
            assert!(
                terminal.errors[0]
                    .message
                    .contains("intentional remote origin failure")
            );
            let errors = terminal
                .errors
                .iter()
                .map(|error| error.message.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            assert!(
                !errors.contains("credit transport"),
                "an origin abort before credit routing must not acquire a transport fault: {errors}"
            );
        }
        ResponseV2::Validation(_) => panic!("execute returned a validation response"),
    }
    // An endpoint profile may refine HTTP policy, but it must not replace the
    // injected execution factory. Its backend therefore starts and receives its
    // lifecycle shutdown despite the intentional origin failure.
    assert_eq!(shutdowns.load(Ordering::SeqCst), 1);
    // The origin failure still precedes artifact COMMITMENT: the directory
    // itself exists (eager execute-entry creation) but the abort runs before
    // `create_run_artifacts`, so no run artifacts were committed.
    let artifact_dir = root.path().join("origin-failure");
    assert!(
        artifact_dir.is_dir(),
        "execute entry creates the artifact directory even when the run later fails"
    );
    assert!(
        std::fs::read_dir(&artifact_dir).unwrap().next().is_none(),
        "the origin failure occurs before artifact commitment"
    );
}
