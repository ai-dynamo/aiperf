// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::field_reassign_with_default)]

//! Payload-content coverage for the two exporters that write off-box.
//!
//! A run-completes assertion alone cannot cover these sinks,
//! since it cannot fail for the reason it is named for: an exporter that silently
//! wrote nothing would still leave the run green. These tests read what was
//! actually emitted — the OTLP protobuf body as received by a collector, and the
//! MLflow FileStore tree as written to disk.
//!
//! The OTLP body is decoded with `opentelemetry-proto` rather than the sink's
//! own hand-written prost subset, so an encoding bug shared between writer and
//! reader cannot hide.

use crate::common;
use common::*;

use std::collections::BTreeMap;
use std::net::TcpListener as StdTcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use aiperf_mock_server::config::MockServerConfig;
use aiperf_mock_server::observability::{MlflowEvent, WandbEvent, WandbUploadKind};
use axum::extract::{Path as AxumPath, State};
use axum::routing::{get, post, put};
use axum::{Json, Router, body::Bytes, http::StatusCode};
use opentelemetry_proto::tonic::collector::metrics::v1::ExportMetricsServiceRequest;
use opentelemetry_proto::tonic::common::v1::{AnyValue, KeyValue, any_value::Value as AnyVal};
use opentelemetry_proto::tonic::metrics::v1::metric::Data;
use prost::Message;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Unsupported inherited TLS settings must not affect unrelated collector tests.
const OTEL_TLS_ENVIRONMENT: &[&str] = &[
    "OTEL_EXPORTER_OTLP_CERTIFICATE",
    "OTEL_EXPORTER_OTLP_METRICS_CERTIFICATE",
    "OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE",
    "OTEL_EXPORTER_OTLP_METRICS_CLIENT_CERTIFICATE",
    "OTEL_EXPORTER_OTLP_CLIENT_KEY",
    "OTEL_EXPORTER_OTLP_METRICS_CLIENT_KEY",
    "OTEL_EXPORTER_OTLP_INSECURE",
    "OTEL_EXPORTER_OTLP_METRICS_INSECURE",
];

/// Requests captured by the stub OTLP collector, in arrival order.
type Captured = Arc<Mutex<Vec<ExportMetricsServiceRequest>>>;

#[derive(Default)]
struct LiveExportWitness {
    child_pid: AtomicU32,
    received_live: AtomicBool,
}

impl LiveExportWitness {
    fn observe_receipt(&self) {
        #[cfg(target_os = "linux")]
        {
            use nix::sys::wait::{Id, WaitPidFlag, WaitStatus, waitid};
            use nix::unistd::Pid;
            let pid = self.child_pid.load(Ordering::Acquire);
            if pid != 0
                && matches!(
                    waitid(
                        Id::Pid(Pid::from_raw(pid as i32)),
                        WaitPidFlag::WEXITED | WaitPidFlag::WNOHANG | WaitPidFlag::WNOWAIT
                    ),
                    Ok(WaitStatus::StillAlive)
                )
            {
                self.received_live.store(true, Ordering::Release);
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn live_export_witness_excludes_exited_children_without_reaping() {
    use nix::sys::wait::{Id, WaitPidFlag, waitid};
    use nix::unistd::Pid;
    use std::process::{Command, Stdio};

    let mut child = Command::new("sh")
        .args(["-c", "read -r line"])
        .stdin(Stdio::piped())
        .spawn()
        .expect("spawn controlled child");
    let witness = LiveExportWitness::default();
    witness.child_pid.store(child.id(), Ordering::Release);
    assert!(!witness.received_live.load(Ordering::Acquire));
    witness.observe_receipt();
    assert!(witness.received_live.load(Ordering::Acquire));
    drop(child.stdin.take());
    waitid(
        Id::Pid(Pid::from_raw(child.id() as i32)),
        WaitPidFlag::WEXITED | WaitPidFlag::WNOWAIT,
    )
    .expect("observe exited child without reaping");
    let late = LiveExportWitness::default();
    late.child_pid.store(child.id(), Ordering::Release);
    late.observe_receipt();
    assert!(!late.received_live.load(Ordering::Acquire));
    child.wait().expect("child status remains owned by parent");
}

async fn receive_dimension_inference(
    State(state): State<CollectorState>,
    headers: axum::http::HeaderMap,
    uri: axum::http::Uri,
    Json(body): Json<Value>,
) -> Json<Value> {
    let model = body["model"].as_str().expect("wire model").to_owned();
    let host = headers["host"].to_str().expect("wire host");
    state
        .wires
        .lock()
        .expect("wire capture")
        .push((model.clone(), format!("http://{host}{uri}")));
    Json(serde_json::json!({
        "id": "dimension-fixture", "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9}
    }))
}

#[derive(Clone)]
struct CollectorState {
    wires: Arc<Mutex<Vec<(String, String)>>>,
    captured: Captured,
    response_delay: Option<std::time::Duration>,
    response_gate: Option<tokio::sync::watch::Receiver<bool>>,
    live_witness: Arc<LiveExportWitness>,
}

/// A stub OTLP/HTTP collector that decodes and retains every posted body.
///
/// Owns its runtime so the collector outlives the `aiperf` subprocess without
/// depending on the calling test's runtime shape. The runtime is retired through
/// `shutdown_background` in `Drop`: a plain `Runtime` drop blocks on worker joins,
/// which panics when it happens inside `#[tokio::test]`'s async context.
struct OtelCollector {
    wires: Arc<Mutex<Vec<(String, String)>>>,
    url: String,
    captured: Captured,
    runtime: Option<tokio::runtime::Runtime>,
    live_witness: Arc<LiveExportWitness>,
    #[cfg(unix)]
    response_gate: Option<tokio::sync::watch::Sender<bool>>,
}

impl Drop for OtelCollector {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

impl OtelCollector {
    fn start() -> Self {
        Self::start_with_response_delay(None)
    }

    fn start_with_response_delay(response_delay: Option<std::time::Duration>) -> Self {
        Self::start_with_response_policy(response_delay, None)
    }

    #[cfg(unix)]
    fn start_with_response_gate() -> Self {
        Self::start_with_response_policy(None, Some(tokio::sync::watch::Sender::new(false)))
    }

    fn start_with_response_policy(
        response_delay: Option<std::time::Duration>,
        response_gate: Option<tokio::sync::watch::Sender<bool>>,
    ) -> Self {
        let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind otel collector");
        let port = listener.local_addr().expect("collector addr").port();
        listener
            .set_nonblocking(true)
            .expect("set collector nonblocking");

        let captured: Captured = Arc::new(Mutex::new(Vec::new()));
        let wires = Arc::new(Mutex::new(Vec::new()));
        let live_witness = Arc::new(LiveExportWitness::default());
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("build collector runtime");

        let router = Router::new()
            .route("/v1/metrics", post(receive))
            .route("/v1/models/{model}", post(receive_dimension_inference))
            .with_state(CollectorState {
                wires: wires.clone(),
                captured: captured.clone(),
                response_delay,
                response_gate: response_gate
                    .as_ref()
                    .map(tokio::sync::watch::Sender::subscribe),
                live_witness: live_witness.clone(),
            });
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(listener)
                .expect("adopt collector listener into tokio");
            let _ = axum::serve(listener, router).await;
        });

        Self {
            wires,
            url: format!("http://127.0.0.1:{port}"),
            captured,
            runtime: Some(runtime),
            live_witness,
            #[cfg(unix)]
            response_gate,
        }
    }

    fn watch_child(&self, pid: u32) {
        self.live_witness.child_pid.store(pid, Ordering::Release);
    }

    // Sample kernel exit state at receipt, not when a contended test thread next
    // polls. WNOWAIT excludes zombies without stealing RunningProfile's wait;
    // late or missing exports cannot set the witness. Other platforms keep the
    // parent-poll observation rather than claiming an unsupported kernel probe.
    fn saw_pre_completion_export(&self, parent_observed: bool) -> bool {
        if cfg!(target_os = "linux") {
            self.live_witness.received_live.load(Ordering::Acquire)
        } else {
            parent_observed
        }
    }

    /// Every metric across every captured request, as `(name, data)` pairs.
    fn metrics(&self) -> Vec<(String, Data)> {
        self.captured
            .lock()
            .expect("collector mutex")
            .iter()
            .flat_map(|req| req.resource_metrics.clone())
            .flat_map(|rm| rm.scope_metrics)
            .flat_map(|sm| sm.metrics)
            .filter_map(|m| m.data.map(|d| (m.name, d)))
            .collect()
    }

    /// Resource attributes from every captured OTLP resource.
    fn resource_attributes_all(&self) -> Vec<BTreeMap<String, String>> {
        self.captured
            .lock()
            .expect("collector mutex")
            .iter()
            .flat_map(|request| request.resource_metrics.clone())
            .filter_map(|resource_metrics| resource_metrics.resource)
            .map(|resource| flatten(&resource.attributes))
            .collect()
    }

    /// Resource attributes from the first captured request.
    fn resource_attributes(&self) -> BTreeMap<String, String> {
        let guard = self.captured.lock().expect("collector mutex");
        let first = guard.first().expect("no OTLP request captured");
        let resource = first
            .resource_metrics
            .first()
            .expect("no resource_metrics")
            .resource
            .clone()
            .expect("no resource on resource_metrics");
        flatten(&resource.attributes)
    }
}

fn assert_distributed_otel_drained(r: &RunResult, worker_groups: u32) {
    // Success can otherwise follow an omitted release after workers exhaust the
    // drain budget and barely beat the controller's finalize deadline.
    let output = r.output();
    assert_eq!(
        output
            .matches("received native OTLP report-commit release")
            .count(),
        worker_groups as usize,
        "every worker must receive report commitment before draining: {output}"
    );
    assert!(
        !output.contains("native OTLP final drain exceeded")
            && !output.contains("timed out waiting for worker-group native OTLP"),
        "healthy collector must drain without teardown timeouts: {output}"
    );
}

#[derive(Clone, Copy)]
enum MlflowFixtureMode {
    RejectCreate,
    RejectAllBatches,
    TimeoutFirstBatch,
    NonProxyArtifacts,
}

/// Stateful MLflow REST fixture for public CLI degradation paths. It retains
/// the server-visible run, batches, updates, and artifact uploads so each
/// outcome can be asserted without a production-only mock-server switch.
#[derive(Clone)]
struct FailingMlflowState {
    mode: MlflowFixtureMode,
    created_run: Arc<Mutex<Option<serde_json::Value>>>,
    batches: Arc<Mutex<Vec<serde_json::Value>>>,
    updates: Arc<Mutex<Vec<serde_json::Value>>>,
    artifact_paths: Arc<Mutex<Vec<String>>>,
    batch_attempts: Arc<AtomicU64>,
}

/// Test-local MLflow tracking server that exercises loss, recovery, and
/// non-proxy artifact behavior after the run identity is established.
struct FailingMlflowServer {
    url: String,
    state: FailingMlflowState,
    runtime: Option<tokio::runtime::Runtime>,
}

impl Drop for FailingMlflowServer {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

impl FailingMlflowServer {
    fn start(mode: MlflowFixtureMode) -> Self {
        let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind failing MLflow listener");
        let port = listener
            .local_addr()
            .expect("failing MLflow listener addr")
            .port();
        listener
            .set_nonblocking(true)
            .expect("set failing MLflow listener nonblocking");

        let state = FailingMlflowState {
            mode,
            created_run: Arc::new(Mutex::new(None)),
            batches: Arc::new(Mutex::new(Vec::new())),
            updates: Arc::new(Mutex::new(Vec::new())),
            artifact_paths: Arc::new(Mutex::new(Vec::new())),
            batch_attempts: Arc::new(AtomicU64::new(0)),
        };
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("build failing MLflow runtime");
        let router = Router::new()
            .route(
                "/api/2.0/mlflow/experiments/get-by-name",
                get(failing_mlflow_get_experiment),
            )
            .route(
                "/api/2.0/mlflow/runs/create",
                post(failing_mlflow_create_run),
            )
            .route("/api/2.0/mlflow/runs/get", get(failing_mlflow_get_run))
            .route(
                "/api/2.0/mlflow/runs/log-batch",
                post(failing_mlflow_log_batch),
            )
            .route(
                "/api/2.0/mlflow/runs/update",
                post(failing_mlflow_update_run),
            )
            .route(
                "/api/2.0/mlflow-artifacts/artifacts/{*path}",
                put(failing_mlflow_upload_artifact),
            )
            .with_state(state.clone());
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(listener)
                .expect("adopt failing MLflow listener into tokio");
            let _ = axum::serve(listener, router).await;
        });

        Self {
            url: format!("http://127.0.0.1:{port}"),
            state,
            runtime: Some(runtime),
        }
    }
}

async fn failing_mlflow_get_experiment() -> (StatusCode, Json<serde_json::Value>) {
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "experiment": {"experiment_id": "fault-experiment"}
        })),
    )
}

async fn failing_mlflow_create_run(
    State(state): State<FailingMlflowState>,
    Json(body): Json<serde_json::Value>,
) -> (StatusCode, Json<serde_json::Value>) {
    if matches!(state.mode, MlflowFixtureMode::RejectCreate) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error_code": "TEMPORARY",
                "message": "forced MLflow create-run failure"
            })),
        );
    }
    let artifact_uri = match state.mode {
        MlflowFixtureMode::NonProxyArtifacts => {
            concat!(
                "s3://fault-bucket/fault-run/artifacts?",
                "X-AmZ-SiGnAtUrE=artifact-secret&",
                "x-goog-%63redential=encoded-credential#artifact-fragment"
            )
        }
        MlflowFixtureMode::RejectCreate
        | MlflowFixtureMode::RejectAllBatches
        | MlflowFixtureMode::TimeoutFirstBatch => {
            "mlflow-artifacts:/fault-experiment/fault-run/artifacts"
        }
    };
    let run = serde_json::json!({
        "info": {
            "run_id": "fault-run",
            "experiment_id": "fault-experiment",
            "run_name": body["run_name"].as_str().unwrap_or_default(),
            "artifact_uri": artifact_uri
        },
        "data": {
            "tags": body["tags"].clone()
        }
    });
    *state.created_run.lock().expect("failing MLflow run mutex") = Some(run.clone());
    (StatusCode::OK, Json(serde_json::json!({"run": run})))
}

async fn failing_mlflow_get_run(
    State(state): State<FailingMlflowState>,
) -> (StatusCode, Json<serde_json::Value>) {
    let run = state
        .created_run
        .lock()
        .expect("failing MLflow run mutex")
        .clone()
        .expect("final MLflow reuse must query the run created for live delivery");
    (StatusCode::OK, Json(serde_json::json!({"run": run})))
}

async fn failing_mlflow_log_batch(
    State(state): State<FailingMlflowState>,
    Json(body): Json<serde_json::Value>,
) -> (StatusCode, Json<serde_json::Value>) {
    state
        .batches
        .lock()
        .expect("failing MLflow batch mutex")
        .push(body);
    match state.mode {
        MlflowFixtureMode::RejectCreate | MlflowFixtureMode::RejectAllBatches => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error_code": "TEMPORARY",
                "message": "forced MLflow log-batch failure"
            })),
        ),
        MlflowFixtureMode::TimeoutFirstBatch => {
            if state.batch_attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                tokio::time::sleep(std::time::Duration::from_secs(11)).await;
            }
            (StatusCode::OK, Json(serde_json::json!({})))
        }
        MlflowFixtureMode::NonProxyArtifacts => (StatusCode::OK, Json(serde_json::json!({}))),
    }
}

async fn failing_mlflow_update_run(
    State(state): State<FailingMlflowState>,
    Json(body): Json<serde_json::Value>,
) -> (StatusCode, Json<serde_json::Value>) {
    state
        .updates
        .lock()
        .expect("failing MLflow update mutex")
        .push(body);
    (StatusCode::OK, Json(serde_json::json!({})))
}

async fn failing_mlflow_upload_artifact(
    State(state): State<FailingMlflowState>,
    AxumPath(path): AxumPath<String>,
    _body: Bytes,
) -> StatusCode {
    state
        .artifact_paths
        .lock()
        .expect("failing MLflow artifact mutex")
        .push(path);
    StatusCode::OK
}

/// Decode the posted protobuf and retain it; a decode failure is a test failure,
/// surfaced as a 400 so the run's stderr names the collector.
async fn receive(State(state): State<CollectorState>, body: Bytes) -> StatusCode {
    match ExportMetricsServiceRequest::decode(body) {
        Ok(req) => {
            if req.resource_metrics.iter().any(|resource| {
                resource
                    .scope_metrics
                    .iter()
                    .any(|scope| scope.metrics.iter().any(|metric| metric.data.is_some()))
            }) {
                state.live_witness.observe_receipt();
            }
            state.captured.lock().expect("collector mutex").push(req);
            if let Some(mut gate) = state.response_gate {
                loop {
                    let released = *gate.borrow_and_update();
                    if released {
                        break;
                    }
                    if gate.changed().await.is_err() {
                        return StatusCode::SERVICE_UNAVAILABLE;
                    }
                }
            }
            if let Some(response_delay) = state.response_delay {
                tokio::time::sleep(response_delay).await;
            }
            StatusCode::OK
        }
        Err(_) => StatusCode::BAD_REQUEST,
    }
}

/// Reduce OTLP `KeyValue`s to a string map, keeping only string-valued entries.
fn flatten(attrs: &[KeyValue]) -> BTreeMap<String, String> {
    attrs
        .iter()
        .filter_map(|kv| match &kv.value {
            Some(AnyValue {
                value: Some(AnyVal::StringValue(s)),
            }) => Some((kv.key.clone(), s.clone())),
            _ => None,
        })
        .collect()
}

/// A streaming run with OTLP export enabled must post decodable GenAI histograms
/// *while the run is still in progress*, with buckets actually populated, and must
/// keep posting on a batch/flush cadence while the request-rate pacing holds the
/// process open long enough to observe it.
///
/// Asserts the semconv metric names, that the duration histogram's `count` matches
/// the request count actually issued, that buckets are non-trivially populated
/// (`aiperf-export-otel/src/stream.rs`'s `HistogramSeries` accumulates real
/// per-observation counts; the histogram is not built solely from aggregate
/// count/sum/min/max), and that the resource carries the model and endpoint type —
/// none of which a no-op or purely-post-completion exporter could satisfy.
#[tokio::test]
async fn test_otel_export_posts_genai_histograms() {
    const REQUESTS: u32 = 24;

    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let mut running = h.spawn_env_without(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count {REQUESTS} --concurrency 2 --request-rate 4 --tokenizer builtin --otel-url {} \
             --otel-resource-attributes ' deployment.environment = e2e , team = initial ' \
             --otel-resource-attributes 'team=latency, expression = a=b' \
             --otel-max-batch-records 2 --otel-flush-interval-seconds 1 --ui none",
            h.mock.url, collector.url
        ),
        &[],
        OTEL_TLS_ENVIRONMENT,
    );

    // Step 2 (mandatory): prove at least one OTLP request arrives while the child
    // is still alive, not merely after it exits — a pre-completion-only flush
    // would still make the run pass without this check.
    let mut saw_pre_completion_export = false;
    for _ in 0..600 {
        // Poll the exit status once per iteration and stop on *any* exit: a child
        // that finishes successfully before the collector is observed non-empty
        // would otherwise leave the loop running to its full 600-iteration budget.
        let exited = running.try_wait().expect("poll child");
        if !collector.metrics().is_empty() && exited.is_none() {
            saw_pre_completion_export = true;
            break;
        }
        if exited.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let r = running.finish();
    assert!(r.success(), "run failed: {}", r.stderr);
    assert!(
        saw_pre_completion_export,
        "collector never received an OTLP export while the child process was still \
         running (try_wait() returned None); the exporter must stream live, not just \
         flush at shutdown"
    );

    let metrics = collector.metrics();
    assert!(
        !metrics.is_empty(),
        "the collector received no OTLP metrics; stderr: {}",
        r.stderr
    );
    assert!(
        collector.captured.lock().expect("collector mutex").len() >= 2,
        "batch size 2 with {REQUESTS} requests and a flush interval shorter than the \
         run must produce more than one OTLP export request"
    );

    let names: Vec<&str> = metrics.iter().map(|(n, _)| n.as_str()).collect();
    for expected in [
        "gen_ai.client.operation.duration",
        "gen_ai.client.operation.time_to_first_chunk",
        "gen_ai.client.operation.time_per_output_chunk",
        "gen_ai.client.token.usage",
    ] {
        assert!(
            names.contains(&expected),
            "missing semconv metric {expected}; got {names:?}"
        );
    }
    for expected in [
        "aiperf.timing.requests.sent",
        "aiperf.timing.requests.completed",
    ] {
        assert!(
            names.contains(&expected),
            "missing aiperf.* fallback counter {expected}; got {names:?}"
        );
    }

    // The duration histogram is a cumulative snapshot on every flush, not a
    // per-flush delta: summing every captured request's counts would
    // multiply-count the same requests across batches. Per spec, select the
    // point with the greatest `time_unix_nano` per attribute set instead of
    // summing snapshots — approximated here by reading only the final
    // captured export, which carries the run's cumulative totals.
    let final_request = collector
        .captured
        .lock()
        .expect("collector mutex")
        .last()
        .cloned()
        .expect("at least one OTLP export captured");
    for metric in final_request
        .resource_metrics
        .iter()
        .flat_map(|resource| &resource.scope_metrics)
        .flat_map(|scope| &scope.metrics)
    {
        assert!(
            !metric.description.is_empty(),
            "collector received an empty metric description: {metric:?}"
        );
    }
    let final_metrics: Vec<(String, Data)> = final_request
        .resource_metrics
        .into_iter()
        .flat_map(|rm| rm.scope_metrics)
        .flat_map(|sm| sm.metrics)
        .filter_map(|m| m.data.map(|d| (m.name, d)))
        .collect();
    let (_, duration) = final_metrics
        .iter()
        .find(|(n, _)| n == "gen_ai.client.operation.duration")
        .expect("duration metric present in final export");
    let Data::Histogram(hist) = duration else {
        panic!("gen_ai.client.operation.duration must be a Histogram, got {duration:?}");
    };
    let total: u64 = hist.data_points.iter().map(|p| p.count).sum();
    assert_eq!(
        total,
        u64::from(REQUESTS),
        "final export's duration histogram must cumulatively count every issued \
         request: {hist:?}"
    );
    let mut any_bucket_populated = false;
    for point in &hist.data_points {
        // OTLP requires bucket_counts.len() == explicit_bounds.len() + 1.
        assert_eq!(
            point.bucket_counts.len(),
            point.explicit_bounds.len() + 1,
            "bucket_counts must have explicit_bounds.len() + 1 elements: {point:?}"
        );
        if point.bucket_counts.iter().any(|&c| c > 0) {
            any_bucket_populated = true;
        }
        let bucket_total: u64 = point.bucket_counts.iter().sum();
        assert_eq!(
            bucket_total, point.count,
            "bucket_counts must sum to the point's count: {point:?}"
        );
        let attrs = flatten(&point.attributes);
        assert_eq!(
            attrs.get("gen_ai.operation.name").map(String::as_str),
            Some("chat")
        );
    }
    assert!(
        any_bucket_populated,
        "duration histogram buckets are all zero across every data point; the sink \
         must accumulate real per-observation bucket counts \
         (aiperf-export-otel/src/stream.rs HistogramSeries), not just aggregate \
         count/sum/min/max"
    );

    // The exporter posts cumulative snapshots of the same series on every flush;
    // a naive reader that sums every captured point instead of taking the latest
    // per-series snapshot would double-count. Assert every captured request's
    // duration histogram is internally non-decreasing in `time_unix_nano` order
    // and that timestamps are valid (nonzero, monotonically non-decreasing per
    // request) across the whole capture.
    let mut last_time_unix_nano = 0u64;
    for req in collector.captured.lock().expect("collector mutex").iter() {
        for rm in &req.resource_metrics {
            for sm in &rm.scope_metrics {
                for metric in &sm.metrics {
                    if let Some(Data::Histogram(h)) = &metric.data {
                        for point in &h.data_points {
                            assert!(
                                point.time_unix_nano > 0,
                                "histogram point must carry a nonzero time_unix_nano"
                            );
                            assert!(
                                point.time_unix_nano >= last_time_unix_nano,
                                "OTLP export timestamps must not go backwards across \
                                 the capture: saw {} after {last_time_unix_nano}",
                                point.time_unix_nano
                            );
                            last_time_unix_nano = point.time_unix_nano;
                        }
                    }
                }
            }
        }
    }

    let resource = collector.resource_attributes();
    assert_eq!(
        resource.get("service.name").map(String::as_str),
        Some("aiperf")
    );
    assert_eq!(
        resource.get("aiperf.endpoint.type").map(String::as_str),
        Some("chat")
    );
    assert_eq!(
        resource.get("aiperf.model.name").map(String::as_str),
        Some(DEFAULT_MODEL)
    );
    assert_eq!(
        resource.get("deployment.environment").map(String::as_str),
        Some("e2e"),
        "--otel-resource-attributes must reach the wire; got {resource:?}"
    );
    assert_eq!(resource.get("team").map(String::as_str), Some("latency"));
    assert_eq!(resource.get("expression").map(String::as_str), Some("a=b"));
    eprintln!("OTLP resource attributes received by collector: {resource:?}");
}

#[tokio::test]
async fn test_otel_refuses_unsupported_tls_environment_before_delivery() {
    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let r = h.run_env_without(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --request-count 1 --tokenizer builtin \
             --otel-url {} --ui none",
            h.mock.url, collector.url
        ),
        &[(
            "OTEL_EXPORTER_OTLP_METRICS_CLIENT_KEY",
            "sensitive-test-value",
        )],
        OTEL_TLS_ENVIRONMENT,
    );
    let output = r.output();
    assert!(
        !r.success(),
        "unsupported TLS policy must fail preparation: {output}"
    );
    // Profile execution diagnostics are logged to stdout, not just stderr.
    assert!(
        output.contains("unsupported TLS setting OTEL_EXPORTER_OTLP_METRICS_CLIENT_KEY"),
        "{output}"
    );
    assert!(
        !output.contains("sensitive-test-value"),
        "TLS values must not leak to either console stream"
    );
    let log = std::fs::read_to_string(h.artifact_path().join("logs/aiperf.log"))
        .expect("refused run log");
    assert!(
        !log.contains("sensitive-test-value"),
        "TLS values must not leak to the log artifact"
    );
    assert!(
        collector
            .captured
            .lock()
            .expect("collector mutex")
            .is_empty(),
        "refused policy must emit no OTLP requests, even empty ones"
    );
    assert!(
        h.mock.state.request_captures().is_empty(),
        "TLS refusal must precede inference"
    );
    assert!(
        !h.artifact_path().join("aiperf-v2.json").exists(),
        "refused preparation must not commit a report"
    );
}

#[tokio::test]
async fn test_otel_empty_tls_environment_allows_delivery() {
    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let empty_tls: Vec<_> = OTEL_TLS_ENVIRONMENT
        .iter()
        .map(|&name| (name, ""))
        .collect();
    let r = h.run_env_without(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --request-count 1 --tokenizer builtin \
             --otel-url {} --ui none",
            h.mock.url, collector.url
        ),
        &empty_tls,
        OTEL_TLS_ENVIRONMENT,
    );
    assert!(
        r.success(),
        "empty TLS settings add no policy: {}",
        r.output()
    );
    assert!(
        !collector.metrics().is_empty(),
        "empty TLS settings must permit real OTLP delivery: {}",
        r.output()
    );
}

/// `--otel-url` accepts the oracle's bare `host:port` form and tolerates
/// surrounding whitespace: the value names the same OTLP/HTTP endpoint as the
/// fully-schemed URL, so a run authored with either form must reach the
/// collector. A scheme-less value must not be parsed as-is: an alpha-leading
/// host such as `collector:4318` would parse with `collector` as its scheme and
/// fail the http/https check, while a digit-leading `127.0.0.1:4317` would fail
/// to parse at all (`RelativeUrlWithoutBase`, since a WHATWG scheme must start
/// with an ASCII alpha).
#[tokio::test]
async fn test_otel_url_accepts_bare_host_port_and_padding() {
    const REQUESTS: u32 = 8;

    let collector = OtelCollector::start();
    let bare = collector
        .url
        .strip_prefix("http://")
        .expect("the stub collector URL carries the http scheme")
        .to_owned();
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count {REQUESTS} --concurrency 2 --tokenizer builtin \
             --otel-url ' {bare} ' --otel-max-batch-records 1 --ui none",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert!(
        !collector.metrics().is_empty(),
        "the collector received no OTLP metrics for the bare, padded host:port \
         --otel-url; stderr: {}",
        r.stderr
    );
}

/// `--otel-url` refuses a value that names a host the author did not write,
/// rather than silently redirecting or collapsing it: an interior newline (WHATWG
/// strips ASCII tab and newline before parsing, which moves the written
/// `collector:4318` into the userinfo and hands the request to whatever host
/// follows the `@`), and a `//`-leading value whose authority is empty (WHATWG
/// would collapse `http:////host:4318` to `http://host:4318`, while the oracle's
/// `urlparse` refuses it). Neither reaches the collector.
#[tokio::test]
async fn test_otel_url_refuses_redirecting_and_authorityless_values() {
    let collector = OtelCollector::start();
    // The authority of the collector itself, so the `//`-leading value below is
    // one WHATWG would collapse *to the collector*: the emptiness assertion is
    // meaningful only because a bypass would deliver here.
    let authority = collector
        .url
        .strip_prefix("http://")
        .and_then(|rest| rest.split('/').next())
        .expect("collector url carries a scheme and authority");
    let h = AIPerfHarness::new().await;
    for value in [
        "collector:4318\n@evil.example".to_owned(),
        format!("//{authority}"),
    ] {
        let r = h.run(&format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
                 --request-count 4 --tokenizer builtin --otel-url '{value}' --ui none",
            h.mock.url
        ));
        assert!(
            !r.success(),
            "--otel-url {value:?} must be refused, not silently redirected or \
             collapsed to a working endpoint; stderr: {}",
            r.stderr
        );
    }
    assert!(
        collector.metrics().is_empty(),
        "a refused run must not have posted any OTLP metrics"
    );
}

#[tokio::test]
async fn test_distributed_otel_drains_each_worker_after_report_commit() {
    const WORKER_GROUPS: u32 = 2;

    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let mut running = h.spawn_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
                 --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
                 --request-count 8 --concurrency 2 --worker-groups {WORKER_GROUPS} \
                 --export-level raw --tokenizer builtin --otel-url {} --otel-max-batch-records 1 --ui none",
            h.mock.url, collector.url
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", "0")],
    );

    collector.watch_child(running.id());
    // Step 2 (mandatory): prove at least one OTLP request arrives while the child
    // is still alive.
    let mut saw_pre_completion_export = false;
    for _ in 0..600 {
        // Poll the exit status once per iteration and stop on *any* exit: a child
        // that finishes successfully before the collector is observed non-empty
        // would otherwise leave the loop running to its full 600-iteration budget.
        let exited = running.try_wait().expect("poll child");
        if !collector.metrics().is_empty() && exited.is_none() {
            saw_pre_completion_export = true;
            break;
        }
        if exited.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let r = running.finish();
    assert!(r.success(), "distributed run failed: {}", r.stderr);
    assert_distributed_otel_drained(&r, WORKER_GROUPS);
    assert!(
        collector.saw_pre_completion_export(saw_pre_completion_export),
        "collector never received an OTLP export while the child process was still \
         running; a decodable export must arrive before process exit"
    );

    let resources = collector.resource_attributes_all();
    for worker_group_id in 0..WORKER_GROUPS {
        assert!(
            resources.iter().any(|resource| {
                resource.get("aiperf.worker_group.id") == Some(&worker_group_id.to_string())
                    && resource.get("aiperf.worker_group.count") == Some(&WORKER_GROUPS.to_string())
            }),
            "collector missed OTLP output from worker group {worker_group_id}: {resources:?}; stderr: {}",
            r.stderr
        );
    }
    assert!(
        resources
            .iter()
            .all(|resource| resource.contains_key("aiperf.worker_group.id")),
        "controller must not emit a duplicate local OTLP stream: {resources:?}"
    );
}

#[cfg(debug_assertions)]
#[tokio::test]
async fn test_distributed_otel_late_release_preserves_report_and_records() {
    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --isl 8 --osl 4 --request-count 8 --concurrency 2 --worker-groups 2 \
             --export-level raw --tokenizer builtin --otel-url {} \
             --otel-max-batch-records 1 --ui none --log-level debug",
            h.mock.url, collector.url
        ),
        &[
            ("AIPERF_TEST_OTEL_RELEASE_DELAY_GROUP", "0"),
            ("AIPERF_RUNTIME_EXACT_FOLD", "0"),
            ("RUST_LOG", "debug"),
        ],
    );
    assert!(
        r.success(),
        "late release failed the benchmark: {}",
        r.stderr
    );
    assert_eq!(r.artifacts.request_count(), 8.0);
    let native = r.artifacts.native_json();
    assert_eq!(native_scalar(&native, "completed_request_count"), Some(8.0));
    assert_eq!(native_counter_total(&native, "request_count"), Some(8.0));
    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 8);
    let request_ids: std::collections::BTreeSet<_> = records
        .iter()
        .map(|row| {
            row["metadata"]["x_request_id"]
                .as_str()
                .expect("record identity")
        })
        .collect();
    assert_eq!(
        request_ids.len(),
        8,
        "every expected request has one unique record"
    );
    assert_eq!(r.artifacts.raw_records().len(), 8);
    assert!(!r.artifacts.was_cancelled());
    let logs = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        logs.contains("delaying OTLP report release by 31 seconds after wait starts"),
        "{logs}"
    );
    assert!(
        logs.contains("abandoning this group's telemetry tail"),
        "{logs}"
    );
    assert!(logs.contains("telemetry_incomplete=true"), "{logs}");
    assert!(!collector.metrics().is_empty());
}

#[cfg(debug_assertions)]
#[tokio::test]
async fn test_forced_http_otel_slow_upload_preserves_healthy_final_batch() {
    forced_http_otel_slow_upload(&[]).await;
}

#[cfg(debug_assertions)]
#[tokio::test]
async fn test_forced_http_otel_slow_upload_keeps_final_snapshot_live_for_watchdog() {
    forced_http_otel_slow_upload(&[
        ("AIPERF_RECORD_PROGRESS_STALL_TIMEOUT", "5"),
        ("AIPERF_RECORD_PROGRESS_STALL_CHECK_INTERVAL", "1"),
    ])
    .await;
}

#[cfg(debug_assertions)]
async fn forced_http_otel_slow_upload(extra_env: &[(&str, &str)]) {
    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let mut env = vec![
        ("AIPERF_TEST_OTEL_UPLOAD_DELAY_GROUP", "0"),
        ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1"),
        ("RUST_LOG", "debug"),
    ];
    env.extend_from_slice(extra_env);
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --isl 8 --osl 4 --request-count 8 --concurrency 2 --worker-groups 2 \
             --export-level raw --tokenizer builtin --otel-url {} \
             --otel-max-batch-records 1000 --otel-flush-interval-seconds 60 \
             --ui none --log-level debug",
            h.mock.url, collector.url
        ),
        &env,
    );
    let output = r.output();
    assert!(r.success(), "healthy slow upload failed: {output}");
    assert!(
        !output.contains("stopped reporting live progress"),
        "{output}"
    );
    assert_distributed_otel_drained(&r, 2);
    assert!(
        output.contains("trusted-test artifact upload delay"),
        "the upload must exceed the 30s shutdown budget: {output}"
    );
    let resources = collector.resource_attributes_all();
    for id in 0..2 {
        assert!(
            resources.iter().any(|resource| {
                resource.get("aiperf.worker_group.id") == Some(&id.to_string())
            }),
            "worker {id} final telemetry must reach the healthy collector: {resources:?}"
        );
    }
    let outcomes: Vec<_> = output
        .lines()
        .filter(|line| line.contains("native OTLP live stream stopped"))
        .collect();
    assert_eq!(outcomes.len(), 2, "{output}");
    for outcome in outcomes {
        assert!(
            outcome.contains("delivered_batches=1")
                && outcome.contains("permanently_failed_batches=0")
                && outcome.contains("abandoned_before_release=0"),
            "a healthy upload must not consume the final delivery budget: {outcome}"
        );
    }
    let root_records = std::fs::read_to_string(r.artifacts.dir.join("profile_export.jsonl"))
        .expect("healthy root records");
    let records: Vec<Value> = root_records
        .lines()
        .map(|line| serde_json::from_str(line).expect("healthy root record JSON"))
        .collect();
    assert_eq!(records.len(), 8);
    let ids = records
        .iter()
        .map(|row| {
            row["metadata"]["x_request_id"]
                .as_str()
                .expect("record identity")
        })
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        ids.len(),
        8,
        "every measured request is retained exactly once"
    );
    assert_eq!(r.artifacts.raw_records().len(), 8);
    assert!(!r.artifacts.was_cancelled());
}

#[cfg(unix)]
#[tokio::test]
async fn test_distributed_otel_sigint_preserves_exports_with_slow_collector() {
    distributed_otel_sigint_preserves_exports_with_slow_collector(false).await;
}

#[cfg(unix)]
#[tokio::test]
async fn test_forced_http_otel_sigint_preserves_exports_with_slow_collector() {
    distributed_otel_sigint_preserves_exports_with_slow_collector(true).await;
}

#[cfg(unix)]
async fn distributed_otel_sigint_preserves_exports_with_slow_collector(force_http: bool) {
    use std::time::{Duration, Instant};
    let collector = OtelCollector::start_with_response_gate();
    let h = AIPerfHarness::new().await;
    let mut running = h.spawn_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --isl 8 --osl 4 --request-count 1000 --request-rate 20 --concurrency 4 \
             --workers-max 4 --worker-groups 2 --dispatch centralized \
             --export-level raw --tokenizer builtin --otel-url {} \
             --otel-max-batch-records 1 --ui none --log-level debug",
            h.mock.url, collector.url
        ),
        &[
            ("AIPERF_OTEL_REQUEST_TIMEOUT_SECONDS", "30"),
            ("RUST_LOG", "debug"),
            (
                "AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE",
                if force_http { "1" } else { "0" },
            ),
        ],
    );
    let completed = h
        .mock
        .state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_TOTAL
        .with_label_values(&["/v1/chat/completions", "POST", "200"]);
    let deadline = Instant::now() + Duration::from_secs(120);
    let ready = loop {
        let resources = collector.resource_attributes_all();
        if completed.get() >= 8
            && (0..2).all(|id| {
                resources
                    .iter()
                    .any(|resource| resource.get("aiperf.worker_group.id") == Some(&id.to_string()))
            })
        {
            break true;
        }
        if running
            .try_wait()
            .expect("poll distributed child")
            .is_some()
        {
            break false;
        }
        if Instant::now() >= deadline {
            let _ = nix::sys::signal::kill(
                nix::unistd::Pid::from_raw(running.id() as i32),
                nix::sys::signal::Signal::SIGKILL,
            );
            break false;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let gate = collector
        .response_gate
        .as_ref()
        .expect("gated responses")
        .clone();
    if !ready {
        gate.send_replace(true);
        let r = running.finish();
        panic!(
            "both worker streams must be in flight before SIGINT; exit={}\nstdout:{}\nstderr:{}",
            r.exit_code, r.stdout, r.stderr
        );
    }
    let report_path = h.artifact_path().join("aiperf-v2.json");
    if report_path.exists() {
        gate.send_replace(true);
        let _ = nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(running.id() as i32),
            nix::sys::signal::Signal::SIGINT,
        );
        let r = running.finish();
        panic!("fixture committed before SIGINT: {}", r.output());
    }
    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(running.id() as i32),
        nix::sys::signal::Signal::SIGINT,
    )
    .expect("send distributed SIGINT");
    let committed = loop {
        if report_path.exists() {
            break true;
        }
        if running.try_wait().expect("poll cancelled child").is_some() {
            break false;
        }
        if Instant::now() >= deadline {
            let _ = nix::sys::signal::kill(
                nix::unistd::Pid::from_raw(running.id() as i32),
                nix::sys::signal::Signal::SIGKILL,
            );
            break false;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    if !committed {
        gate.send_replace(true);
        let r = running.finish();
        panic!("no committed cancelled report before exit: {}", r.output());
    }
    // Start the hold only after SIGINT and observed commitment: parent scheduling
    // before readiness cannot consume the >15s report-budget proof window.
    let export_names = [
        "aiperf-v2.json",
        "profile_export_aiperf.json",
        "profile_export_aiperf.csv",
        "profile_export_console.txt",
        "profile_export.jsonl",
        "profile_export_raw.jsonl",
        "inputs.json",
    ];
    let export_deadline = Instant::now() + Duration::from_secs(15);
    let releaser_gate = gate.clone();
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(17));
        releaser_gate.send_replace(true);
    });
    let exports_before_release = loop {
        if !*gate.borrow()
            && export_names.iter().all(|name| {
                let Ok(content) = std::fs::read_to_string(h.artifact_path().join(name)) else {
                    return false;
                };
                if content.is_empty() {
                    return false;
                }
                if name.ends_with(".json") {
                    serde_json::from_str::<Value>(&content).is_ok()
                } else if name.ends_with(".jsonl") {
                    content.ends_with('\n')
                        && content.lines().all(|line| serde_json::from_str::<Value>(line).is_ok())
                } else {
                    true
                }
            })
            // This marker follows completion of every authoritative exporter,
            // so a parseable prefix or an opened-but-unfinished file cannot pass.
            && std::fs::read_to_string(h.artifact_path().join("logs/aiperf.log"))
                .is_ok_and(|log| log.contains("exports committed without completed native OTLP"))
            && Instant::now() < export_deadline
        {
            break true;
        }
        if *gate.borrow()
            || Instant::now() >= export_deadline
            || running
                .try_wait()
                .expect("poll export commitment")
                .is_some()
        {
            break false;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let r = running.finish();
    releaser.join().expect("collector release thread");
    let output = r.output();
    assert!(
        exports_before_release,
        "root exports must exist within the report-tail window while OTLP is blocked: {output}"
    );
    assert_eq!(r.exit_code, 0, "{output}");
    assert!(
        output.contains("all worker groups acknowledged cancellation"),
        "must exercise the pre-commit 15s report-drain branch: {output}"
    );
    assert!(r.artifacts.was_cancelled(), "{}", r.artifacts.json());
    // Every response stays gated until 17s after observed commitment. Require
    // healthy drains too: budget exhaustion must not let a wait-before-
    // exports ordering bypass the held collector and make this proof pass.
    assert_distributed_otel_drained(&r, 2);
    if force_http {
        let log = std::fs::read_to_string(r.artifacts.dir.join("logs/aiperf.log"))
            .expect("controller upload log");
        for worker_group_id in 0..2 {
            assert!(
                log.lines().any(|line| {
                    line.contains("received artifact upload over HTTP")
                        && line.contains(&format!("worker_group_id={worker_group_id}"))
                        && line.contains("content_encoding=\"zstd\"")
                }),
                "worker {worker_group_id} did not ship over HTTP: {log}"
            );
        }
    }
    let outcomes: Vec<_> = output
        .lines()
        .filter(|line| line.contains("native OTLP live stream stopped"))
        .collect();
    assert_eq!(outcomes.len(), 2, "{output}");
    for outcome in outcomes {
        let delivered = outcome
            .split_once("delivered_batches=")
            .and_then(|(_, rest)| rest.split_whitespace().next())
            .and_then(|value| value.parse::<u64>().ok())
            .expect("delivered batch count");
        assert!(
            delivered > 0 && outcome.contains("permanently_failed_batches=0"),
            "drain budget exhaustion must not bypass the held collector: {outcome}"
        );
    }
    for name in export_names {
        assert!(
            r.artifacts.dir.join(name).is_file(),
            "missing {name}: {output}"
        );
    }
    let read_root_records = |name: &str| {
        std::fs::read_to_string(r.artifacts.dir.join(name))
            .expect("root record artifact")
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).expect("root record JSON"))
            .collect::<Vec<_>>()
    };
    let records = read_root_records("profile_export.jsonl");
    let raw_records = read_root_records("profile_export_raw.jsonl");
    assert!(
        !records.is_empty(),
        "cancelled per-record artifacts were lost"
    );
    let native: Value = serde_json::from_str(
        &std::fs::read_to_string(r.artifacts.dir.join("aiperf-v2.json"))
            .expect("committed native report"),
    )
    .expect("native report JSON");
    assert_eq!(
        records.len() as f64,
        native_scalar(&native, "completed_request_count").expect("cancelled record count"),
        "every committed cancelled-run record must survive artifact shipping"
    );
    let request_ids: std::collections::BTreeSet<_> = records
        .iter()
        .map(|row| {
            row["metadata"]["x_request_id"]
                .as_str()
                .expect("projected record request identity")
        })
        .collect();
    assert_eq!(request_ids.len(), records.len(), "duplicate shipped record");
    let raw_request_ids: std::collections::BTreeSet<_> = raw_records
        .iter()
        .map(|row| {
            row["metadata"]["x_request_id"]
                .as_str()
                .expect("raw record request identity")
        })
        .collect();
    assert_eq!(raw_records.len(), records.len(), "lost raw records");
    assert_eq!(
        raw_request_ids, request_ids,
        "raw/projected identity mismatch"
    );
    assert!(
        output.contains("telemetry_incomplete=true")
            && output.contains("exports committed without completed"),
        "cancel exports must not claim an established complete OTLP drain: {output}"
    );
    assert!(
        !output.contains("cancelled distributed partial report drain timed out"),
        "{output}"
    );
}

/// A run with a mix of server-injected 500s and successful responses must still
/// stream OTLP with typed error terminals for the failed requests, not silently
/// drop the errored requests from export.
///
/// This exercises a separate code path from the success-only test above: the
/// duration histogram's `has_error`/`error.type` attributes only exist on the
/// error branch of `stream.rs`'s attribute builder (`series.error_type`). A run
/// where every request fails is a hard CLI failure (`All N inference request(s)
/// failed`), not a partial-success run, so this uses a mixed error rate.
#[tokio::test]
async fn test_otel_export_streams_failing_inference_with_typed_error_terminals() {
    const REQUESTS: u32 = 20;

    let mut cfg = MockServerConfig::default();
    cfg.error_rate = 50.0;
    cfg.error_status_codes = vec![500];

    let collector = OtelCollector::start();
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count {REQUESTS} --concurrency 2 --tokenizer builtin --otel-url {} \
             --ui none",
        h.mock.url, collector.url
    ));
    assert!(
        r.success(),
        "a run with a mix of successful and server-injected errored requests \
         must still complete and export: {}",
        r.stderr
    );

    let metrics = collector.metrics();
    let (_, duration) = metrics
        .iter()
        .find(|(n, _)| n == "gen_ai.client.operation.duration")
        .expect("duration metric present even when every request errored");
    let Data::Histogram(hist) = duration else {
        panic!("gen_ai.client.operation.duration must be a Histogram, got {duration:?}");
    };

    let mut saw_typed_error = false;
    for point in &hist.data_points {
        let has_error = point.attributes.iter().any(|kv| {
            kv.key == "aiperf.has_error"
                && matches!(
                    kv.value,
                    Some(AnyValue {
                        value: Some(AnyVal::BoolValue(true)),
                    })
                )
        });
        if has_error {
            let error_type = flatten(&point.attributes)
                .get("error.type")
                .cloned()
                .unwrap_or_else(|| panic!("errored point missing error.type: {point:?}"));
            assert!(
                !error_type.is_empty(),
                "error.type must not be empty on an errored point"
            );
            saw_typed_error = true;
        }
    }
    assert!(
        saw_typed_error,
        "expected at least one OTLP data point with aiperf.has_error=true and a \
         typed error.type; got points: {:?}",
        hist.data_points
    );
}

/// Configured client cancellation carries a synthetic 499, but the OTLP duration
/// series must classify it as `cancelled` rather than as a server HTTP failure.
#[tokio::test]
async fn test_otel_export_classifies_request_cancellation_rate_as_cancelled() {
    const REQUESTS: usize = 4;

    let collector = OtelCollector::start();
    let h = AIPerfHarness::new_with(tuned_mock_config(1500.0, 5.0)).await;
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 2 \
             --request-count {REQUESTS} --concurrency 2 --workers-max 1 \
             --request-cancellation-rate 100 --request-cancellation-delay 0 \
             --random-seed 42 --tokenizer builtin --export-level raw \
             --otel-url {} --otel-max-batch-records 1 --ui none",
            h.mock.url, collector.url
        ),
        60,
    );

    assert_eq!(r.exit_code, 1, "stdout: {}\nstderr: {}", r.stdout, r.stderr);
    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), REQUESTS);
    for (index, record) in records.iter().enumerate() {
        assert_eq!(
            record["metadata"]["was_cancelled"].as_bool(),
            Some(true),
            "record {index} metadata.was_cancelled: {record}"
        );
        assert_eq!(
            record["error"]["type"].as_str(),
            Some("RequestCancellationError"),
            "record {index} error.type: {record}"
        );
        assert_eq!(
            record["error"]["code"].as_i64(),
            Some(499),
            "record {index} error.code: {record}"
        );
    }

    let metrics = collector.metrics();
    // The HTTP post-send path settles these records as errored=true/canceled=false.
    // The JSONL assertions above establish cancellation independently, so inspect
    // every duration point rather than dropping the production shape by filtering
    // on the separate OTLP was_cancelled attribute.
    let duration_points: Vec<_> = metrics
        .iter()
        .filter(|(name, _)| name == "gen_ai.client.operation.duration")
        .filter_map(|(_, data)| match data {
            Data::Histogram(histogram) => Some(histogram),
            _ => None,
        })
        .flat_map(|histogram| &histogram.data_points)
        .collect();
    assert!(
        !duration_points.is_empty(),
        "the collector received no duration points: {metrics:?}"
    );
    for point in duration_points {
        assert!(point.count > 0, "duration point has no records: {point:?}");
        let attributes = flatten(&point.attributes);
        assert_eq!(
            attributes.get("error.type").map(String::as_str),
            Some("cancelled"),
            "synthetic cancellation status 499 must not become http_4xx: {point:?}"
        );
        assert!(
            point.attributes.iter().any(|attribute| {
                attribute.key == "aiperf.has_error"
                    && matches!(
                        attribute.value,
                        Some(AnyValue {
                            value: Some(AnyVal::BoolValue(true)),
                        })
                    )
            }),
            "post-send cancellation must set aiperf.has_error=true: {point:?}"
        );
    }
}

/// A distributed run using the `centralized` single-issuer coordinator dispatch
/// mode, authored explicitly, with live OTLP enabled entirely through the
/// Config-v2 `otel:` block.
///
/// `--dispatch` is confirmed (`runtime`'s `DispatchMode`) to be a single field
/// with two mutually exclusive values (`independent`, `centralized`), not two
/// independently selectable axes — so a
/// literal "worker-pipeline mode paired with coordinator-capture mode" combining
/// two of those values in one run is not possible; this test instead picks
/// `centralized`, the coordinator-capture family the existing distributed test
/// never selects, and pairs it with the separate, genuinely combinable axis of
/// `--worker-groups 2` (distributed process fan-out).
///
/// `--otel-url` is silently ignored under `--config` (`cli/src/yaml.rs`'s
/// config-projection path reads OTLP settings exclusively from `benchmark.otel`,
/// never from `flags.otel_url`), so this test authors the collector URL inside the
/// YAML instead. This also builds the "two direct worker groups, no
/// controller-local OTLP resource" coverage: with `--worker-groups 2`, every OTLP
/// resource must carry a worker-group id, proving
/// the `ReportCommitted`/`OtelDrainComplete` barrier drains exactly the two remote
/// streams and never opens a third, controller-local one. The test independently
/// proves live delivery before the child exits; final report-commit ordering is an
/// implementation barrier, not an observable OTLP request when every record was
/// already delivered before that barrier.
#[tokio::test]
async fn test_distributed_dispatch_pairing_otel_via_config_otel_block() {
    const WORKER_GROUPS: u32 = 2;
    /// Execution workers across the run. `dispatch: centralized` REFUSES the run
    /// outright — it does not fall back — when `runtime.workers / worker_groups`
    /// leaves one worker per group, because a single-worker group takes the
    /// single-thread scheduled arm and would never execute the controller's
    /// credits.
    const WORKERS: u32 = 4;
    const REQUESTS: u32 = 16;
    const CONCURRENCY: u32 = 4;

    let collector = OtelCollector::start();
    // `AIPerfHarness::new()` starts the mock with `--fast` (zero simulated
    // latency), which lets this small a run finish before the poll loop below
    // ever observes it mid-flight — a false failure on the mandatory Step 2
    // assertion, not a real regression. Keep the mock's default (non-fast) TTFT/
    // ITL so 16 requests take long enough to catch an in-flight OTLP export.
    let mut mock_cfg = MockServerConfig::default();
    mock_cfg.no_tokenizer = true;
    mock_cfg.workers = 8;
    let h = AIPerfHarness::new_with(mock_cfg).await;
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {REQUESTS}\n\
        \x20   prompts:\n\
        \x20     isl: 8\n\
        \x20     osl: 4\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {REQUESTS}\n\
        \x20     concurrency: {CONCURRENCY}\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 otel:\n\
        \x20   metricsUrl: \"{}/v1/metrics\"\n\
        \x20   maxBatchRecords: 2\n\
        \x20 runtime:\n\
        \x20   ui: none\n\
        \x20   workers: {WORKERS}\n\
        \x20   dispatch: centralized\n",
        h.mock.url, collector.url
    );
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let cfg_file = tmp.path().join("dispatch_pairing.yaml");
    std::fs::write(&cfg_file, &config).expect("write config");

    let mut running = h.spawn_env(
        &format!(
            "--config {} --worker-groups {WORKER_GROUPS} --random-seed 42 \
             --export-level raw --tokenizer builtin",
            cfg_file.display()
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", "0")],
    );
    collector.watch_child(running.id());

    let mut saw_pre_completion_export = false;
    for _ in 0..600 {
        // Check exit status before deciding whether a collector request arrived
        // while the child was still running.
        let exited = running.try_wait().expect("poll child");
        if !collector.metrics().is_empty() && exited.is_none() {
            saw_pre_completion_export = true;
        }
        if exited.is_some() {
            // Exit status is asserted below, once `finish` has collected the
            // child's stderr: asserting it here reported only "the run failed",
            // with the diagnosis still sitting unread in the pipe.
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let r = running.finish();
    assert!(
        r.success(),
        "dispatch-pairing distributed run failed: {}",
        r.stderr
    );
    assert_distributed_otel_drained(&r, WORKER_GROUPS);
    assert!(
        collector.saw_pre_completion_export(saw_pre_completion_export),
        "collector never received an OTLP export while the child was still running: {}",
        r.stderr
    );

    let resources = collector.resource_attributes_all();
    for worker_group_id in 0..WORKER_GROUPS {
        assert!(
            resources.iter().any(|resource| {
                resource.get("aiperf.worker_group.id") == Some(&worker_group_id.to_string())
            }),
            "collector missed OTLP output from worker group {worker_group_id}: {resources:?}"
        );
    }
    assert!(
        resources
            .iter()
            .all(|resource| resource.contains_key("aiperf.worker_group.id")),
        "with exactly two direct worker groups, every OTLP \
         resource must carry a worker-group id — a third, controller-local stream \
         would show up here without one: {resources:?}"
    );
}

/// **A live sink attached to a controller-owned run, on the exact-fold merge.**
///
/// The test above pins `AIPERF_RUNTIME_EXACT_FOLD=0`, so every existing
/// live-sink distributed run in this suite is on the RETAIN merge — where a
/// per-record consumer trivially has a record to read. Whether a live consumer
/// can coexist with the folded merge, which drops the retained record set
/// mid-run, was untested in either direction.
///
/// It can, and the distinction is deliberate rather than incidental.
/// Native OTLP enqueues from `capture.rs` before the fold drops anything, so it
/// does not require the retained record set and remains compatible with the
/// exact-fold merge.
///
/// So this run has a genuine live consumer attached — `needs_live_record` is
/// set and the fan-out is live — and every worker group still folds. The
/// assertions pin both halves: a regression that made any live sink disqualify
/// the fold would flip the retention markers, and one that folded away the live
/// consumer's records would empty the collector. `saw_pre_completion_export`
/// polls the *controller* process, not the worker groups it spawns, so it is a
/// real signal that the export happened before the controller finished merging
/// and committing the report -- not proof the worker groups streamed it before
/// each of *their own* processes exited, which flush at shutdown regardless.
/// The property that actually distinguishes "live" from "flushed once at the
/// end" is the collector-non-empty check itself: a fold that dropped the live
/// consumer's records empties the collector no matter when a worker group
/// exits, and that is what this test can prove for real in this environment.
///
/// It also asserts the admission line rather than assuming it, which the test
/// above does not: `plan_controller_owned_routing` REFUSES a run outright when
/// `runtime.workers / worker_groups` leaves one worker per group, so a topology
/// mistake here would fail the run rather than quietly degrade it — but a
/// *future* fallback would leave a bare success assertion green on the
/// autonomous path, proving nothing about controller-owned routing.
#[tokio::test]
async fn test_live_otel_sink_coexists_with_the_exact_fold_merge_under_centralized_routing() {
    /// Worker-group processes the controller spawns.
    const WORKER_GROUPS: u32 = 2;
    /// Execution workers across the run: more than one per group, which
    /// controller-owned routing requires.
    const WORKERS: u32 = 4;
    const REQUESTS: u32 = 16;
    const CONCURRENCY: u32 = 4;

    let collector = OtelCollector::start();
    // Keep the mock's default (non-fast) TTFT/ITL so the run lasts long enough
    // for the poll loop below to catch an export mid-flight, exactly as the
    // dispatch-pairing test above does.
    let mut mock_cfg = MockServerConfig::default();
    mock_cfg.no_tokenizer = true;
    mock_cfg.workers = 8;
    let h = AIPerfHarness::new_with(mock_cfg).await;
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {REQUESTS}\n\
        \x20   prompts:\n\
        \x20     isl: 8\n\
        \x20     osl: 4\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {REQUESTS}\n\
        \x20     concurrency: {CONCURRENCY}\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 otel:\n\
        \x20   metricsUrl: \"{}/v1/metrics\"\n\
        \x20   maxBatchRecords: 2\n\
        \x20 runtime:\n\
        \x20   ui: none\n\
        \x20   workers: {WORKERS}\n\
        \x20   worker_groups: {WORKER_GROUPS}\n\
        \x20   dispatch: centralized\n",
        h.mock.url, collector.url
    );
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let cfg_file = tmp.path().join("live_exact_fold.yaml");
    std::fs::write(&cfg_file, &config).expect("write config");

    // No `AIPERF_RUNTIME_EXACT_FOLD` override: the default is ON, and the point
    // of this run is what the shipped default does with a live sink attached.
    let mut running = h.spawn(&format!(
        "--config {} --random-seed 42 --export-level raw --tokenizer builtin --log-level debug",
        cfg_file.display()
    ));
    collector.watch_child(running.id());

    let mut saw_pre_completion_export = false;
    for _ in 0..600 {
        let exited = running.try_wait().expect("poll child");
        if !collector.metrics().is_empty() && exited.is_none() {
            saw_pre_completion_export = true;
        }
        if exited.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let r = running.finish();
    assert!(
        r.success(),
        "live-OTLP centralized run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    // Controller-owned routing was genuinely admitted; a run that fell back to
    // the autonomous path would prove nothing about this combination.
    let output = r.output();
    assert!(
        output.contains("controller-owned routing: this controller issues every credit"),
        "the controller must have admitted controller-owned routing:\n{output}"
    );

    // Every worker group folded, WITH the live sink attached.
    let retention: Vec<&str> = output
        .lines()
        .filter(|line| line.contains("record retention path selected"))
        .collect();
    assert_eq!(
        retention.len(),
        WORKER_GROUPS as usize,
        "expected one retention-path line per worker group, got {retention:?}"
    );
    assert!(
        retention
            .iter()
            .all(|line| line.contains("exact_fold=true")),
        "a native OTLP live sink must NOT disqualify the fold (only the Python/MLflow \
         sink carries Demand::RETAINED); lines were {retention:?}"
    );

    assert_distributed_otel_drained(&r, WORKER_GROUPS);
    // Receipt before controller exit plus the merged request budget below pins
    // coexistence with folded records, not delivery before report commitment.
    assert!(
        collector.saw_pre_completion_export(saw_pre_completion_export),
        "the collector never received an OTLP export before the controller finished, so \
         the fold likely dropped the live consumer's records rather than only flushing late:\n{}",
        r.stderr
    );
    let resources = collector.resource_attributes_all();
    for worker_group_id in 0..WORKER_GROUPS {
        assert!(
            resources.iter().any(|resource| {
                resource.get("aiperf.worker_group.id") == Some(&worker_group_id.to_string())
            }),
            "collector missed live OTLP output from worker group {worker_group_id} on the \
             folded path: {resources:?}"
        );
    }

    // The merged report is still correct: folding is a memory strategy, not a
    // reduction in what the run measured.
    assert_eq!(
        r.artifacts.request_count(),
        f64::from(REQUESTS),
        "the folded merge must carry the authored budget with a live sink attached"
    );
}

/// Two profiling phases sharing `phase_kind == \"profiling\"` (distinct
/// `phase_index`/`phase_id`, produced by two named `phases:` entries both marked
/// `kind: profiling` in Config v2) must both appear as distinct series on the
/// coordinator phase counters.
///
/// `aiperf.phase.index`/`.id`/`.kind` are promised only on the coordinator's
/// `aiperf.timing.*` phase counters — not on the record-derived duration
/// histogram, whose attributes are deliberately limited to
/// `aiperf.benchmark_phase` (the coarse warmup/profiling role) plus
/// worker/model/operation/error dimensions. Confirmed empirically:
/// `RunCapture::snapshot_live`, which feeds
/// the retained (non-fold) path's live OTLP record, patches only `session_num`/
/// `admit_ns` — the coordinator-owned phase/session join happens later, only at
/// `RunCapture::finish` (used for the JSON/raw report). A per-record OTLP
/// histogram therefore never carries numeric phase attribution in this mode; this
/// test correctly asserts phase repetition on `aiperf.timing.requests.completed`
/// instead, which is fed by `LivePhaseSnapshot`s the coordinator emits per phase.
#[tokio::test]
async fn test_otel_export_streams_repeated_phase_kind_across_two_phases() {
    const REQUESTS_PER_PHASE: u32 = 10;

    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {}\n\
        \x20   prompts:\n\
        \x20     isl: 8\n\
        \x20     osl: 4\n\
        \x20 phases:\n\
        \x20   - name: profiling-a\n\
        \x20     kind: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {REQUESTS_PER_PHASE}\n\
        \x20     concurrency: 2\n\
        \x20   - name: profiling-b\n\
        \x20     kind: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {REQUESTS_PER_PHASE}\n\
        \x20     concurrency: 2\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 otel:\n\
        \x20   metricsUrl: \"{}/v1/metrics\"\n\
        \x20   maxBatchRecords: 2\n\
        \x20   flushIntervalSeconds: 1\n\
        \x20 runtime:\n\
        \x20   ui: none\n",
        h.mock.url,
        REQUESTS_PER_PHASE * 2,
        collector.url
    );
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let cfg_file = tmp.path().join("repeated_phase_kind.yaml");
    std::fs::write(&cfg_file, &config).expect("write config");

    // `--otel-max-batch-records`/`--otel-flush-interval-seconds` on the CLI would
    // be silently ignored here (config-projection reads OTLP settings exclusively
    // from `benchmark.otel`, never `flags.otel_*`), so those are authored in the
    // YAML above instead.
    let r = h.run(&format!(
        "--config {} --random-seed 42 --export-level raw --tokenizer builtin",
        cfg_file.display()
    ));
    assert!(
        r.success(),
        "two-profiling-phase config run failed: {}",
        r.stderr
    );

    // `aiperf.timing.requests.completed` is a coordinator phase counter (`Sum`,
    // monotonic), fed by per-phase `LivePhaseSnapshot`s — the metric where the
    // spec actually promises `aiperf.phase.index`/`.id`/`.kind` attribution.
    // `aiperf.phase.index` is int-typed (`key_value_int`), so `flatten()` (which
    // keeps only string-valued attributes) can't see it; read the raw `KeyValue`s.
    let metrics = collector.metrics();
    let mut triples: std::collections::BTreeSet<(i64, String)> = std::collections::BTreeSet::new();
    for (_, data) in metrics
        .iter()
        .filter(|(n, _)| n == "aiperf.timing.requests.completed")
    {
        let Data::Sum(sum) = data else {
            panic!("aiperf.timing.requests.completed must be a Sum, got {data:?}");
        };
        for point in &sum.data_points {
            let index = point.attributes.iter().find_map(|kv| match &kv.value {
                Some(AnyValue {
                    value: Some(AnyVal::IntValue(v)),
                }) if kv.key == "aiperf.phase.index" => Some(*v),
                _ => None,
            });
            let kind = flatten(&point.attributes).get("aiperf.phase.kind").cloned();
            if let (Some(index), Some(kind)) = (index, kind) {
                assert_eq!(
                    kind, "profiling",
                    "every phase in this config is kind: profiling, got {kind}"
                );
                triples.insert((index, kind));
            }
        }
    }
    assert!(
        triples.len() >= 2,
        "expected at least two distinct phase_index values sharing phase_kind == \
         profiling on aiperf.timing.requests.completed; got {triples:?}"
    );
}

/// Graph execution reaches the same live-streaming producer
/// seam every other execution path uses, so a `dag_jsonl` run with `--otel-url`
/// must stream real OTLP. Model-node failure is injected at the mock server
/// (see `test_otel_streams_failing_graph_model_node_as_typed_error`), not via
/// this fixture, which carries only well-formed turns.
const DAG_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/multi_root_single_turn.dag.jsonl"
);

/// Graph execution reaches the same live-streaming producer seam
/// every other execution path uses, so `dag_jsonl` ingress combined with
/// `--otel-url` streams real per-record OTLP rather than being refused.
#[tokio::test]
async fn test_otel_streams_dag_jsonl_graph_records() {
    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model test-chat-model --url {} --endpoint-type chat \
             --input-file {DAG_FIXTURE} --custom-dataset-type dag_jsonl \
             --num-conversations 6 --concurrency 3 --tokenizer builtin \
             --otel-url {} --ui none",
            h.mock.url, collector.url
        ),
        120,
    );
    assert!(r.success(), "graph run with live OTLP failed: {}", r.stderr);

    let metrics = collector.metrics();
    let (_, duration) = metrics
        .iter()
        .find(|(n, _)| n == "gen_ai.client.operation.duration")
        .unwrap_or_else(|| {
            panic!(
                "graph execution must stream per-record OTLP; collector saw {:?}",
                metrics.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>()
            )
        });
    let Data::Histogram(hist) = duration else {
        panic!("gen_ai.client.operation.duration must be a Histogram, got {duration:?}");
    };
    let recorded: u64 = hist.data_points.iter().map(|point| point.count).sum();
    assert!(
        recorded >= 6,
        "expected at least one streamed point per graph session, got {recorded}: {:?}",
        hist.data_points
    );
}

/// A failing model node inside a graph run must surface through the
/// same `GraphExecutionEvent::Record` ingress as a typed errored point, not be
/// dropped from export.
///
/// A graph run's failure policy is `OnFailure::Abort` with no authoring knob, so
/// the failing node aborts the run and the live stream is abandoned rather than
/// drained. The failing record therefore has to reach the collector through a
/// live flush while the run is still up: `--otel-max-batch-records 1` exports
/// each accepted record on its own batch, which is exactly the delivery the live
/// path exists to provide.
#[tokio::test]
async fn test_otel_streams_failing_graph_model_node_as_typed_error() {
    let mut cfg = MockServerConfig::default();
    // 100%, not 50%: at 50% a `None` seed (OS entropy) has a 2^-6 chance of
    // injecting zero errors across 6 turns, flipping the run's outcome and
    // flaking this assertion.
    cfg.error_rate = 100.0;
    cfg.error_status_codes = vec![500];

    let collector = OtelCollector::start();
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_timeout(
        &format!(
            "--model test-chat-model --url {} --endpoint-type chat \
             --input-file {DAG_FIXTURE} --custom-dataset-type dag_jsonl \
             --num-conversations 6 --concurrency 3 --tokenizer builtin \
             --otel-url {} --otel-max-batch-records 1 \
             --otel-flush-interval-seconds 0.1 --ui none",
            h.mock.url, collector.url
        ),
        120,
    );
    assert!(
        !r.success(),
        "a failing graph model node aborts the run under the graph failure \
         policy; run unexpectedly succeeded: {}",
        r.stdout
    );

    let metrics = collector.metrics();
    let saw_typed_error = metrics
        .iter()
        .filter(|(n, _)| n == "gen_ai.client.operation.duration")
        .filter_map(|(_, data)| match data {
            Data::Histogram(hist) => Some(hist),
            _ => None,
        })
        .flat_map(|hist| hist.data_points.iter())
        .filter(|point| {
            point.attributes.iter().any(|kv| {
                kv.key == "aiperf.has_error"
                    && matches!(
                        kv.value,
                        Some(AnyValue {
                            value: Some(AnyVal::BoolValue(true)),
                        })
                    )
            })
        })
        .any(|point| {
            flatten(&point.attributes)
                .get("error.type")
                .is_some_and(|error_type| !error_type.is_empty())
        });
    assert!(
        saw_typed_error,
        "the failing graph model node must reach the collector as a point with \
         aiperf.has_error=true and a typed error.type; collector saw {:?}; \
         stderr: {}",
        metrics.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        r.stderr
    );
}

/// A deliberately blocked collector makes the native OTLP service await its first
/// HTTP response while worker lanes continue to emit. With one slot per producer,
/// those later records must be evicted, and shutdown accounting must retain exact
/// conservation: every accepted event is either aggregated, evicted, or abandoned
/// before release, and every projected event is either accepted or rejected at the
/// collector-closed boundary.
#[tokio::test]
async fn test_otel_export_accounts_for_real_buffer_overflow() {
    const REQUESTS: u32 = 60;

    let collector =
        OtelCollector::start_with_response_delay(Some(std::time::Duration::from_secs(1)));
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count {REQUESTS} --concurrency 10 --workers-max 2 \
             --tokenizer builtin --otel-url {} --otel-max-batch-records 1 \
             --otel-buffer-capacity 3 --otel-flush-interval-seconds 30 --ui none",
        h.mock.url, collector.url
    ));
    assert!(
        r.success(),
        "a forced-overflow run must still complete successfully (loss is \
         accounted, not fatal): {}",
        r.stderr
    );

    let output = r.output();
    let field = |name: &str| -> u64 {
        let pattern = format!("{name}=");
        output
            .lines()
            .find_map(|line| {
                line.find(&pattern).map(|start| {
                    let rest = &line[start + pattern.len()..];
                    let end = rest.find(' ').unwrap_or(rest.len());
                    rest[..end]
                        .parse::<u64>()
                        .unwrap_or_else(|e| panic!("parse {name} in {line:?}: {e}"))
                })
            })
            .unwrap_or_else(|| {
                panic!(
                    "no shutdown telemetry-loss line carrying {name}= found in the output: {output}"
                )
            })
    };

    let projected_events = field("projected_events");
    let queue_accepted_events = field("queue_accepted_events");
    let queue_evicted_events = field("queue_evicted_events");
    let closed_rejected_events = field("closed_rejected_events");
    let aggregated_events = field("aggregated_events");
    let abandoned_before_release = field("abandoned_before_release");
    let delivered_batches = field("delivered_batches");

    assert!(
        queue_evicted_events > 0,
        "a buffer capacity of 3 against {REQUESTS} requests at concurrency 10 must \
         force at least one real eviction; stderr: {}",
        r.stderr
    );
    assert!(
        delivered_batches >= 1,
        "at least one batch must still be delivered despite overflow; stderr: {}",
        r.stderr
    );
    assert_eq!(
        queue_accepted_events,
        aggregated_events + queue_evicted_events + abandoned_before_release,
        "conservation violated: every accepted event must be aggregated, evicted, \
         or abandoned before release; stderr: {}",
        r.stderr
    );
    assert_eq!(
        projected_events,
        queue_accepted_events + closed_rejected_events,
        "conservation violated: every projected event must be accepted or rejected \
         at the collector-closed boundary; stderr: {}",
        r.stderr
    );
}

/// Native live OTLP is incompatible with virtual-clock (`--dry-run`) execution and
/// must refuse before any dataset, transport, or artifact side effect — never
/// silently drop the exporter and run anyway.
#[tokio::test]
async fn test_otel_refuses_virtual_clock_dry_run_before_effects() {
    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --dry-run --endpoint-type chat --streaming \
             --request-count 4 --tokenizer builtin --otel-url {} --ui none",
        collector.url
    ));
    assert!(
        !r.success(),
        "a virtual-clock (--dry-run) run with --otel-url must refuse, not silently \
         succeed with a no-op exporter"
    );
    assert!(
        collector.metrics().is_empty(),
        "a refused run must not have posted any OTLP metrics before failing"
    );
    let output = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        output.contains("native live OTLP does not support virtual-clock runs"),
        "the refusal must say why the run was refused: {output}"
    );
    assert!(
        output.contains("--dry-run-clock real"),
        "the refusal must name the real-clock remedy: {output}"
    );
}

/// A virtual-clock (`--dry-run`) run cannot drive a REST MLflow tracking
/// server: the sim driver advances time but never turns an IO reactor, so the
/// live request can never be answered. Live initialization is therefore
/// skipped up front with a diagnostic that names the remedy, instead of
/// sitting out the whole export deadline and then reporting a timeout for a
/// request that was never sent.
///
/// Skipping live streaming must not become silently dropping the exporter: the
/// final export still creates its run and delivers its metrics.
#[tokio::test]
async fn test_mlflow_live_is_skipped_on_virtual_clock_and_final_export_still_runs() {
    const REQUESTS: u32 = 4;

    let mlflow = FailingMlflowServer::start(MlflowFixtureMode::NonProxyArtifacts);
    let h = AIPerfHarness::new().await;
    let unavailable_python = h.artifact_path().join("python-must-not-run");
    let unavailable_python = unavailable_python.to_string_lossy().into_owned();
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --dry-run --endpoint-type chat --streaming \
             --request-count {REQUESTS} --tokenizer builtin \
             --mlflow-tracking-uri {} --mlflow-experiment virtual-clock-live-e2e \
             --mlflow-run-name virtual-clock-live-e2e --export-level raw --ui none",
            mlflow.url
        ),
        &[
            ("AIPERF_LOG", "warn"),
            ("AIPERF_PYTHON", &unavailable_python),
        ],
    );

    assert!(
        r.success(),
        "a virtual-clock run must not fail because live MLflow cannot be driven: {}",
        r.stderr
    );
    assert_no_python_fallback(&r, &unavailable_python);

    let output = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        output.contains("native MLflow live streaming is skipped on a virtual clock"),
        "the skip must be user-visible and name its reason: {output}"
    );
    assert!(
        output.contains("--dry-run-clock real"),
        "the diagnostic must name the real-clock remedy: {output}"
    );
    assert!(
        !output.contains("MLflow initialization timed out"),
        "a virtual-clock run must not report a timeout for a request it never sent: {output}"
    );

    assert!(
        mlflow
            .state
            .created_run
            .lock()
            .expect("failing MLflow run mutex")
            .is_some(),
        "skipping live streaming must not drop the final exporter's run creation"
    );
    assert!(
        !mlflow
            .state
            .batches
            .lock()
            .expect("failing MLflow batch mutex")
            .is_empty(),
        "skipping live streaming must not drop the final exporter's metrics"
    );
    let batches = mlflow
        .state
        .batches
        .lock()
        .expect("failing MLflow batch mutex")
        .clone();
    assert!(
        !batches.iter().any(is_live_batch),
        "a skipped live stream must not have logged any live.* batch: {batches:?}"
    );

    // The final export closes the run it created. `NonProxyArtifacts` reports
    // an `s3://` artifact URI, on which the exporter must skip uploads, so the
    // run's close — not an upload — is what proves the export finished.
    let updates = mlflow
        .state
        .updates
        .lock()
        .expect("failing MLflow update mutex")
        .clone();
    assert_eq!(
        updates.len(),
        1,
        "the final export must make exactly one terminal update: {updates:?}"
    );
    assert_eq!(
        updates[0]["run_id"].as_str(),
        Some("fault-run"),
        "the terminal update must target the final export's run: {updates:?}"
    );
    assert_eq!(
        updates[0]["status"].as_str(),
        Some("FINISHED"),
        "skipping live streaming must not leave the final export's run open: {updates:?}"
    );

    // The final export created its own run rather than reusing a live one.
    let metadata = read_mlflow_metadata(h.artifact_path());
    assert_eq!(
        metadata["reused_live_run"],
        serde_json::Value::Bool(false),
        "a skipped live stream leaves no live run for the final export to reuse: {metadata}"
    );
    assert_eq!(
        metadata["live_streaming"],
        serde_json::Value::Bool(false),
        "{metadata}"
    );
}

/// The remedy the virtual-clock skip names must actually work: a
/// `--dry-run --dry-run-clock real` run drives live MLflow. Live
/// initialization creates the run, and the final export reuses it rather than
/// creating a second one, which only happens when live streaming ran.
#[tokio::test]
async fn test_mlflow_live_streams_on_real_clock_dry_run() {
    const REQUESTS: u32 = 4;

    let mlflow = FailingMlflowServer::start(MlflowFixtureMode::NonProxyArtifacts);
    let h = AIPerfHarness::new().await;
    let unavailable_python = h.artifact_path().join("python-must-not-run");
    let unavailable_python = unavailable_python.to_string_lossy().into_owned();
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --dry-run --dry-run-clock real --endpoint-type chat \
             --streaming --request-count {REQUESTS} --tokenizer builtin \
             --mlflow-tracking-uri {} --mlflow-experiment real-clock-live-e2e \
             --mlflow-run-name real-clock-live-e2e --export-level raw --ui none",
            mlflow.url
        ),
        &[
            ("AIPERF_LOG", "warn"),
            ("AIPERF_PYTHON", &unavailable_python),
        ],
    );

    assert!(
        r.success(),
        "a real-clock dry run with live MLflow must succeed: {}",
        r.stderr
    );
    assert_no_python_fallback(&r, &unavailable_python);

    let output = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        !output.contains("native MLflow live streaming is skipped on a virtual clock"),
        "a real-clock dry run must not skip live MLflow: {output}"
    );
    assert!(
        !output.contains("MLflow initialization timed out"),
        "live MLflow must initialize on a real clock: {output}"
    );

    let metadata = read_mlflow_metadata(h.artifact_path());
    assert_eq!(
        metadata["run_id"].as_str(),
        Some("fault-run"),
        "the final metadata must identify the run live MLflow created: {metadata}"
    );
    assert_eq!(
        metadata["reused_live_run"],
        serde_json::Value::Bool(true),
        "the final export must reuse the run live MLflow created: {metadata}"
    );

    let updates = mlflow
        .state
        .updates
        .lock()
        .expect("failing MLflow update mutex")
        .clone();
    assert_eq!(
        updates.len(),
        1,
        "the reused run must be closed exactly once: {updates:?}"
    );
    assert_eq!(
        updates[0]["status"].as_str(),
        Some("FINISHED"),
        "the reused live run must finish after the final export: {updates:?}"
    );
}

/// `workers=1` (single co-located worker sink, no worker-group partitioning) with
/// exact folding disabled and `--sketch-metrics` enabled must still stream OTLP —
/// this is a materially different code path from the multi-worker distributed test
/// above, since it never touches worker-group partition or the exact fold path.
#[tokio::test]
async fn test_otel_export_streams_with_workers_one_and_sketch_metrics() {
    const REQUESTS: u32 = 10;

    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
                 --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
                 --request-count {REQUESTS} --concurrency 1 --workers-max 1 \
                 --sketch-metrics --tokenizer builtin --otel-url {} --ui none",
            h.mock.url, collector.url
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", "0")],
    );
    assert!(
        r.success(),
        "workers=1 + sketch-metrics run failed: {}",
        r.stderr
    );

    let metrics = collector.metrics();
    assert!(
        !metrics.is_empty(),
        "the collector received no OTLP metrics under workers=1 + sketch-metrics; \
         stderr: {}",
        r.stderr
    );
    let (_, duration) = metrics
        .iter()
        .find(|(n, _)| n == "gen_ai.client.operation.duration")
        .expect("duration metric present");
    let Data::Histogram(hist) = duration else {
        panic!("gen_ai.client.operation.duration must be a Histogram, got {duration:?}");
    };
    let total: u64 = hist.data_points.iter().map(|p| p.count).sum();
    assert!(
        total > 0,
        "duration histogram must have counted at least one request under sketch \
         mode: {hist:?}"
    );
}

/// A `file://` tracking URI must produce a FileStore tree MLflow itself can read.
///
/// The layout is asserted structurally — experiment `meta.yaml` naming the
/// experiment, a run dir with `metrics`/`params`/`tags`, a FINISHED run status, the
/// run name recorded as the `mlflow.runName` tag, and the metric-file
/// `<timestamp> <value> <step>` line shape, walking `metrics/` recursively so
/// `system/`-namespaced diagnostic keys are covered too.
#[tokio::test]
async fn test_mlflow_file_store_export_writes_a_readable_run() {
    const EXPERIMENT: &str = "aiperf-e2e";
    const RUN_NAME: &str = "e2e-file-store";

    let store = tempfile::tempdir().expect("mlflow store tempdir");
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --dry-run --dry-run-clock sim --endpoint-type chat --streaming \
         --dry-run-ttft-ms 20 --dry-run-itl-ms 5 --tokenizer builtin \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
         --request-count 4 --concurrency 1 \
         --mlflow-tracking-uri file://{} --mlflow-experiment {EXPERIMENT} \
         --mlflow-run-name {RUN_NAME} --mlflow-tag source:e2e --ui none",
        store.path().display()
    ));
    assert!(r.success(), "run failed: {}", r.stderr);

    let experiment = single_subdir(store.path(), "experiment");
    let exp_meta = read(&experiment.join("meta.yaml"));
    assert!(
        exp_meta.contains(&format!("name: {EXPERIMENT}")),
        "experiment meta.yaml must name the experiment: {exp_meta}"
    );

    let run = single_subdir(&experiment, "run");
    for sub in ["metrics", "params", "tags", "artifacts"] {
        assert!(
            run.join(sub).is_dir(),
            "FileStore run is missing the {sub}/ directory"
        );
    }

    let run_meta = read(&run.join("meta.yaml"));
    assert!(
        run_meta.contains("status: 3"),
        "run must be marked FINISHED (status 3): {run_meta}"
    );

    assert_eq!(read(&run.join("tags/mlflow.runName")).trim(), RUN_NAME);
    assert_eq!(read(&run.join("tags/source")).trim(), "e2e");

    let metrics = file_store_metrics(&run);
    assert!(
        !metrics.is_empty(),
        "no metric files written; an exporter that ran but emitted nothing would \
         otherwise leave this run green"
    );
    for (_, path) in &metrics {
        let line = read(path);
        let fields: Vec<&str> = line.trim().split(' ').collect();
        assert_eq!(
            fields.len(),
            3,
            "metric file {} must hold `<timestamp> <value> <step>`, got {line:?}",
            path.display()
        );
        assert!(
            fields[0].parse::<u64>().is_ok(),
            "metric timestamp must be an integer: {line:?}"
        );
        assert!(
            fields[1].parse::<f64>().is_ok_and(f64::is_finite),
            "metric value must be finite: {line:?}"
        );
    }

    // `params/` is deliberately not asserted non-empty: `MlflowExport::build`
    // hardcodes `params: BTreeMap::new()` and nothing ever inserts into it, so
    // the directory is created and left empty for every run. Asserting on it
    // would assert a gap, not a contract.
}

/// Post-run diagnostic metrics are grouped under `system/` in the exported
/// MLflow run, while the native report and the primary metrics keep their
/// bare names.
///
/// Anchors: a streaming run records `inter_chunk_latency`, which must export
/// as `system/inter_chunk_latency` (never bare); `time_to_first_token` stays
/// bare; the `aiperf.*` bookkeeping keys stay at the top level. Every other
/// emitted key must strip one optional `system/` prefix and one optional stat
/// suffix back to a metric in the committed native report, and a metric never
/// splits its stats across the two namespaces.
#[tokio::test]
async fn test_mlflow_file_store_groups_diagnostics_under_system() {
    const STAT_SUFFIXES: &[&str] = &[
        "min", "max", "std", "sum", "count", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95",
        "p99",
    ];

    let store = tempfile::tempdir().expect("mlflow store tempdir");
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --dry-run --dry-run-clock sim --endpoint-type chat --streaming \
         --dry-run-ttft-ms 20 --dry-run-itl-ms 5 --tokenizer builtin \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
         --request-count 4 --concurrency 1 \
         --mlflow-tracking-uri file://{} --mlflow-experiment aiperf-e2e-system \
         --mlflow-run-name system-metrics --ui none",
        store.path().display()
    ));
    assert!(r.success(), "run failed: {}", r.stderr);

    let native = r.artifacts.native_json();
    let native_metrics = native["metrics"].as_object().expect("native metrics map");
    assert!(
        native_metrics.contains_key("inter_chunk_latency"),
        "a streaming run must record inter_chunk_latency; native metrics: {:?}",
        native_metrics.keys().collect::<Vec<_>>()
    );
    assert!(
        native_metrics
            .keys()
            .all(|name| !name.starts_with("system/")),
        "the native report never prefixes its own metric names: {:?}",
        native_metrics.keys().collect::<Vec<_>>()
    );

    let experiment = single_subdir(store.path(), "experiment");
    let run = single_subdir(&experiment, "run");
    let metrics = file_store_metrics(&run);
    let keys: Vec<&str> = metrics.iter().map(|(key, _)| key.as_str()).collect();

    assert!(
        keys.contains(&"system/inter_chunk_latency"),
        "inter_chunk_latency is a diagnostic and must export under system/: {keys:?}"
    );
    assert!(
        !keys.contains(&"inter_chunk_latency"),
        "the bare diagnostic key must not also be emitted: {keys:?}"
    );
    assert!(
        keys.contains(&"time_to_first_token"),
        "primary metrics keep their bare names: {keys:?}"
    );
    assert!(
        keys.contains(&"aiperf.completed_requests"),
        "bookkeeping keys stay at the top level: {keys:?}"
    );

    let mut namespaces: BTreeMap<&str, bool> = BTreeMap::new();
    for key in keys.iter().filter(|key| !key.starts_with("aiperf.")) {
        let (prefixed, stripped) = match key.strip_prefix("system/") {
            Some(rest) => (true, rest),
            None => (false, *key),
        };
        let base = match stripped.rsplit_once('.') {
            Some((head, suffix)) if STAT_SUFFIXES.contains(&suffix) => head,
            _ => stripped,
        };
        assert!(
            native_metrics.contains_key(base),
            "exported key {key:?} must strip back to a native report metric, got {base:?}"
        );
        if let Some(previous) = namespaces.insert(base, prefixed) {
            assert_eq!(
                previous, prefixed,
                "{base} splits its stats across the bare and system/ namespaces: {keys:?}"
            );
        }
    }
    assert!(
        namespaces.values().any(|prefixed| *prefixed),
        "the export must contain at least one system/-namespaced metric: {keys:?}"
    );
    assert!(
        namespaces.values().any(|prefixed| !*prefixed),
        "the export must keep at least one primary metric bare: {keys:?}"
    );
}

/// The last logged value of one metric key in an MLflow FileStore tree.
///
/// FileStore appends `<timestamp> <value> <step>` lines to
/// `<experiment>/<run>/metrics/<key>`; the exporter logs each metric once, so
/// the single line's value field is the exported value.
fn mlflow_file_store_metric(store: &Path, key: &str) -> f64 {
    let experiment = single_subdir(store, "experiment");
    let run = single_subdir(&experiment, "run");
    let path = run.join("metrics").join(key);
    let contents = read(&path);
    let line = contents
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or_else(|| panic!("metric file {} is empty", path.display()));
    let fields: Vec<&str> = line.split_whitespace().collect();
    assert_eq!(
        fields.len(),
        3,
        "metric file {} must hold `<timestamp> <value> <step>` lines, got {line:?}",
        path.display()
    );
    fields[1]
        .parse::<f64>()
        .unwrap_or_else(|_| panic!("metric value must parse as f64: {line:?}"))
}

/// The aggregate-series value of a scalar metric in the native-v2 report.
///
/// `series[0]` is the unique unlabeled aggregate (`report_inference_series`
/// prepends exactly one). Returns `None` when the report dropped the metric
/// as absent, which is exactly what the report layer does for a genuinely
/// empty phase.
fn native_scalar(native: &Value, tag: &str) -> Option<f64> {
    native
        .pointer(&format!("/metrics/{tag}/series/0/stats/value"))
        .and_then(Value::as_f64)
}

/// The aggregate-series total of a counter metric in the native-v2 report,
/// `None` when the report dropped the counter as absent.
fn native_counter_total(native: &Value, tag: &str) -> Option<f64> {
    native
        .pointer(&format!("/metrics/{tag}/series/0/stats/total"))
        .and_then(Value::as_f64)
}

/// Mixed success+error run: `aiperf.completed_requests` is the profiling
/// phase's completed-record count (successes + errors), never the
/// success-only `request_count`.
#[tokio::test]
async fn test_mlflow_completed_requests_counts_errors_and_successes() {
    let store = tempfile::tempdir().expect("mlflow store tempdir");
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        error_rate: 50.0,
        error_status_codes: vec![503],
        ..MockServerConfig::default()
    })
    .await;

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 40 --concurrency 4 --workers-max 1 --random-seed 7 \
         --mlflow-tracking-uri file://{} --mlflow-experiment aiperf-e2e-completed-mixed \
         --mlflow-run-name mixed --ui none",
        h.mock.url,
        store.path().display()
    ));
    assert!(r.success(), "mixed run failed: {}", r.stderr);

    let native = r.artifacts.native_json();
    let completed = native_scalar(&native, "completed_request_count")
        .expect("completed_request_count must be present in the native report");
    let successes = native_counter_total(&native, "request_count")
        .expect("request_count must be present for a run with successes");
    let errors = native_counter_total(&native, "error_request_count")
        .expect("error_request_count must be present at error-rate 50");
    assert!(
        errors > 0.0 && successes > 0.0,
        "the seeded 50% error rate must yield a real mix (successes={successes}, errors={errors})"
    );
    assert_eq!(
        completed, 40.0,
        "every one of the 40 planned requests completed, as a success or an error"
    );
    assert_eq!(
        completed,
        successes + errors,
        "completed_request_count must be the phase record count: successes + errors"
    );

    let exported = mlflow_file_store_metric(store.path(), "aiperf.completed_requests");
    assert_eq!(
        exported, 40.0,
        "the exported count must be the authoritative phase count (40), not the \
         success-only request_count ({successes})"
    );
}

/// Error-only run: the oracle returns before `ExporterManager`, so the final
/// `aiperf.completed_requests` metric is not exported. The native diagnostic
/// report still retains the completed and errored request totals.
#[tokio::test]
async fn test_mlflow_error_only_run_follows_oracle_export_guard() {
    let store = tempfile::tempdir().expect("mlflow store tempdir");
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        error_rate: 100.0,
        error_status_codes: vec![503],
        ..MockServerConfig::default()
    })
    .await;

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 8 --concurrency 2 --workers-max 1 --random-seed 7 \
         --mlflow-tracking-uri file://{} --mlflow-experiment aiperf-e2e-completed-errors \
         --mlflow-run-name errors-only --ui none",
        h.mock.url,
        store.path().display()
    ));
    assert_eq!(
        r.exit_code, 1,
        "a 100% server-error run must exit 1; stdout: {}\nstderr: {}",
        r.stdout, r.stderr
    );

    let native = r.artifacts.native_json();
    let completed = native_scalar(&native, "completed_request_count")
        .expect("completed_request_count must be present for an error-only phase");
    let errors = native_counter_total(&native, "error_request_count")
        .expect("error_request_count must be present at error-rate 100");
    assert_eq!(errors, 8.0, "all eight requests are errors");
    assert_eq!(
        completed, 8.0,
        "completed_request_count counts errored records, not only successes"
    );
    assert_eq!(
        native_counter_total(&native, "request_count").unwrap_or(0.0),
        0.0,
        "no request succeeded"
    );

    let metric = store.path().join("**/metrics/aiperf.completed_requests");
    assert!(
        glob::glob(&metric.to_string_lossy())
            .expect("MLflow metric glob")
            .next()
            .is_none(),
        "an all-failed run must not export the final completed-request metric"
    );
}

/// SIGINT-cancelled partial run: the exported count is the records completed
/// before the interrupt and matches the committed native report exactly.
#[cfg(unix)]
#[tokio::test]
async fn test_mlflow_completed_requests_counts_a_cancelled_partial_run() {
    let store = tempfile::tempdir().expect("mlflow store tempdir");
    let h = AIPerfHarness::new().await;
    let r = run_profile_with_sigint(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --benchmark-duration 20 --concurrency 5 --random-seed 42 --osl 100 \
             --workers-max 1 --ui simple \
             --mlflow-tracking-uri file://{} --mlflow-experiment aiperf-e2e-completed-cancelled \
             --mlflow-run-name cancelled",
            h.mock.url,
            store.path().display()
        ),
        std::time::Duration::from_millis(250),
        3,
    );

    // A committed partial report follows the oracle's single-run
    // shutdown-reporting outcome (0 for a clean export); successful export
    // does not relabel cancellation as a generic failure.
    assert_eq!(
        r.exit_code, 0,
        "SIGINT should exit with the single-run reporting status\nstdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    assert!(
        r.artifacts.was_cancelled(),
        "was_cancelled must be set after SIGINT; exit_code={}\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let native = r.artifacts.native_json();
    let completed = native_scalar(&native, "completed_request_count")
        .expect("a cancelled-partial report must still carry completed_request_count");
    let successes = native_counter_total(&native, "request_count").unwrap_or(0.0);
    let errors = native_counter_total(&native, "error_request_count").unwrap_or(0.0);
    assert_eq!(
        completed,
        successes + errors,
        "completed_request_count must equal successes + errors for the partial phase"
    );
    assert!(
        completed >= 3.0,
        "at least the three observed mock completions must be counted, got {completed}"
    );

    let exported = mlflow_file_store_metric(store.path(), "aiperf.completed_requests");
    assert_eq!(
        exported, completed,
        "the MLflow value must be the committed cancelled-phase record count ({completed})"
    );
}

/// Spawn `aiperf profile <args>`, wait for the run to start and for
/// `required_completed` mock chat 200s, delay `sigint_delay`, then SIGINT the
/// public parent and collect the partial-artifact result.
///
/// Mirrors `test_ctrl_c_cancellation.rs`'s helper (e2e modules are per-file,
/// so it cannot be imported) so the MLflow file store written for the
/// cancelled run can be inspected.
#[cfg(unix)]
fn run_profile_with_sigint(
    h: &AIPerfHarness,
    profile_args: &str,
    sigint_delay: std::time::Duration,
    required_completed: u64,
) -> RunResult {
    use std::io::Read as _;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let bin = exec_binary();

    let mut full_args = vec!["profile".to_string()];
    for a in profile_args.split_whitespace() {
        full_args.push(a.to_string());
    }
    full_args.push("--artifact-dir".to_string());
    full_args.push(h.artifact_dir.path().display().to_string());
    full_args.push("--tokenizer".to_string());
    full_args.push(default_tokenizer());

    let mut cmd = Command::new(&bin);
    cmd.args(&full_args);
    cmd.env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn `{bin}`: {e}"));

    // Incremental capture permits waiting for profiling without blocking either pipe.
    let out_buf = Arc::new(Mutex::new(String::new()));
    let err_buf = Arc::new(Mutex::new(String::new()));

    let mut out_pipe = child.stdout.take().expect("child stdout");
    let mut err_pipe = child.stderr.take().expect("child stderr");

    let out_buf_t = Arc::clone(&out_buf);
    let out_thread = std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match out_pipe.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let s = String::from_utf8_lossy(&chunk[..n]);
                    out_buf_t.lock().unwrap().push_str(&s);
                }
            }
        }
    });
    let err_buf_t = Arc::clone(&err_buf);
    let err_thread = std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match err_pipe.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let s = String::from_utf8_lossy(&chunk[..n]);
                    err_buf_t.lock().unwrap().push_str(&s);
                }
            }
        }
    });

    // The hard deadline prevents a hung child from wedging the test.
    let hard_deadline = Instant::now() + Duration::from_secs(120);

    // Wait for the run to begin so the SIGINT lands mid-profiling.
    loop {
        let started = {
            let o = out_buf.lock().unwrap();
            let e = err_buf.lock().unwrap();
            o.matches("phase(s): [").count() + e.matches("phase(s): [").count()
        };
        if started >= 1
            || child.try_wait().expect("try_wait").is_some()
            || Instant::now() >= hard_deadline
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    let completed = h
        .mock
        .state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_TOTAL
        .with_label_values(&["/v1/chat/completions", "POST", "200"]);
    while completed.get() < required_completed {
        if child
            .try_wait()
            .expect("try_wait before productive SIGINT")
            .is_some()
            || Instant::now() >= hard_deadline
        {
            let _ = child.kill();
            let _ = child.wait();
            panic!("no completed mock requests before SIGINT");
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    std::thread::sleep(sigint_delay);

    {
        use nix::sys::signal::{Signal, kill};
        use nix::unistd::Pid;
        let _ = kill(Pid::from_raw(child.id() as i32), Signal::SIGINT);
    }

    let status = loop {
        match child.try_wait().expect("try_wait after SIGINT") {
            Some(s) => break s,
            None => {
                if Instant::now() >= hard_deadline {
                    let _ = child.kill();
                    break child.wait().expect("wait after SIGKILL");
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    };

    out_thread.join().ok();
    err_thread.join().ok();

    let stdout = Arc::try_unwrap(out_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default();
    let stderr = Arc::try_unwrap(err_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default();
    let exit_code = status.code().unwrap_or(-1);

    RunResult {
        exit_code,
        stdout,
        stderr,
        stdout_bytes: None,
        stderr_bytes: None,
        artifacts: ArtifactReader {
            dir: h.artifact_dir.path().to_path_buf(),
        },
    }
}

/// One profile can use the inference mock as all three observability servers,
/// simultaneously, with the native OTLP exporter and the native MLflow REST
/// exporter running side by side through the native public command.
///
/// This covers the product CLI projection as well as each exporter-to-server
/// boundary. Assertions inspect captured payloads, not merely process success.
///
/// `--wandb-sync-url` is resolved by the native command, and the captured
/// datastore upload below proves that its native execution reaches each
/// exporter boundary without relying on racy `/proc` sampling.
#[tokio::test]
async fn test_profile_exports_otel_mlflow_and_wandb_to_mock_server() {
    const REQUESTS: u32 = 4;

    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count {REQUESTS} --concurrency 2 --export-level raw \
             --tokenizer builtin \
             --otel-url {}/v1/metrics \
             --otel-resource-attributes deployment.environment=mock-e2e \
             --mlflow-tracking-uri {} --mlflow-experiment mock-e2e \
             --mlflow-run-name mock-profile --mlflow-tag source:mock \
             --wandb-project mock-project --wandb-entity mock-team \
             --wandb-run-name mock-profile --wandb-tag source:mock \
             --wandb-sync-url {}/api/wandb/runs --ui none",
            h.mock.url, h.mock.url, h.mock.url, h.mock.url
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", "0")],
    );
    assert!(r.success(), "run failed: {}", r.stderr);

    let otel = h.mock.state.observability.otel_metrics();
    assert!(
        !otel.is_empty(),
        "expected at least one live OTLP export, stderr: {}",
        r.stderr
    );
    let request = ExportMetricsServiceRequest::decode(
        otel.last().expect("non-empty OTLP export list").as_slice(),
    )
    .expect("decode latest captured OTLP snapshot");
    let metrics: Vec<_> = request
        .resource_metrics
        .into_iter()
        .flat_map(|resource| resource.scope_metrics)
        .flat_map(|scope| scope.metrics)
        .collect();
    let duration = metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.operation.duration")
        .expect("captured OTLP duration histogram");
    let Data::Histogram(histogram) = duration.data.as_ref().expect("duration data") else {
        panic!("duration metric is not a histogram");
    };
    assert_eq!(
        histogram
            .data_points
            .iter()
            .map(|point| point.count)
            .sum::<u64>(),
        u64::from(REQUESTS)
    );

    let mlflow = h.mock.state.observability.mlflow_requests();
    for route in [
        "experiments/create",
        "runs/create",
        "runs/log-batch",
        "runs/update",
    ] {
        assert!(
            mlflow.iter().any(|request| request.route == route),
            "missing MLflow {route}; captured: {mlflow:?}"
        );
    }
    let batch = mlflow
        .iter()
        .find(|request| request.route == "runs/log-batch")
        .expect("MLflow batch");
    assert!(
        batch.body["metrics"]
            .as_array()
            .is_some_and(|metrics| !metrics.is_empty()),
        "MLflow batch carried no metrics: {:?}",
        batch.body
    );
    assert!(
        h.mock
            .state
            .observability
            .mlflow_artifacts()
            .iter()
            .any(|artifact| !artifact.body.is_empty()),
        "MLflow proxy received no artifacts"
    );

    let wandb = h.mock.state.observability.wandb_runs();
    assert_eq!(wandb.len(), 1, "expected one W&B datastore upload");
    assert_eq!(wandb[0].project, "mock-project");
    assert_eq!(wandb[0].entity.as_deref(), Some("mock-team"));
    assert!(
        wandb[0].body.starts_with(b":W&B"),
        "uploaded W&B datastore has an invalid header"
    );
}

/// The end-of-run summary's exported-file lines announce the MLflow
/// and W&B exporters exactly like the oracle — `MLflow Tracking Export
/// Metadata` naming `mlflow_export.json`, `Weights & Biases Run Upload`
/// naming the artifact directory itself, in the oracle's data-exporter plugin
/// order between the JSON export and the record lane. These two
/// `announced_files` arms (`aiperf-results`) are exercised live against a
/// tracking server.
#[tokio::test]
async fn test_mlflow_and_wandb_exports_are_announced_in_the_exit_summary() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count 4 --concurrency 2 --export-level raw \
             --tokenizer builtin \
             --mlflow-tracking-uri {} --mlflow-experiment mock-e2e \
             --mlflow-run-name mock-profile \
             --wandb-project mock-project --wandb-entity mock-team \
             --wandb-run-name mock-profile --wandb-sync-url {}/api/wandb/runs \
             --ui none",
            h.mock.url, h.mock.url, h.mock.url
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", "0")],
    );
    assert!(r.success(), "run failed: {}", r.stderr);

    // Both exports really reached the tracking fixture, so the announcements
    // describe live uploads, not dead config.
    assert!(
        !h.mock.state.observability.mlflow_requests().is_empty(),
        "MLflow export never reached the tracking fixture"
    );
    assert_eq!(
        h.mock.state.observability.wandb_runs().len(),
        1,
        "expected one W&B datastore upload"
    );

    let artifact_root = std::fs::canonicalize(h.artifact_path())
        .expect("canonicalize artifact dir")
        .display()
        .to_string();
    // The trailer hard-wraps a long line at the console width without
    // inserting anything (a long artifact root, e.g. a platform TMPDIR,
    // wraps mid-path), so path checks reconstruct the logical line by
    // dropping the wrap newlines.
    let flat = r.stdout.replace('\n', "");
    assert!(
        flat.contains(&format!(
            "MLflow Tracking Export Metadata: {artifact_root}/mlflow_export.json"
        )),
        "the MLflow line names the export metadata file:\n{}",
        r.stdout
    );
    assert!(
        // The oracle's W&B line prints the uploaded directory itself.
        flat.contains(&format!("Weights & Biases Run Upload: {artifact_root}")),
        "the W&B line names the artifact directory itself:\n{}",
        r.stdout
    );

    // Oracle data-exporter plugin order: CSV, JSON, MLflow, W&B, then the
    // record lane (Raw Records), all before the Log File trailer line.
    let order = |needle: &str| {
        r.stdout
            .find(needle)
            .unwrap_or_else(|| panic!("missing {needle:?}:\n{}", r.stdout))
    };
    let csv = order("CSV Export:");
    let json = order("JSON Export:");
    let mlflow = order("MLflow Tracking Export Metadata:");
    let wandb = order("Weights & Biases Run Upload:");
    let raw = order("Raw Records:");
    let log = order("Log File:");
    assert!(
        csv < json && json < mlflow && mlflow < wandb && wandb < raw && raw < log,
        "exported-file lines are out of oracle plugin order:\n{}",
        r.stdout
    );
}

/// The public native profile sends a table pointer, raw table media and two
/// committed artifacts through the SDK-shaped online mock, not the datastore sink.
#[tokio::test]
async fn test_wandb_online_cli_exports_correlated_table_and_versioned_artifacts() {
    let h = AIPerfHarness::new().await;
    let unavailable_python = h.artifact_path().join("python-must-not-run");
    let unavailable_python = unavailable_python.to_string_lossy().into_owned();
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count 4 --concurrency 2 --export-level raw --tokenizer builtin \
             --wandb-project e2e-project --wandb-entity e2e-team --wandb-online \
             --wandb-run-name native-online --wandb-tag source:e2e --ui none",
            h.mock.url
        ),
        &[
            ("WANDB_BASE_URL", &h.mock.url),
            ("WANDB_API_KEY", "dummy-online-token"),
            ("AIPERF_PYTHON", &unavailable_python),
        ],
    );
    assert!(r.success(), "online profile failed: {}", r.stderr);
    assert!(
        !r.stderr.contains("dummy-online-token") && !r.stdout.contains("dummy-online-token"),
        "API key leaked in CLI output"
    );
    assert!(
        h.mock.state.observability.wandb_runs().is_empty(),
        "online mode must not use the AIPerf datastore receiver"
    );
    let events = h.mock.state.observability.wandb_events();
    let (run, entity, project) = events
        .iter()
        .find_map(|event| match event {
            WandbEvent::Graphql {
                operation,
                request,
                variables,
                response,
            } if operation == "UpsertBucket" => {
                assert_eq!(request["operationName"], "UpsertBucket");
                assert!(
                    request["query"]
                        .as_str()
                        .is_some_and(|query| query.contains("upsertBucket(input:"))
                );
                assert_eq!(request["variables"], *variables);
                assert!(
                    variables["config"]
                        .as_str()
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
                        .is_some_and(|v| v.is_object())
                );
                assert_eq!(
                    response["upsertBucket"]["bucket"]["project"]["name"],
                    "e2e-project"
                );
                assert_eq!(
                    response["upsertBucket"]["bucket"]["project"]["entity"]["name"],
                    "e2e-team"
                );
                Some((
                    response["upsertBucket"]["bucket"]["name"]
                        .as_str()
                        .unwrap()
                        .to_string(),
                    "e2e-team".to_string(),
                    "e2e-project".to_string(),
                ))
            }
            _ => None,
        })
        .expect("authenticated UpsertBucket captured");
    let mut table_media = None;
    let mut table_descriptor = None;
    let mut table_artifact_refs = None;
    let mut artifact_types = std::collections::BTreeSet::new();
    let mut committed = std::collections::BTreeSet::new();
    let mut manifests = BTreeMap::new();
    let mut artifact_files = BTreeMap::new();
    let mut uploaded_artifact_files = BTreeMap::new();
    let mut exit_index = None;
    for (index, event) in events.iter().enumerate() {
        match event {
            WandbEvent::Graphql {
                operation,
                variables,
                response,
                ..
            } if operation == "CreateArtifact" => {
                assert_eq!(variables["input"]["entityName"], entity);
                assert_eq!(variables["input"]["projectName"], project);
                assert_eq!(variables["input"]["runName"], run);
                let kind = variables["input"]["artifactTypeName"].as_str().unwrap();
                let id = response["createArtifact"]["artifact"]["id"]
                    .as_str()
                    .unwrap();
                assert_eq!(response["createArtifact"]["artifact"]["state"], "PENDING");
                if kind == "run_table" {
                    table_artifact_refs = Some((
                        variables["input"]["clientID"].as_str().unwrap().to_string(),
                        variables["input"]["sequenceClientID"]
                            .as_str()
                            .unwrap()
                            .to_string(),
                    ));
                }
                assert!(artifact_types.insert((kind.to_string(), id.to_string())));
            }
            WandbEvent::Graphql {
                operation,
                variables,
                ..
            } if operation == "CreateArtifactFiles" => {
                for entry in variables["input"]["artifactFiles"].as_array().unwrap() {
                    artifact_files.insert(
                        (
                            entry["artifactID"].as_str().unwrap().to_string(),
                            entry["name"].as_str().unwrap().to_string(),
                        ),
                        entry["md5"].as_str().unwrap().to_string(),
                    );
                }
            }
            WandbEvent::Graphql {
                operation,
                variables,
                ..
            } if operation == "CommitArtifact" => {
                assert!(committed.insert(variables["artifactID"].as_str().unwrap().to_string()));
            }
            WandbEvent::Upload {
                kind:
                    WandbUploadKind::RunFile {
                        entity: e,
                        project: p,
                        run: id,
                        name,
                    },
                body,
            } => {
                assert_eq!((e, p, id), (&entity, &project, &run));
                if name.ends_with(".table.json") {
                    table_media = Some((name.clone(), body.clone()));
                }
            }
            WandbEvent::Upload {
                kind: WandbUploadKind::ArtifactFile { artifact_id, name },
                body,
            } => {
                assert!(artifact_files.contains_key(&(artifact_id.clone(), name.clone())));
                if name == "profile_export_aiperf.json" {
                    assert_eq!(
                        *body,
                        std::fs::read(h.artifact_path().join(name))
                            .expect("local exported report bytes")
                    );
                }
                uploaded_artifact_files.insert((artifact_id.clone(), name.clone()), body.clone());
            }
            WandbEvent::Upload {
                kind: WandbUploadKind::Manifest { artifact_id },
                body,
            } => {
                let value: serde_json::Value = serde_json::from_slice(body).expect("manifest JSON");
                assert_eq!(value["version"], 1);
                for (name, entry) in value["contents"].as_object().unwrap() {
                    assert_eq!(
                        entry["digest"],
                        artifact_files[&(artifact_id.clone(), name.clone())]
                    );
                    assert_eq!(entry["birthArtifactID"], artifact_id.as_str());
                    let raw = &uploaded_artifact_files[&(artifact_id.clone(), name.clone())];
                    assert_eq!(entry["size"], raw.len());
                }
                manifests.insert(artifact_id.clone(), (index, value));
            }
            WandbEvent::FileStream {
                entity: e,
                project: p,
                run: id,
                body,
            } => {
                assert_eq!((e, p, id), (&entity, &project, &run));
                if let Some(history) = body["files"]["wandb-history.jsonl"]["content"].as_array() {
                    let line: serde_json::Value =
                        serde_json::from_str(history[0].as_str().unwrap())
                            .expect("history JSON line");
                    table_descriptor = Some(line["summary_metrics"].clone());
                }
                if body["complete"] == true {
                    assert_eq!(body["exitcode"], 0);
                    exit_index = Some(index);
                }
            }
            _ => (),
        }
    }
    assert_eq!(
        artifact_types.len(),
        2,
        "implicit run_table and explicit aiperf-run required: {events:?}"
    );
    assert!(artifact_types.iter().any(|(kind, _)| kind == "run_table"));
    assert!(artifact_types.iter().any(|(kind, _)| kind == "aiperf-run"));
    let (path, bytes) = table_media.expect("table media raw upload");
    let table: serde_json::Value = serde_json::from_slice(&bytes).expect("table media JSON");
    assert_eq!(table["columns"][0], "Metric");
    assert!(
        table["data"]
            .as_array()
            .is_some_and(|rows| !rows.is_empty())
    );
    let descriptor = table_descriptor.expect("history table descriptor");
    assert_eq!(descriptor["_type"], "table-file");
    assert_eq!(descriptor["path"], path);
    assert_eq!(
        descriptor["sha256"],
        format!("{:x}", Sha256::digest(&bytes))
    );
    assert_eq!(descriptor["size"], bytes.len());
    assert_eq!(descriptor["nrows"], table["data"].as_array().unwrap().len());
    assert_eq!(
        descriptor["ncols"],
        table["columns"].as_array().unwrap().len()
    );
    let (client_id, sequence_client_id) = table_artifact_refs.expect("run_table client ids");
    assert_eq!(
        descriptor["artifact_path"],
        format!("wandb-client-artifact://{client_id}/summary_metrics.table.json")
    );
    assert_eq!(
        descriptor["_latest_artifact_path"],
        format!("wandb-client-artifact://{sequence_client_id}:latest/summary_metrics.table.json")
    );
    let exit = exit_index.expect("terminal file stream");
    let artifacts = h.mock.state.observability.wandb_artifacts();
    assert_eq!(artifacts.len(), 2);
    for (kind, id) in artifact_types {
        assert!(committed.contains(&id));
        let (manifest_index, manifest) = manifests.get(&id).expect("artifact manifest upload");
        assert!(*manifest_index < exit);
        if kind == "run_table" {
            let artifact_table_bytes =
                &uploaded_artifact_files[&(id.clone(), "summary_metrics.table.json".to_string())];
            let artifact_table: serde_json::Value =
                serde_json::from_slice(artifact_table_bytes).expect("run_table JSON");
            assert_eq!(artifact_table["_type"], "table");
            assert_eq!(artifact_table["columns"], table["columns"]);
            assert_eq!(artifact_table["data"], table["data"]);
            assert_eq!(artifact_table["nrows"], descriptor["nrows"]);
            assert_eq!(artifact_table["ncols"], descriptor["ncols"]);
            assert_eq!(
                manifest["contents"]["summary_metrics.table.json"]["size"],
                artifact_table_bytes.len()
            );
        } else {
            assert_eq!(kind, "aiperf-run");
            assert!(
                manifest["contents"]
                    .get("profile_export_aiperf.json")
                    .is_some(),
                "selected native report absent"
            );
        }
        let artifact = artifacts
            .iter()
            .find(|artifact| artifact.id == id)
            .expect("server-assigned artifact");
        assert_eq!(artifact.artifact_type, kind);
        assert_eq!(artifact.version, 0);
        assert!(artifact.committed);
        assert_eq!(
            (&artifact.entity, &artifact.project, &artifact.run),
            (&entity, &project, &run)
        );
    }
}

#[tokio::test]
async fn test_wandb_online_authored_config_reaches_mock_artifact_commit() {
    let h = AIPerfHarness::new().await;
    let config = format!(
        r#"schemaVersion: "2.0"
benchmark:
  model: {DEFAULT_MODEL}
  endpoint:
    url: {url}
    type: chat
    streaming: true
  dataset:
    type: synthetic
    entries: 2
    prompts:
      isl: 8
      osl: 4
  phases:
    type: concurrency
    concurrency: 1
    requests: 2
  wandb:
    project: authored-e2e
    entity: e2e-team
    online: true
    runName: authored-online
"#,
        url = h.mock.url
    );
    let dir = tempfile::TempDir::new().expect("config directory");
    let path = dir.path().join("wandb.yaml");
    std::fs::write(&path, config).expect("write authored config");
    let r = h.run_env(
        &format!(
            "--config {} --tokenizer builtin --export-level raw --ui none",
            path.display()
        ),
        &[
            ("WANDB_BASE_URL", &h.mock.url),
            ("WANDB_API_KEY", "dummy-authored-token"),
        ],
    );
    assert!(r.success(), "authored online profile failed: {}", r.stderr);
    assert!(
        !r.stderr.contains("dummy-authored-token") && !r.stdout.contains("dummy-authored-token"),
        "API key leaked in CLI output"
    );
    let events = h.mock.state.observability.wandb_events();
    assert!(events.iter().any(|event| matches!(
        event,
        WandbEvent::Graphql { operation, variables, .. }
            if operation == "UpsertBucket"
                && variables["project"] == "authored-e2e"
                && variables["entity"] == "e2e-team"
    )));
    let commits = events
        .iter()
        .filter(|event| matches!(event, WandbEvent::Graphql { operation, .. } if operation == "CommitArtifact"))
        .count();
    assert_eq!(commits, 2, "typed table and explicit bundle must commit");
    assert!(events.iter().any(|event| matches!(
        event,
        WandbEvent::FileStream { body, .. } if body["complete"] == true && body["exitcode"] == 0
    )));
}

/// An injected mutation failure leaves a readable local benchmark report, but
/// cannot report a successful online upload or leak the dummy credential.
#[tokio::test]
async fn test_wandb_online_cli_failure_is_redacted_and_offline_stays_local() {
    let h = AIPerfHarness::new().await;
    h.mock
        .state
        .observability
        .fail_next_wandb("CreateRunFiles", StatusCode::SERVICE_UNAVAILABLE);
    let args = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
        --synthetic-input-tokens-mean 8 --output-tokens-mean 4 --request-count 4 \
        --concurrency 2 --tokenizer builtin --wandb-project e2e-project \
        --wandb-entity e2e-team --wandb-online --ui none",
        h.mock.url
    );
    let result = h.run_env(
        &args,
        &[
            ("WANDB_BASE_URL", &h.mock.url),
            ("WANDB_API_KEY", "dummy-online-token"),
            ("AIPERF_LOG", "warn"),
        ],
    );
    assert!(
        result.success(),
        "the committed benchmark must survive an advisory online sink failure: {}",
        result.stderr
    );
    assert!(
        result.artifacts.native_json().is_object(),
        "benchmark report must remain readable"
    );
    assert!(
        !result.stderr.contains("dummy-online-token")
            && !result.stdout.contains("dummy-online-token"),
        "secret leaked in failure diagnostics"
    );
    assert!(h.mock.state.observability.wandb_events().iter().any(|event|
        matches!(event, WandbEvent::FileStream { body, .. } if body["complete"] == true && body["exitcode"] == 1)),
        "failed initialized upload must not exit as successful");
    assert!(!h.mock.state.observability.wandb_events().iter().any(|event|
        matches!(event, WandbEvent::FileStream { body, .. } if body["complete"] == true && body["exitcode"] == 0)));
    assert!(
        h.mock
            .state
            .observability
            .wandb_artifacts()
            .iter()
            .any(|artifact| artifact.artifact_type == "run_table" && artifact.committed)
    );
    let offline = AIPerfHarness::new().await;
    let result = offline.run_env(
        &args.replace(" --wandb-online", ""),
        &[
            ("WANDB_BASE_URL", &offline.mock.url),
            ("WANDB_API_KEY", "dummy-online-token"),
        ],
    );
    assert!(
        result.success(),
        "offline default regressed: {}",
        result.stderr
    );
    assert!(
        offline.mock.state.observability.wandb_events().is_empty(),
        "offline mode made online API calls"
    );
}

/// Post-run metric files under a FileStore run's `metrics/` tree as
/// `(key, path)` pairs, recursing into namespace directories: a
/// `system/foo.p95` key lives at `metrics/system/foo.p95`. The `live.*`
/// streaming surface is excluded: those files legitimately accumulate one
/// point per emission (a long enough run fails any single-line shape check)
/// and are covered by the dedicated live-streaming assertions, while the
/// post-run payload writes exactly one point per key.
fn file_store_metrics(run: &Path) -> Vec<(String, PathBuf)> {
    let root = run.join("metrics");
    let mut metrics = Vec::new();
    collect_file_store_metrics(&root, &root, &mut metrics);
    metrics.retain(|(key, _)| !key.starts_with("live."));
    metrics.sort();
    metrics
}

fn collect_file_store_metrics(root: &Path, dir: &Path, metrics: &mut Vec<(String, PathBuf)>) {
    for entry in std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
        .flatten()
    {
        let path = entry.path();
        if path.is_dir() {
            collect_file_store_metrics(root, &path, metrics);
        } else {
            let key = path
                .strip_prefix(root)
                .expect("metric file is under the metrics root")
                .to_str()
                .expect("metric key is UTF-8")
                .replace(std::path::MAIN_SEPARATOR, "/");
            metrics.push((key, path));
        }
    }
}

/// The single non-hidden child directory of `parent`, or a failure naming `label`.
fn single_subdir(parent: &Path, label: &str) -> PathBuf {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(parent)
        .unwrap_or_else(|e| panic!("read {} for {label}: {e}", parent.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
        })
        .collect();
    dirs.sort();
    assert_eq!(
        dirs.len(),
        1,
        "expected exactly one {label} directory under {}, got {dirs:?}",
        parent.display()
    );
    dirs.pop().expect("one directory")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// A slow, rate-limited run must post at least one OTLP export while the
/// `aiperf` subprocess is still in progress, mirroring the oracle's
/// background-polling shape: the profile runs on its own thread while this
/// thread polls the collector. `stream::OtelStreamService` flushes on a
/// default 2s cadence (`export-otel/src/stream.rs`), well inside this run's
/// ~10s duration at `--request-count 40 --concurrency 1 --request-rate 4`.
#[tokio::test]
async fn test_otel_live_export_before_completion() {
    const REQUESTS: u32 = 40;

    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let args = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
         --request-count {REQUESTS} --concurrency 1 --request-rate 4 \
         --otel-url {} --ui none",
        h.mock.url, collector.url
    );

    let result = std::thread::scope(|scope| {
        let handle = scope.spawn(|| h.run_timeout(&args, 120));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut mid_run_export_seen = false;
        while std::time::Instant::now() < deadline && !handle.is_finished() {
            if !collector.metrics().is_empty() {
                mid_run_export_seen = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }

        let result = handle.join().expect("profile thread panicked");
        assert!(
            mid_run_export_seen,
            "no OTLP export was received while the run was still in progress \
             (run finished: {}); stderr: {}",
            result.success(),
            result.stderr
        );
        result
    });

    assert!(result.success(), "run failed: {}", result.stderr);
}

/// A native MLflow-only profile creates its FileStore run before dispatch,
/// repeatedly appends ordered `live.*` points while the public CLI child is
/// still running, then finalizes that exact run after the authoritative report
/// exists. The unavailable interpreter proves this path cannot fall back to a
/// Python live-streaming worker.
#[tokio::test]
async fn test_mlflow_file_store_streams_one_native_run_before_completion() {
    const EXPERIMENT: &str = "aiperf-e2e-live";
    const RUN_NAME: &str = "e2e-live-correctness";
    const REQUESTS: u32 = 48;

    let store = tempfile::tempdir().expect("mlflow store tempdir");
    let h = AIPerfHarness::new().await;
    let unavailable_python = h.artifact_path().join("python-must-not-run");
    let unavailable_python = unavailable_python.to_string_lossy().into_owned();
    let mut running = h.spawn_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
         --request-count {REQUESTS} --concurrency 1 --request-rate 4 \
         --mlflow-tracking-uri file://{} --mlflow-experiment {EXPERIMENT} \
         --mlflow-run-name {RUN_NAME} --mlflow-tag owner:aiperf-ci --mlflow-tag env:integ \
         --mlflow-artifact-glob profile_export_aiperf.json --export-level raw --ui none",
            h.mock.url,
            store.path().display()
        ),
        &[("AIPERF_PYTHON", &unavailable_python)],
    );

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(45);
    let mut saw_live_run_before_completion = false;
    while std::time::Instant::now() < deadline {
        let runs = file_store_run_dirs(store.path());
        let metadata_path = h.artifact_path().join("mlflow_export.json");
        let live_run_ready = if runs.len() == 1 && metadata_path.is_file() {
            let run = &runs[0];
            let meta = read(&run.join("meta.yaml"));
            let metadata = read_mlflow_metadata(h.artifact_path());
            meta.contains("status: 1")
                && metadata["run_id"]
                    .as_str()
                    .is_some_and(|run_id| run.file_name().is_some_and(|name| name == run_id))
                && has_ordered_repeated_live_points(run)
        } else {
            false
        };
        let exited = running.try_wait().expect("poll profile child");
        if live_run_ready && exited.is_none() {
            saw_live_run_before_completion = true;
            break;
        }
        if exited.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }

    let r = running.finish();
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_no_python_fallback(&r, &unavailable_python);
    assert!(
        saw_live_run_before_completion,
        "MLflow never exposed one RUNNING FileStore run with repeated ordered live.* \
         points while the native profile child was still alive; stderr: {}",
        r.stderr
    );

    let runs = file_store_run_dirs(store.path());
    assert_eq!(
        runs.len(),
        1,
        "live and final MLflow export must reuse one FileStore run, got {runs:?}"
    );
    let run = &runs[0];

    assert_eq!(read(&run.join("tags/owner")).trim(), "aiperf-ci");
    assert_eq!(read(&run.join("tags/env")).trim(), "integ");
    assert!(
        !std::fs::read_dir(run.join("params"))
            .expect("read final params")
            .flatten()
            .collect::<Vec<_>>()
            .is_empty(),
        "final export must attach reproducibility parameters to the live run"
    );
    assert!(
        has_non_live_file_store_metric(run),
        "final export must attach at least one non-live.* summary metric to the live run"
    );
    assert!(
        read(&run.join("meta.yaml")).contains("status: 3"),
        "the reused FileStore run must finish after final export"
    );

    let metadata_path = h.artifact_path().join("mlflow_export.json");
    let metadata = read_mlflow_metadata(h.artifact_path());
    assert!(
        metadata["reused_live_run"] == serde_json::Value::Bool(true),
        "final metadata must record reuse of the live run: {metadata}"
    );
    assert!(
        metadata["metric_keys"]
            .as_array()
            .is_some_and(|keys| !keys.is_empty())
            && metadata["param_keys"]
                .as_array()
                .is_some_and(|keys| !keys.is_empty())
            && metadata["tag_keys"]
                .as_array()
                .is_some_and(|keys| keys.iter().any(|key| key == "owner")),
        "final metadata must describe final metrics, params, and tags: {metadata}"
    );
    let run_dir_name = run
        .file_name()
        .and_then(|n| n.to_str())
        .expect("run dir has a name")
        .to_owned();
    assert_eq!(
        metadata["run_id"].as_str(),
        Some(run_dir_name.as_str()),
        "metadata must identify the same FileStore run"
    );
    assert_eq!(
        std::fs::read(run.join("artifacts/exports/mlflow_export.json"))
            .expect("read uploaded FileStore metadata"),
        std::fs::read(&metadata_path).expect("read final metadata"),
        "the FileStore artifact must be the final metadata bytes"
    );
}

/// The native HTTP MLflow client creates one experiment/run lifecycle and
/// sends several live batches before profile completion, followed by its final
/// summary batch, proxy artifact upload, metadata upload, and terminal status
/// update for that same run.
#[tokio::test]
async fn test_mlflow_http_streams_and_finalizes_one_native_run() {
    const EXPERIMENT: &str = "aiperf-http-live";
    const RUN_NAME: &str = "e2e-http-live";
    const REQUESTS: u32 = 48;

    let h = AIPerfHarness::new().await;
    let unavailable_python = h.artifact_path().join("python-must-not-run");
    let unavailable_python = unavailable_python.to_string_lossy().into_owned();
    let mut running = h.spawn_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count {REQUESTS} --concurrency 1 --request-rate 4 \
             --mlflow-tracking-uri {} --mlflow-experiment {EXPERIMENT} \
             --mlflow-run-name {RUN_NAME} --mlflow-tag owner:aiperf-ci \
             --mlflow-artifact-glob profile_export_aiperf.json --export-level raw --ui none",
            h.mock.url, h.mock.url
        ),
        &[("AIPERF_PYTHON", &unavailable_python)],
    );

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(45);
    let mut saw_repeated_live_batches_before_completion = false;
    while std::time::Instant::now() < deadline {
        let requests = h.mock.state.observability.mlflow_requests();
        let created_run_id = requests
            .iter()
            .find(|request| request.route == "runs/create")
            .and_then(|request| request.response_body["run"]["info"]["run_id"].as_str());
        let live_batch_count = requests
            .iter()
            .filter(|request| request.route == "runs/log-batch")
            .filter(|request| request.body["run_id"].as_str() == created_run_id)
            .filter(|request| is_live_batch(&request.body))
            .count();
        let live_batches_ready = created_run_id.is_some()
            && requests
                .iter()
                .filter(|request| request.route == "experiments/create")
                .count()
                == 1
            && requests
                .iter()
                .filter(|request| request.route == "runs/create")
                .count()
                == 1
            && live_batch_count >= 2;
        let exited = running.try_wait().expect("poll profile child");
        if live_batches_ready && exited.is_none() {
            saw_repeated_live_batches_before_completion = true;
            break;
        }
        if exited.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }

    let r = running.finish();
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_no_python_fallback(&r, &unavailable_python);
    assert!(
        saw_repeated_live_batches_before_completion,
        "MLflow never received repeated live runs/log-batch calls while the native \
         profile child was still alive; stderr: {}",
        r.stderr
    );

    let requests = h.mock.state.observability.mlflow_requests();
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.route == "experiments/create")
            .count(),
        1,
        "expected one MLflow experiment lifecycle: {requests:?}"
    );
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.route == "runs/create")
            .count(),
        1,
        "live and final export must not create a second MLflow run: {requests:?}"
    );

    let create_request = requests
        .iter()
        .find(|request| request.route == "runs/create")
        .expect("one runs/create request");
    let run_id = create_request.response_body["run"]["info"]["run_id"]
        .as_str()
        .expect("runs/create response run id");
    let artifact_uri = create_request.response_body["run"]["info"]["artifact_uri"]
        .as_str()
        .expect("runs/create response artifact URI");
    let artifact_prefix = format!(
        "{}/",
        artifact_uri
            .strip_prefix("mlflow-artifacts:/")
            .expect("mock create response uses MLflow artifact proxy URI")
    );

    let downstream_run_requests = requests
        .iter()
        .filter(|request| {
            matches!(
                request.route.as_str(),
                "runs/get" | "runs/log-batch" | "runs/update"
            )
        })
        .collect::<Vec<_>>();
    assert!(
        downstream_run_requests
            .iter()
            .all(|request| request.body["run_id"].as_str() == Some(run_id)),
        "every downstream MLflow request must carry the exact run id returned by \
         runs/create: {requests:?}"
    );
    assert!(
        !downstream_run_requests.is_empty(),
        "runs/create must be followed by requests for its returned run id: {requests:?}"
    );

    let run_ids: std::collections::BTreeSet<&str> = requests
        .iter()
        .filter(|request| matches!(request.route.as_str(), "runs/log-batch" | "runs/update"))
        .filter_map(|request| request.body["run_id"].as_str())
        .collect();
    assert_eq!(
        run_ids.len(),
        1,
        "all MLflow batches and terminal update must target one run: {requests:?}"
    );
    assert_eq!(
        run_ids.iter().next().copied(),
        Some(run_id),
        "every live/final batch and terminal update must use the exact run id returned \
         by runs/create: {requests:?}"
    );

    let terminal_update_index = requests
        .iter()
        .position(|request| {
            request.route == "runs/update"
                && request.body["run_id"].as_str() == Some(run_id)
                && request.body["status"].as_str() == Some("FINISHED")
        })
        .expect("FINISHED terminal update");
    let before_finished = &requests[..terminal_update_index];
    let final_metrics_index = before_finished
        .iter()
        .position(|request| {
            request.route == "runs/log-batch"
                && request.body["run_id"].as_str() == Some(run_id)
                && !is_live_batch(&request.body)
                && request.body["metrics"]
                    .as_array()
                    .is_some_and(|metrics| !metrics.is_empty())
                && request.body["params"].as_array().is_some_and(Vec::is_empty)
                && request.body["tags"].as_array().is_some_and(Vec::is_empty)
        })
        .expect("nonempty final metrics log-batch before FINISHED");
    let final_params_index = before_finished
        .iter()
        .position(|request| {
            request.route == "runs/log-batch"
                && request.body["run_id"].as_str() == Some(run_id)
                && request.body["params"]
                    .as_array()
                    .is_some_and(|params| !params.is_empty())
                && request.body["metrics"]
                    .as_array()
                    .is_some_and(Vec::is_empty)
                && request.body["tags"].as_array().is_some_and(Vec::is_empty)
        })
        .expect("nonempty final params log-batch before FINISHED");
    let final_tags_index = before_finished
        .iter()
        .position(|request| {
            request.route == "runs/log-batch"
                && request.body["run_id"].as_str() == Some(run_id)
                && request.body["tags"]
                    .as_array()
                    .is_some_and(|tags| !tags.is_empty())
                && request.body["metrics"]
                    .as_array()
                    .is_some_and(Vec::is_empty)
                && request.body["params"].as_array().is_some_and(Vec::is_empty)
        })
        .expect("nonempty final tags log-batch before FINISHED");
    assert!(
        final_metrics_index != final_params_index
            && final_metrics_index != final_tags_index
            && final_params_index != final_tags_index,
        "final MLflow metrics, params, and tags must use distinct log-batch requests: \
         {requests:?}"
    );
    assert!(
        [final_metrics_index, final_params_index, final_tags_index]
            .into_iter()
            .all(|index| index < terminal_update_index),
        "final MLflow metrics, params, and tags batches must all precede terminal closure: \
         {requests:?}"
    );

    let events = h.mock.state.observability.mlflow_events();
    let terminal_event_index = events
        .iter()
        .position(|event| {
            matches!(
                event,
                MlflowEvent::Request(request)
                    if request.route == "runs/update"
                        && request.body["run_id"].as_str() == Some(run_id)
                        && request.body["status"].as_str() == Some("FINISHED")
            )
        })
        .expect("FINISHED event in ordered MLflow stream");
    let report_artifact_event_index = events
        .iter()
        .position(|event| {
            matches!(
                event,
                MlflowEvent::Artifact(artifact)
                    if artifact.path.starts_with(&artifact_prefix)
                        && artifact.path.ends_with("/exports/profile_export_aiperf.json")
                        && !artifact.body.is_empty()
            )
        })
        .expect("selected report upload in ordered MLflow stream");
    let metadata_artifact_event_index = events
        .iter()
        .position(|event| {
            matches!(
                event,
                MlflowEvent::Artifact(artifact)
                    if artifact.path.starts_with(&artifact_prefix)
                        && artifact.path.ends_with("/exports/mlflow_export.json")
            )
        })
        .expect("metadata upload in ordered MLflow stream");
    assert!(
        report_artifact_event_index < terminal_event_index
            && metadata_artifact_event_index < terminal_event_index,
        "all final MLflow artifact uploads must target the created run and precede \
         FINISHED: {events:?}"
    );

    let artifacts = h.mock.state.observability.mlflow_artifacts();
    assert!(
        artifacts
            .iter()
            .all(|artifact| artifact.path.starts_with(&artifact_prefix)),
        "every MLflow artifact upload must target the exact run returned by runs/create: \
         {artifacts:?}"
    );
    assert!(
        artifacts.iter().any(|artifact| {
            artifact
                .path
                .ends_with("/exports/profile_export_aiperf.json")
                && !artifact.body.is_empty()
        }),
        "MLflow proxy must receive the selected final report artifact: {artifacts:?}"
    );
    let metadata_upload = artifacts
        .iter()
        .find(|artifact| artifact.path.ends_with("/exports/mlflow_export.json"))
        .expect("MLflow proxy metadata upload");
    let metadata = read_mlflow_metadata(h.artifact_path());
    assert_eq!(
        metadata_upload.body,
        std::fs::read(h.artifact_path().join("mlflow_export.json"))
            .expect("read finalized local metadata"),
        "the proxy must receive the final local metadata bytes"
    );
    assert_eq!(
        metadata["run_id"].as_str(),
        Some(run_id),
        "metadata must identify the run used by live and final HTTP calls"
    );
    assert_eq!(
        metadata["reused_live_run"],
        serde_json::Value::Bool(true),
        "final HTTP metadata must record reuse of the live run: {metadata}"
    );
}

/// A failed MLflow sink must not retroactively fail its already committed
/// native-v2 report. This fixture rejects every live and final batch after run
/// creation, so the public CLI must retain the initial live metadata, visibly
/// report the degraded sink, and close the sole remote run as KILLED rather
/// than claiming a FINISHED MLflow export.
#[tokio::test]
async fn test_mlflow_delivery_failure_degrades_without_hiding_the_committed_report() {
    const REQUESTS: u32 = 24;

    let failing_mlflow = FailingMlflowServer::start(MlflowFixtureMode::RejectAllBatches);
    let h = AIPerfHarness::new().await;
    let unavailable_python = h.artifact_path().join("python-must-not-run");
    let unavailable_python = unavailable_python.to_string_lossy().into_owned();
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count {REQUESTS} --concurrency 1 --request-rate 4 \
             --mlflow-tracking-uri {} --mlflow-experiment failing-live-e2e \
             --mlflow-run-name failing-live-e2e --export-level raw --ui none",
            h.mock.url, failing_mlflow.url
        ),
        &[
            ("AIPERF_LOG", "warn"),
            ("AIPERF_PYTHON", &unavailable_python),
        ],
    );

    assert!(
        r.success(),
        "the committed report remains authoritative when MLflow degrades: {}",
        r.stderr
    );
    assert_no_python_fallback(&r, &unavailable_python);
    assert_eq!(
        r.artifacts.request_count() as u32,
        REQUESTS,
        "the public CLI must retain the benchmark result despite MLflow delivery failure"
    );
    assert!(
        r.artifacts.native_json().is_object(),
        "the authoritative native-v2 report must remain readable after MLflow failure"
    );

    let output = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        output.contains("native MLflow live stream stopped with telemetry loss"),
        "live MLflow loss must remain user-visible rather than being hidden behind a \
         successful exit: {output}"
    );
    assert!(
        output.contains("MLflow export failed: MLflow log-batch failed (HTTP 503)"),
        "the final MLflow exporter failure must be reported to the CLI user: {output}"
    );
    assert!(
        output.contains("exporter failed (native-v2 report is unaffected)"),
        "a successful exit must explicitly state that the MLflow failure did not change \
         the committed native-v2 report: {output}"
    );

    let batches = failing_mlflow
        .state
        .batches
        .lock()
        .expect("failing MLflow batch mutex")
        .clone();
    assert!(
        batches.iter().any(is_live_batch),
        "the fixture must reject at least one live.* MLflow batch: {batches:?}"
    );
    assert!(
        batches.iter().any(|body| {
            !is_live_batch(body)
                && body["metrics"]
                    .as_array()
                    .is_some_and(|metrics| !metrics.is_empty())
        }),
        "the fixture must reject the post-report summary metric batch too: {batches:?}"
    );
    assert!(
        batches
            .iter()
            .all(|body| body["run_id"].as_str() == Some("fault-run")),
        "live and final failures must remain scoped to their one created run: {batches:?}"
    );

    let updates = failing_mlflow
        .state
        .updates
        .lock()
        .expect("failing MLflow update mutex")
        .clone();
    assert_eq!(
        updates.len(),
        1,
        "one failed MLflow run must receive exactly one terminal cleanup update: {updates:?}"
    );
    assert_eq!(
        updates[0]["run_id"].as_str(),
        Some("fault-run"),
        "terminal cleanup must target the created live run: {updates:?}"
    );
    assert_eq!(
        updates[0]["status"].as_str(),
        Some("KILLED"),
        "failed final export must mark the remote run KILLED, not FINISHED: {updates:?}"
    );

    let metadata = read_mlflow_metadata(h.artifact_path());
    assert_eq!(
        metadata["run_id"].as_str(),
        Some("fault-run"),
        "retained metadata must continue to identify the created live run: {metadata}"
    );
    assert_eq!(
        metadata["live_streaming"],
        serde_json::Value::Bool(true),
        "failed final export must not falsely rewrite live metadata as finalized: {metadata}"
    );
    assert!(
        metadata["exported_at_ns"].is_null(),
        "failed final export must not claim a final MLflow publication: {metadata}"
    );
    assert!(
        metadata["metric_keys"]
            .as_array()
            .is_some_and(Vec::is_empty)
            && metadata["param_keys"].as_array().is_some_and(Vec::is_empty)
            && metadata["tag_keys"].as_array().is_some_and(Vec::is_empty),
        "retained live metadata must not claim final metrics, parameters, or tags: {metadata}"
    );
}

/// A tracking server that cannot be reached must not make the benchmark or
/// committed report fail. Unlike final delivery loss, initialization never
/// acquires a run, so there is no sink metadata or remote terminal update to
/// claim as successful.
#[tokio::test]
async fn test_mlflow_unavailable_initialization_degrades_without_sink_metadata() {
    const REQUESTS: u32 = 8;

    let unavailable_mlflow = FailingMlflowServer::start(MlflowFixtureMode::RejectCreate);
    let h = AIPerfHarness::new().await;
    let unavailable_python = h.artifact_path().join("python-must-not-run");
    let unavailable_python = unavailable_python.to_string_lossy().into_owned();
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count {REQUESTS} --concurrency 1 --request-rate 4 \
             --mlflow-tracking-uri {} --mlflow-experiment unavailable-live-e2e \
             --mlflow-run-name unavailable-live-e2e --export-level raw --ui none",
            h.mock.url, unavailable_mlflow.url,
        ),
        &[
            ("AIPERF_LOG", "warn"),
            ("AIPERF_PYTHON", &unavailable_python),
        ],
    );

    assert!(
        r.success(),
        "unavailable MLflow initialization must not invalidate native-v2: {}",
        r.stderr
    );
    assert_no_python_fallback(&r, &unavailable_python);
    assert_eq!(r.artifacts.request_count() as u32, REQUESTS);
    assert!(
        r.artifacts.native_json().is_object(),
        "the benchmark's authoritative native-v2 report must remain readable"
    );
    assert!(
        !h.artifact_path().join("mlflow_export.json").exists(),
        "a failed live create-run must not leave metadata claiming a nonexistent MLflow run"
    );

    let output = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        output.contains(
            "native MLflow live streaming could not be initialized; continuing without live MLflow"
        ),
        "unavailable initialization must remain user-visible: {output}"
    );
    assert!(
        output.contains("MLflow export failed:"),
        "the independently failed final exporter must remain user-visible: {output}"
    );
    assert!(
        output.contains("exporter failed (native-v2 report is unaffected)"),
        "the successful exit must explain the completed report's authority: {output}"
    );
}

/// A bounded live request timeout remains user-visible, then retries and
/// finalizes through the original run without claiming a final export failure.
#[tokio::test]
async fn test_mlflow_live_timeout_degrades_then_finalizes_the_same_run() {
    // The live stream flushes its first batch on a 1 s timer, and the
    // fixture's 11 s stall outlasts the product's 10 s request timeout. A
    // timed-out batch is retried — with backoff while ingress is open, and
    // once, immediately, when the trial was already the sealed final flush
    // — so the outcome does not depend on the first flush
    // beating shutdown. Delivery is at-least-once: the fixture records the
    // stalled trial before responding, so the retry re-delivers those
    // points (rebuilt with fresh timestamps).
    const REQUESTS: u32 = 24;

    let failing_mlflow = FailingMlflowServer::start(MlflowFixtureMode::TimeoutFirstBatch);
    let h = AIPerfHarness::new().await;
    let unavailable_python = h.artifact_path().join("python-must-not-run");
    let unavailable_python = unavailable_python.to_string_lossy().into_owned();
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count {REQUESTS} --concurrency 1 --request-rate 4 \
             --mlflow-tracking-uri {} --mlflow-experiment timeout-live-e2e \
             --mlflow-run-name timeout-live-e2e --export-level raw --ui none",
            h.mock.url, failing_mlflow.url
        ),
        &[
            ("AIPERF_LOG", "warn"),
            ("AIPERF_PYTHON", &unavailable_python),
        ],
    );

    assert!(
        r.success(),
        "bounded live MLflow timeout must retain the committed report: {}",
        r.stderr
    );
    assert_no_python_fallback(&r, &unavailable_python);
    assert_eq!(r.artifacts.request_count() as u32, REQUESTS);
    assert!(r.artifacts.native_json().is_object());

    let output = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        output.contains("native MLflow live delivery failed")
            && output.contains("native MLflow live batch timed out"),
        "the bounded live timeout must remain user-visible: {output}"
    );
    assert!(
        !output.contains("native MLflow live stream stopped with telemetry loss"),
        "a timeout that retries successfully must not claim telemetry loss: {output}"
    );
    assert!(
        !output.contains("MLflow export failed:"),
        "final export recovered from live loss and must not claim final failure: {output}"
    );

    let batches = failing_mlflow
        .state
        .batches
        .lock()
        .expect("failing MLflow batch mutex")
        .clone();
    assert!(
        batches.len() >= 2
            && batches.iter().any(is_live_batch)
            && batches.iter().any(|body| {
                !is_live_batch(body)
                    && body["metrics"]
                        .as_array()
                        .is_some_and(|metrics| !metrics.is_empty())
            }),
        "the timeout fixture must observe both the live batch and recovered final summary: {batches:?}"
    );
    assert!(
        batches
            .iter()
            .all(|body| body["run_id"].as_str() == Some("fault-run")),
        "timeout recovery must finalize the run created for live delivery: {batches:?}"
    );

    let updates = failing_mlflow
        .state
        .updates
        .lock()
        .expect("failing MLflow update mutex")
        .clone();
    assert_eq!(
        updates.len(),
        1,
        "a recovered final export must make one terminal update: {updates:?}"
    );
    assert_eq!(
        updates[0]["run_id"].as_str(),
        Some("fault-run"),
        "the recovered final export must close the live run: {updates:?}"
    );
    assert_eq!(
        updates[0]["status"].as_str(),
        Some("FINISHED"),
        "a recovered final export must close its one acquired run as FINISHED: {updates:?}"
    );

    let metadata = read_mlflow_metadata(h.artifact_path());
    assert_eq!(metadata["run_id"].as_str(), Some("fault-run"));
    assert_eq!(metadata["reused_live_run"], serde_json::Value::Bool(true));
    assert!(
        metadata["exported_at_ns"].is_u64()
            && metadata["metric_keys"]
                .as_array()
                .is_some_and(|keys| !keys.is_empty()),
        "recovered final metadata must record a completed final export: {metadata}"
    );
}

/// A REST tracking server may report an artifact backend that the native client
/// cannot reach directly. The public CLI must finalize the run, make the skip
/// visible with redacted data, and avoid claiming an artifact upload.
#[tokio::test]
async fn test_mlflow_non_proxy_artifacts_finalize_without_claiming_upload() {
    const REQUESTS: u32 = 8;

    let failing_mlflow = FailingMlflowServer::start(MlflowFixtureMode::NonProxyArtifacts);
    let h = AIPerfHarness::new().await;
    let unavailable_python = h.artifact_path().join("python-must-not-run");
    let unavailable_python = unavailable_python.to_string_lossy().into_owned();
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count {REQUESTS} --concurrency 1 --request-rate 4 \
             --mlflow-tracking-uri {} --mlflow-experiment non-proxy-e2e \
             --mlflow-run-name non-proxy-e2e \
             --mlflow-artifact-glob profile_export_aiperf.json --export-level raw --ui none",
            h.mock.url, failing_mlflow.url
        ),
        &[
            ("AIPERF_LOG", "warn"),
            ("AIPERF_PYTHON", &unavailable_python),
        ],
    );

    assert!(
        r.success(),
        "unsupported REST artifact storage must not invalidate native-v2: {}",
        r.stderr
    );
    assert_no_python_fallback(&r, &unavailable_python);
    assert_eq!(r.artifacts.request_count() as u32, REQUESTS);
    assert!(r.artifacts.native_json().is_object());

    let output = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        output.contains(
            "MLflow artifact store is not the mlflow-artifacts proxy; skipping artifact upload"
        ),
        "the skipped non-proxy upload must remain visible to the CLI user: {output}"
    );
    assert!(
        !output.contains("artifact-secret") && !output.contains("encoded-credential"),
        "the non-proxy warning must redact server-supplied artifact credentials: {output}"
    );
    assert!(
        failing_mlflow
            .state
            .artifact_paths
            .lock()
            .expect("failing MLflow artifact mutex")
            .is_empty(),
        "the native client must not attempt a REST proxy upload for a non-proxy artifact URI"
    );

    let updates = failing_mlflow
        .state
        .updates
        .lock()
        .expect("failing MLflow update mutex")
        .clone();
    assert_eq!(
        updates.len(),
        1,
        "a finalized non-proxy run must make one terminal update: {updates:?}"
    );
    assert_eq!(
        updates[0]["run_id"].as_str(),
        Some("fault-run"),
        "the terminal update must target the live run: {updates:?}"
    );
    assert_eq!(
        updates[0]["status"].as_str(),
        Some("FINISHED"),
        "a skipped non-proxy upload is a finalized MLflow run, not a failed export: {updates:?}"
    );

    let metadata = read_mlflow_metadata(h.artifact_path());
    let artifact_uri = metadata["artifact_uri"]
        .as_str()
        .expect("persisted MLflow artifact URI");
    assert_eq!(metadata["run_id"].as_str(), Some("fault-run"));
    assert_eq!(metadata["reused_live_run"], serde_json::Value::Bool(true));
    assert_eq!(metadata["uploaded_artifacts"], serde_json::json!([]));
    assert!(
        artifact_uri.contains("X-AmZ-SiGnAtUrE=<redacted>")
            && artifact_uri.contains("x-goog-%63redential=<redacted>")
            && !artifact_uri.contains("artifact-secret")
            && !artifact_uri.contains("encoded-credential"),
        "persisted non-proxy artifact URI must preserve shape but redact credentials: {metadata}"
    );
}

fn file_store_run_dirs(store: &Path) -> Vec<PathBuf> {
    let mut runs = Vec::new();
    let Ok(experiments) = std::fs::read_dir(store) else {
        return runs;
    };
    for experiment in experiments.flatten().map(|entry| entry.path()) {
        let Ok(entries) = std::fs::read_dir(experiment) else {
            continue;
        };
        runs.extend(
            entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.join("metrics").is_dir() && path.join("meta.yaml").is_file()),
        );
    }
    runs.sort();
    runs
}

fn has_non_live_file_store_metric(run: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(run.join("metrics")) else {
        return false;
    };
    entries.flatten().any(|entry| {
        if !entry.file_type().is_ok_and(|file_type| file_type.is_file()) {
            return false;
        }
        let name = entry.file_name();
        name.to_str().is_some_and(is_final_summary_metric_name)
    })
}

fn is_final_summary_metric_name(name: &str) -> bool {
    !name.starts_with("live.")
}

#[test]
fn final_summary_metric_detection_rejects_live_only_names() {
    assert!(!is_final_summary_metric_name("live.requests.completed"));
    assert!(!is_final_summary_metric_name("live.request_latency.avg"));
    assert!(is_final_summary_metric_name("request_latency.avg"));
}

fn has_ordered_repeated_live_points(run: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(run.join("metrics")) else {
        return false;
    };
    entries.flatten().map(|entry| entry.path()).any(|path| {
        let is_live = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("live."));
        if !is_live {
            return false;
        }
        let points = read(&path)
            .lines()
            .filter_map(|line| {
                let fields: Vec<&str> = line.split(' ').collect();
                match fields.as_slice() {
                    [timestamp, value, step] if value.parse::<f64>().is_ok_and(f64::is_finite) => {
                        Some((timestamp.parse::<u64>().ok()?, step.parse::<u64>().ok()?))
                    }
                    _ => None,
                }
            })
            .collect::<Vec<_>>();
        has_ordered_distinct_coordinates(&points)
    })
}

fn has_ordered_distinct_coordinates(points: &[(u64, u64)]) -> bool {
    points.len() >= 2
        && points
            .windows(2)
            .all(|pair| pair[0].0 <= pair[1].0 && pair[0].1 <= pair[1].1)
        && points.windows(2).any(|pair| pair[0] != pair[1])
}

#[test]
fn ordered_live_coordinates_allow_same_batch_points_but_require_progress() {
    assert!(has_ordered_distinct_coordinates(&[
        (100, 0),
        (100, 0),
        (200, 1),
        (200, 1),
    ]));
    assert!(!has_ordered_distinct_coordinates(&[(100, 0), (100, 0),]));
    assert!(!has_ordered_distinct_coordinates(&[(200, 1), (100, 0),]));
    assert!(!has_ordered_distinct_coordinates(&[(100, 1), (200, 0),]));
}

fn read_mlflow_metadata(artifact_dir: &Path) -> serde_json::Value {
    serde_json::from_slice(
        &std::fs::read(artifact_dir.join("mlflow_export.json"))
            .expect("read finalized MLflow metadata"),
    )
    .expect("parse MLflow metadata")
}

fn is_live_batch(body: &serde_json::Value) -> bool {
    body["metrics"].as_array().is_some_and(|metrics| {
        !metrics.is_empty()
            && metrics.iter().all(|metric| {
                metric["key"]
                    .as_str()
                    .is_some_and(|key| key.starts_with("live."))
            })
    })
}

fn assert_no_python_fallback(result: &RunResult, unavailable_python: &str) {
    let output = format!("{}\n{}", result.stdout, result.stderr);
    assert!(
        !output.contains(unavailable_python),
        "native MLflow profile must not resolve the unavailable Python path: {output}"
    );
}

/// A two-model run keeps the oracle's first-model resource identity
/// (`aiperf.model.name`) and first-model attribution on the coordinator's
/// timing points (`cross_metric_attributes`), while every request-derived
/// histogram point keeps the model that request actually used.
#[tokio::test]
async fn test_otel_two_model_run_attributes_first_model_on_resource_and_phase_points() {
    assert_otel_two_model_attribution(2).await;
}

#[tokio::test]
async fn test_otel_two_model_single_worker_preserves_request_attribution() {
    assert_otel_two_model_attribution(1).await;
}

fn duration_counts_by_model(collector: &OtelCollector) -> BTreeMap<String, u64> {
    // Histograms are cumulative: take each full-attribute series' latest count,
    // then sum worker/phase series instead of double-counting export batches.
    let mut series = BTreeMap::<BTreeMap<String, String>, u64>::new();
    for (name, data) in collector.metrics() {
        if name == "gen_ai.client.operation.duration"
            && let Data::Histogram(histogram) = data
        {
            for point in histogram.data_points {
                let count = series.entry(flatten(&point.attributes)).or_default();
                *count = (*count).max(point.count);
            }
        }
    }
    let mut models = BTreeMap::new();
    for (attributes, count) in series {
        let model = attributes
            .get("gen_ai.request.model")
            .expect("duration model");
        *models.entry(model.clone()).or_default() += count;
    }
    models
}

#[tokio::test]
async fn test_otel_templated_endpoint_attribution_matches_actual_wire_for_both_worker_widths() {
    for workers in [1, 2] {
        let collector = OtelCollector::start();
        let h = AIPerfHarness::new().await;
        let r = h.run(&format!(
            "--model-names alpha,beta --model-selection-strategy round_robin \
             --url {} --endpoint-type chat --custom-endpoint '/v1/models/{{model_name}}' \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count 16 --concurrency 2 --tokenizer builtin --otel-url {} \
             --max-workers {workers} --dispatch centralized --otel-max-batch-records 2 --ui none",
            collector.url, collector.url
        ));
        assert!(r.success(), "templated endpoint run failed: {}", r.stderr);
        let mut wire = BTreeMap::<(String, String), u64>::new();
        for key in collector.wires.lock().expect("wire capture").iter() {
            *wire.entry(key.clone()).or_default() += 1;
        }
        let expected = BTreeMap::from([
            (
                (
                    "alpha".to_owned(),
                    format!("{}/v1/models/alpha", collector.url),
                ),
                8,
            ),
            (
                (
                    "beta".to_owned(),
                    format!("{}/v1/models/beta", collector.url),
                ),
                8,
            ),
        ]);
        assert_eq!(
            wire, expected,
            "actual model/path round-robin wire distribution"
        );
        let report = r.artifacts.native_json();
        let mut native = BTreeMap::<(String, String), u64>::new();
        for series in report["metrics"]["request_latency"]["series"]
            .as_array()
            .unwrap()
        {
            if let Some(model) = series["labels"]["model"].as_str() {
                *native
                    .entry((
                        model.to_owned(),
                        series["endpoint_url"]
                            .as_str()
                            .expect("resolved endpoint")
                            .to_owned(),
                    ))
                    .or_default() += series["stats"]["count"].as_u64().unwrap();
            }
        }
        assert_eq!(
            native, wire,
            "native ingest groups must match actual model and dispatch URL"
        );
        assert_eq!(
            duration_counts_by_model(&collector),
            BTreeMap::from([("alpha".to_owned(), 8), ("beta".to_owned(), 8)])
        );
    }
}

async fn assert_otel_two_model_attribution(workers: u32) {
    const REQUESTS: u32 = 16;

    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model-names alpha,beta --model-selection-strategy round_robin \
             --url {} --endpoint-type chat --streaming \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
             --request-count {REQUESTS} --concurrency 2 --tokenizer builtin --otel-url {} \
             --max-workers {workers} --dispatch centralized \
             --otel-max-batch-records 2 --otel-flush-interval-seconds 1 --ui none",
        h.mock.url, collector.url
    ));
    assert!(r.success(), "two-model OTLP run failed: {}", r.stderr);

    let resource = collector.resource_attributes();
    assert_eq!(
        resource.get("aiperf.model.name").map(String::as_str),
        Some("alpha"),
        "the oracle sets resource aiperf.model.name to the first model; got {resource:?}"
    );

    let mut record_models = std::collections::BTreeSet::new();
    let mut phase_models = Vec::new();
    for (name, data) in collector.metrics() {
        match data {
            Data::Histogram(histogram) if name == "gen_ai.client.operation.duration" => {
                for point in &histogram.data_points {
                    if let Some(model) = flatten(&point.attributes).remove("gen_ai.request.model") {
                        record_models.insert(model);
                    }
                }
            }
            Data::Sum(sum) if name == "aiperf.timing.requests.sent" => {
                for point in &sum.data_points {
                    phase_models.push(flatten(&point.attributes).remove("gen_ai.request.model"));
                }
            }
            _ => {}
        }
    }
    assert_eq!(
        record_models,
        std::collections::BTreeSet::from(["alpha".to_owned(), "beta".to_owned()]),
        "each request-derived point must carry the model its request used"
    );
    let counts = duration_counts_by_model(&collector);
    assert_eq!(
        counts,
        BTreeMap::from([
            ("alpha".to_owned(), u64::from(REQUESTS / 2)),
            ("beta".to_owned(), u64::from(REQUESTS / 2))
        ])
    );
    assert_eq!(counts.values().sum::<u64>(), u64::from(REQUESTS));
    assert!(!phase_models.is_empty(), "no timing points captured");
    assert!(
        phase_models
            .iter()
            .all(|model| model.as_deref() == Some("alpha")),
        "timing points must carry the first model like the oracle; got {phase_models:?}"
    );
}

/// Two `kind: profiling` phases are one `(profiling, metric)` series in the
/// oracle, whose counter "reset" handling drops the second phase's first
/// reading. Native keeps one series per phase (an intentional refinement), so
/// the wire contract that keeps it truthful is: every timing point carries the
/// oracle's coarse `aiperf.benchmark_phase`, the per-phase series stay
/// distinct, and summing each series' latest cumulative value yields the exact
/// request total of both phases.
#[tokio::test]
async fn test_otel_repeated_phase_kind_series_aggregate_to_the_exact_total() {
    const REQUESTS_PER_PHASE: u32 = 10;

    let collector = OtelCollector::start();
    let h = AIPerfHarness::new().await;
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {}\n\
        \x20   prompts:\n\
        \x20     isl: 8\n\
        \x20     osl: 4\n\
        \x20 phases:\n\
        \x20   - name: profiling-a\n\
        \x20     kind: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {REQUESTS_PER_PHASE}\n\
        \x20     concurrency: 2\n\
        \x20   - name: profiling-b\n\
        \x20     kind: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {REQUESTS_PER_PHASE}\n\
        \x20     concurrency: 2\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 otel:\n\
        \x20   metricsUrl: \"{}/v1/metrics\"\n\
        \x20   maxBatchRecords: 2\n\
        \x20   flushIntervalSeconds: 1\n\
        \x20 runtime:\n\
        \x20   ui: none\n",
        h.mock.url,
        REQUESTS_PER_PHASE * 2,
        collector.url
    );
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let cfg_file = tmp.path().join("repeated_phase_totals.yaml");
    std::fs::write(&cfg_file, &config).expect("write config");
    let r = h.run(&format!(
        "--config {} --random-seed 42 --export-level raw --tokenizer builtin",
        cfg_file.display()
    ));
    assert!(r.success(), "two-profiling-phase run failed: {}", r.stderr);

    // Latest cumulative point per phase series (cumulative snapshots repeat the
    // same series on every flush, so only the greatest timestamp counts).
    let mut latest: BTreeMap<i64, (u64, i64)> = BTreeMap::new();
    for (_, data) in collector
        .metrics()
        .iter()
        .filter(|(name, _)| name == "aiperf.timing.requests.completed")
    {
        let Data::Sum(sum) = data else {
            panic!("aiperf.timing.requests.completed must be a Sum, got {data:?}");
        };
        for point in &sum.data_points {
            let index = point.attributes.iter().find_map(|kv| match &kv.value {
                Some(AnyValue {
                    value: Some(AnyVal::IntValue(v)),
                }) if kv.key == "aiperf.phase.index" => Some(*v),
                _ => None,
            });
            let Some(index) = index else { continue };
            let attrs = flatten(&point.attributes);
            assert_eq!(
                attrs.get("aiperf.benchmark_phase").map(String::as_str),
                Some("profiling"),
                "each phase series must carry the oracle's coarse grouping key: {attrs:?}"
            );
            let value = match point.value {
                Some(opentelemetry_proto::tonic::metrics::v1::number_data_point::Value::AsInt(
                    value,
                )) => value,
                ref other => panic!("completed counter must be an integer, got {other:?}"),
            };
            let entry = latest.entry(index).or_insert((0, 0));
            if point.time_unix_nano >= entry.0 {
                *entry = (point.time_unix_nano, value);
            }
        }
    }
    assert_eq!(
        latest.len(),
        2,
        "the two phases must stay distinct series: {latest:?}"
    );
    assert_eq!(
        latest.values().map(|(_, value)| value).sum::<i64>(),
        i64::from(REQUESTS_PER_PHASE * 2),
        "the per-phase final counters must sum to every completed request: {latest:?}"
    );
}
