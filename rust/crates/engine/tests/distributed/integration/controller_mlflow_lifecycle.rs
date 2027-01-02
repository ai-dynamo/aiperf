// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real file-backed controller MLflow lifecycle proofs.

use std::path::Path;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::distributed::heartbeat::{
    HeartbeatCounters, HeartbeatSaturation, MetricsHeartbeat,
};
use aiperf_core::model::report::export_config::MlflowExportConfig;
use aiperf_core::protocol::runner_v2::{PhaseKindV2, PhaseLifecycleStateV2};
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_engine::kernel::event_writer::Sequencer;
use aiperf_results::report::model::exporter::ExporterFailurePolicy;
use aiperf_results::report::model::exporter::ExporterOutcome;

use aiperf_engine::distributed::controller::ControllerLiveMerger;
use aiperf_engine::distributed::worker_group::live::{
    MergeableAccumulatorV2, WorkerGroupLiveSnapshotV2, WorkerGroupPhaseStateV2,
};

use aiperf_engine::distributed::mlflow_live_probe::MlflowLiveRun as ControllerMlflowLiveRun;

fn snapshot(worker_group_id: u32, revision: u64, issued: u64) -> WorkerGroupLiveSnapshotV2 {
    WorkerGroupLiveSnapshotV2 {
        protocol_version: 2,
        benchmark_id: "bm-mlflow".to_owned(),
        worker_group_id,
        revision,
        observed_at_ns: revision as i64,
        phases: vec![WorkerGroupPhaseStateV2 {
            phase_index: 0,
            phase_name: "steady-state".to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision,
            state: PhaseLifecycleStateV2::Started,
            observed_at_ns: revision as i64,
            completion_reason: None,
            progress: None,
        }],
        accumulator: MergeableAccumulatorV2 {
            schema_version: 1,
            heartbeat: MetricsHeartbeat {
                observed_at_ns: revision as i64,
                counters: HeartbeatCounters {
                    issued,
                    completed: issued,
                    errored: 0,
                },
                saturation: HeartbeatSaturation {
                    in_flight: 0,
                    concurrency_limit: 2,
                },
                ttft_ms: aiperf_core::model::report::sketch::TDigest::new(),
                itl_ms: aiperf_core::model::report::sketch::TDigest::new(),
                latency_ms: aiperf_core::model::report::sketch::TDigest::new(),
            },
        },
        health: None,
        gpus: Vec::new(),
        stream_chunks_received: None,
        records_folded: None,
        memory: None,
    }
}

fn mlflow_config(tracking_uri: String) -> MlflowExportConfig {
    MlflowExportConfig {
        enabled: true,
        tracking_uri: Some(tracking_uri),
        benchmark_id: Some("bm-mlflow".to_owned()),
        ..MlflowExportConfig::default()
    }
}

fn one_run_dir(root: &Path) -> std::path::PathBuf {
    let experiment_dir = std::fs::read_dir(root)
        .expect("MLflow root")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.is_dir() && !path.file_name().unwrap().to_string_lossy().starts_with('.'))
        .expect("experiment directory");
    let runs: Vec<_> = std::fs::read_dir(experiment_dir)
        .expect("experiment entries")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    assert_eq!(
        runs.len(),
        1,
        "the controller must create exactly one MLflow run"
    );
    runs.into_iter().next().expect("one run")
}

fn metric_values(run_dir: &Path, key: &str) -> Vec<f64> {
    std::fs::read_to_string(run_dir.join("metrics").join(key))
        .expect("metric file")
        .lines()
        .map(|line| {
            line.split_whitespace()
                .nth(1)
                .expect("metric value")
                .parse()
                .expect("finite metric value")
        })
        .collect()
}

#[test]
fn one_controller_run_emits_only_accepted_full_coverage_absolute_snapshots() {
    let temp = tempfile::tempdir().expect("temporary MLflow fixture");
    let mlruns = temp.path().join("mlruns");
    let artifacts = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifacts).expect("artifact directory");
    let tracking_uri = format!("file://{}", mlruns.display());

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let clock: Rc<dyn Clock> = std::rc::Rc::new(SimClock::new());
        let mut live =
            ControllerMlflowLiveRun::prepare(mlflow_config(tracking_uri), artifacts, clock)
                .await
                .expect("prepare controller MLflow")
                .expect("enabled controller MLflow");
        let mut merger = ControllerLiveMerger::new("bm-mlflow", 2);
        let sequencer = Sequencer::new();

        assert!(merger.ingest(snapshot(0, 1, 10), 1));
        assert!(
            merger
                .publish_with_phase_for_probe(&sequencer, 1, 1_000_000)
                .is_none(),
            "partial coverage must not reach MLflow"
        );
        assert!(merger.ingest(snapshot(1, 1, 5), 1));
        let first = merger
            .publish_with_phase_for_probe(&sequencer, 1, 1_000_000)
            .expect("full coverage");
        live.emit_snapshot(&first.snapshot, first.phase.as_deref());

        assert!(
            !merger.ingest(snapshot(0, 1, 999), 2),
            "regressing or duplicate revisions must be rejected"
        );
        assert!(merger.ingest(snapshot(0, 2, 15), 3));
        let second = merger
            .publish_with_phase_for_probe(&sequencer, 3, 1_000_000)
            .expect("accepted refresh");
        live.emit_snapshot(&second.snapshot, second.phase.as_deref());

        live.seal();
        live.release_after_report_commit().await;
    });

    let run_dir = one_run_dir(&mlruns);
    assert_eq!(
        metric_values(&run_dir, "live.aiperf.timing.requests.sent.profiling"),
        vec![15.0, 20.0],
        "canonical profiling snapshots are absolute values, not deltas"
    );
    assert_eq!(
        metric_values(&run_dir, "live.aiperf.timing.requests.completed.profiling"),
        vec![15.0, 20.0]
    );
    assert_eq!(
        metric_values(&run_dir, "live.aiperf.timing.requests.errors.profiling"),
        vec![0.0, 0.0]
    );
    assert_eq!(
        metric_values(&run_dir, "live.aiperf.timing.requests.in_flight.profiling"),
        vec![0.0, 0.0]
    );
    assert!(
        !run_dir
            .join("metrics")
            .join("live.requests_issued.steady-state")
            .exists(),
        "authored phase names and wire metric names must not leak into MLflow keys"
    );
    assert!(
        !run_dir
            .join("metrics")
            .join("live.concurrency_limit.profiling")
            .exists(),
        "metrics without a canonical Python live timing contract must not be emitted"
    );
}

#[test]
fn failed_controller_run_aborts_the_single_mlflow_run() {
    let temp = tempfile::tempdir().expect("temporary MLflow fixture");
    let mlruns = temp.path().join("mlruns");
    let artifacts = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifacts).expect("artifact directory");
    let tracking_uri = format!("file://{}", mlruns.display());

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let clock: Rc<dyn Clock> = std::rc::Rc::new(SimClock::new());
        let mut live =
            ControllerMlflowLiveRun::prepare(mlflow_config(tracking_uri), artifacts, clock)
                .await
                .expect("prepare controller MLflow")
                .expect("enabled controller MLflow");
        live.abort().await;
    });

    let meta = std::fs::read_to_string(one_run_dir(&mlruns).join("meta.yaml"))
        .expect("MLflow run metadata");
    assert!(
        meta.contains("status: 5"),
        "failed controller run must mark the sole MLflow run KILLED"
    );
}

#[test]
fn failed_final_export_is_warning_only_and_kills_the_live_run() {
    let temp = tempfile::tempdir().expect("temporary MLflow fixture");
    let mlruns = temp.path().join("mlruns");
    let artifacts = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifacts).expect("artifact directory");
    let tracking_uri = format!("file://{}", mlruns.display());

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let clock: Rc<dyn Clock> = std::rc::Rc::new(SimClock::new());
        let mut live =
            ControllerMlflowLiveRun::prepare(mlflow_config(tracking_uri), artifacts, clock)
                .await
                .expect("prepare controller MLflow")
                .expect("enabled controller MLflow");
        live.release_after_report_commit().await;
        live.abort_after_failed_final_export(&[ExporterOutcome {
            registration_id: RegistryId::new("mlflow").expect("valid registry id"),
            descriptor_id: "mlflow".to_owned(),
            failure_policy: ExporterFailurePolicy::Advisory,
            success: false,
            error_message: Some("injected final export failure".to_owned()),
            file_exports: Vec::new(),
        }])
        .await;
    });

    let meta = std::fs::read_to_string(one_run_dir(&mlruns).join("meta.yaml"))
        .expect("MLflow run metadata");
    assert!(
        meta.contains("status: 5"),
        "warning-only final export failure must still mark the live run KILLED"
    );
}

#[test]
fn final_export_reuses_live_run_and_uploads_consolidated_artifact() {
    let temp = tempfile::tempdir().expect("temporary MLflow fixture");
    let mlruns = temp.path().join("mlruns");
    let artifacts = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifacts).expect("artifact directory");
    let tracking_uri = format!("file://{}", mlruns.display());
    let mut mlflow = mlflow_config(tracking_uri);
    mlflow.artifact_globs = vec!["records.jsonl".to_owned()];

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let clock: Rc<dyn Clock> = std::rc::Rc::new(SimClock::new());
        let mut live = ControllerMlflowLiveRun::prepare(mlflow.clone(), artifacts.clone(), clock)
            .await
            .expect("prepare controller MLflow")
            .expect("enabled controller MLflow");
        live.release_after_report_commit().await;
    });

    let consolidated = b"{\"worker_group_id\":0}\n{\"worker_group_id\":1}\n";
    std::fs::write(artifacts.join("records.jsonl"), consolidated)
        .expect("consolidated records artifact");
    let report = aiperf_core::model::metrics::report::NativeReport::new(
        &aiperf_core::model::metrics::AccumulatorSummary::new(),
        None,
    );
    let exporters = aiperf_results::export::ExporterRegistry::with_builtin_exporters()
        .expect("built-in exporters register");
    let outcomes = aiperf_engine::distributed::mlflow_live_probe::run_final_controller_exporters(
        &exporters,
        &report,
        &artifacts,
        &aiperf_core::model::report::export_config::ExportConfig {
            mlflow,
            ..Default::default()
        },
    );
    assert!(
        outcomes
            .iter()
            .any(|outcome| outcome.descriptor_id == "mlflow" && outcome.success),
        "final MLflow export should succeed"
    );

    let run_dir = one_run_dir(&mlruns);
    assert_eq!(
        std::fs::read(run_dir.join("artifacts/exports/records.jsonl"))
            .expect("uploaded consolidated artifact"),
        consolidated,
        "final MLflow artifact selection must happen after distributed consolidation"
    );
}
