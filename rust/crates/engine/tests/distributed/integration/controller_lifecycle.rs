// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual process, socket and lifecycle integration proof.

#[cfg(feature = "mlflow")]
use aiperf_core::clock::SimClock;
#[cfg(feature = "mlflow")]
use aiperf_core::model::metrics::report::NativeReport;
#[cfg(feature = "mlflow")]
use aiperf_engine::distributed::controller::probe::ExportContext as ControllerExportContext;
#[cfg(unix)]
use aiperf_engine::distributed::controller::probe::{
    Binding as ControllerBinding, local_binding, record_controller_start_marker,
};
use aiperf_engine::distributed::controller::probe::{
    ProcessWatchers as ControllerProcessWatchers, ScratchLease, build_distributed_hub,
};
#[cfg(unix)]
use aiperf_engine::distributed::transport::connect::BindSpec;
#[cfg(feature = "mlflow")]
use anyhow::Result;
#[cfg(feature = "mlflow")]
use std::collections::BTreeMap;
use std::collections::BTreeSet;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::time::Duration;

fn test_run(
    cfg: aiperf_core::config::model::BenchmarkConfig,
) -> aiperf_core::config::model::BenchmarkRun {
    aiperf_core::config::model::BenchmarkRun {
        benchmark_id: "controller-test".to_owned(),
        artifact_dir: tempfile::tempdir().expect("test artifact directory").keep(),
        cfg,
        cli_command: None,
        label: "controller test".to_owned(),
        random_seed: Some(1),
        planned_replay_traces: BTreeSet::new(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: serde_json::Map::new(),
    }
}

/// Folded terminal heartbeats deliberately carry no sketches. Their artifact must
/// use the very same profiling entries as the report, not those empty sketches.
#[test]
fn terminal_heartbeat_artifact_matches_committed_report_after_partition_merge() {
    use aiperf_core::model::distributed::heartbeat::{HeartbeatAccumulator, HeartbeatSaturation};
    use aiperf_core::model::metrics::capabilities::Capabilities;
    use aiperf_core::model::metrics::report::NativeReport;
    use aiperf_core::model::metrics::storage::MetricsStorageMode;
    use aiperf_core::model::metrics::{ExportContext, MetricsConfig, Phase, RecordIngest};
    use aiperf_core::model::report::metric_tag::MetricTagId;
    use aiperf_engine::distributed::controller::probe::write_merged_heartbeat_sidecar;
    use aiperf_engine::distributed::shard::{ColumnStorePartition, merge_store_partitions};
    use aiperf_results::metrics::MetricsAccumulator;

    for storage_mode in [
        MetricsStorageMode::Exact,
        MetricsStorageMode::Sketch { compression: 100.0 },
    ] {
        for streaming in [true, false] {
            let config = MetricsConfig {
                storage_mode,
                run_capabilities: if streaming {
                    Capabilities::all()
                } else {
                    Capabilities::all().difference(Capabilities::STREAMING)
                },
                ..Default::default()
            };
            let mut partitions = Vec::new();
            let mut heartbeats = std::collections::BTreeMap::new();
            for (group, latencies) in [(0, &[100][..]), (1, &[200, 300][..])] {
                let mut metrics = MetricsAccumulator::with_config(config.clone());
                // Unequal populations, warmup, errors, empty returns, prewarm and
                // skipped credits discriminate profiling samples from counters.
                for (phase, latencies) in
                    [(Phase::Warmup, &[900][..]), (Phase::Profiling, latencies)]
                {
                    for &latency in latencies {
                        let mut record =
                            RecordIngest::minimal(0, (latency + 40) * 1_000_000, phase);
                        record.set_token_arrivals(&[20_000_000, latency * 1_000_000]);
                        record.tokens.output = Some(10);
                        record.tokens.first_content_chunk_tokens = Some(4);
                        // Trailing transport completion must not extend latency.
                        record.last_content_ns = Some(latency * 1_000_000);
                        metrics.process_record_unindexed(&record);
                        for variant in 0..4 {
                            let mut excluded = record.clone();
                            match variant {
                                0 => excluded.errored = true,
                                1 => {
                                    excluded.first_token_ns = None;
                                    excluded.last_content_ns = None;
                                    excluded.token_frame_count = 0;
                                }
                                2 => excluded.is_prewarm = true,
                                _ => excluded.context_overflow_skip = true,
                            }
                            metrics.process_record_unindexed(&excluded);
                        }
                    }
                }
                let heartbeat = HeartbeatAccumulator::new().snapshot(
                    0,
                    aiperf_engine::kernel::heartbeat_lane::counters_from_metrics(&metrics),
                    HeartbeatSaturation::default(),
                );
                assert_eq!(heartbeat.latency_ms.count(), 0);
                heartbeats.insert(group, heartbeat);
                let partition = ColumnStorePartition::from_accumulator(group, &metrics);
                partitions.push(
                    ColumnStorePartition::from_bytes(
                        &partition.to_bytes().expect("encode store partition"),
                    )
                    .expect("decode store partition"),
                );
            }
            let merged = merge_store_partitions(config, partitions).expect("merge stores");
            let summary = merged.export_results(&ExportContext::phase(Phase::Profiling));
            let report = NativeReport::new(&summary, None);
            let directory = tempfile::tempdir().expect("artifact directory");
            let report_path = directory.path().join("profile_export_aiperf.json");
            aiperf_results::report::io::report::write_finalized_report_json(&report, &report_path)
                .expect("commit native report");
            write_merged_heartbeat_sidecar(&report_path, heartbeats, &report)
                .expect("write terminal heartbeat artifact");
            let read = |path: &std::path::Path| -> serde_json::Value {
                serde_json::from_slice(&std::fs::read(path).expect("read artifact"))
                    .expect("artifact JSON")
            };
            let report_json = read(&report_path);
            let sidecar = read(&directory.path().join("distributed-heartbeat.json"));
            assert_eq!(sidecar["schema_version"], 2);
            assert_eq!(sidecar["metrics_source"], "profile_export_aiperf.json");
            assert_eq!(sidecar["metrics_scope"], "profiling");
            assert_eq!(sidecar["counters_scope"], "all_benchmark_phases");
            assert_eq!(sidecar["counters"]["completed"], 5);
            assert_eq!(sidecar["counters"]["errored"], 10);
            assert_eq!(sidecar["counters"]["issued"], 20);
            for tag in [
                MetricTagId::TimeToFirstToken,
                MetricTagId::InterTokenLatency,
                MetricTagId::RequestLatency,
            ] {
                let name = tag.as_str();
                // Whole entries: names, display units, series labels, count,
                // averages and every percentile must be report-identical.
                assert_eq!(
                    sidecar["metrics"].get(name),
                    report_json["metrics"].get(name),
                    "{name}"
                );
            }
            let latency = &sidecar["metrics"]["request_latency"];
            assert_eq!(latency["unit"], "ms");
            let stats = &latency["series"][0]["stats"];
            assert_eq!(stats["count"], 3);
            assert_eq!(stats["min"], 100.0);
            assert_eq!(stats["max"], 300.0);
            assert_eq!(
                stats["percentiles"].as_object().unwrap().len(),
                aiperf_core::model::metrics::PERCENTILES.len()
            );
            if streaming {
                for name in ["time_to_first_token", "inter_token_latency"] {
                    assert_eq!(sidecar["metrics"][name]["unit"], "ms");
                    assert_eq!(sidecar["metrics"][name]["series"][0]["stats"]["count"], 3);
                    assert!(
                        sidecar["metrics"][name]["series"][0]["stats"]["avg"]
                            .as_f64()
                            .unwrap()
                            > 0.0
                    );
                }
            } else {
                assert!(sidecar["metrics"].get("time_to_first_token").is_none());
                assert!(sidecar["metrics"].get("inter_token_latency").is_none());
            }
            for obsolete in ["ttft_ms", "itl_ms", "latency_ms"] {
                assert!(sidecar.get(obsolete).is_none());
            }
        }
    }
}

#[test]
fn terminal_heartbeat_artifact_preserves_absent_report_timings() {
    use aiperf_core::model::distributed::heartbeat::{HeartbeatAccumulator, HeartbeatSaturation};
    use aiperf_core::model::metrics::report::NativeReport;
    use aiperf_core::model::metrics::{Phase, RecordIngest};
    use aiperf_engine::distributed::controller::probe::write_merged_heartbeat_sidecar;
    use aiperf_results::metrics::MetricsAccumulator;

    let directory = tempfile::tempdir().expect("artifact directory");
    let report_path = directory.path().join("profile_export_aiperf.json");
    let mut metrics = MetricsAccumulator::new();
    let mut failed = RecordIngest::minimal(0, 100_000_000, Phase::Profiling);
    failed.errored = true;
    metrics.process_record(&failed);
    let report = NativeReport::new(&metrics.summarize(), None);
    let heartbeat = HeartbeatAccumulator::new().snapshot(
        0,
        aiperf_engine::kernel::heartbeat_lane::counters_from_metrics(&metrics),
        HeartbeatSaturation::default(),
    );
    let heartbeats = std::collections::BTreeMap::from([(0, heartbeat)]);
    // A failure before report publication cannot leave a zero-filled summary.
    assert!(write_merged_heartbeat_sidecar(&report_path, heartbeats.clone(), &report).is_err());
    let sidecar_path = directory.path().join("distributed-heartbeat.json");
    assert!(!sidecar_path.exists());
    aiperf_results::report::io::report::write_finalized_report_json(&report, &report_path)
        .expect("commit all-error report");
    write_merged_heartbeat_sidecar(&report_path, heartbeats, &report)
        .expect("write all-error heartbeat artifact");
    let sidecar: serde_json::Value =
        serde_json::from_slice(&std::fs::read(sidecar_path).expect("read heartbeat artifact"))
            .expect("artifact JSON");
    assert!(sidecar["metrics"].as_object().unwrap().is_empty());
    assert_eq!(sidecar["counters"]["completed"], 0);
    assert_eq!(sidecar["counters"]["errored"], 1);
}

fn synthetic_dataset(
    turns: Option<aiperf_core::config::model::dataset::Distribution>,
) -> aiperf_core::config::model::dataset::Dataset {
    use aiperf_core::config::model::dataset::{
        Dataset, Distribution, Prompts, Sampling, Synthetic,
    };

    Dataset::Synthetic(Synthetic {
        system_prompt: None,
        context_mode: None,
        prompts: Prompts {
            batch_size: 1,
            isl: Distribution {
                value: Some(1.0),
                ..Default::default()
            },
            osl: None,
            num_prefix_prompts: None,
            prefix_prompt_length: None,
            block_size: None,
            corpus: None,
            sequence_distribution: None,
            random_range_ratio: None,
            random_corpus_style: Default::default(),
            prefix_reuse_fraction: None,
            prefix_reuse_ratio: None,
            cache_bust: None,
        },
        prefix_prompts: None,
        images: None,
        audio: None,
        video: None,
        rankings: None,
        sampling: Sampling("sequential".into()),
        turns,
        turn_delay_ratio: 1.0,
        entries: None,
        random_seed: None,
        num_conversations: None,
        turn_delay_ms: None,
        end_conversation_on_truncation: None,
    })
}

fn run_with_dataset(
    dataset: aiperf_core::config::model::dataset::Dataset,
) -> aiperf_core::config::model::BenchmarkRun {
    let cfg = aiperf_core::config::model::BenchmarkConfig {
        datasets: Some(vec![dataset]),
        ..Default::default()
    };
    test_run(cfg)
}

#[cfg(feature = "mlflow")]
#[test]
fn controller_mlflow_reuses_redirected_export_directory_and_run_identity() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::controller_mlflow_reuses_redirected_export_directory_and_run_identity"
        ),
        &[("AIPERF_EXPORT_SUBDIR", Some("redirected-export"))],
    ) {
        return;
    }
    let temporary = tempfile::tempdir().expect("temporary controller export fixture");
    let artifact_root = temporary.path().join("artifacts");
    let mlruns = temporary.path().join("mlruns");
    std::fs::create_dir_all(&artifact_root).expect("artifact root");

    let mut run = test_run(Default::default());
    run.benchmark_id = "controller-mlflow-subdir".to_owned();
    run.artifact_dir = artifact_root.clone();
    run.cfg.export = Some(aiperf_core::config::model::export::Export {
        visibility: Default::default(),
        genai_perf: aiperf_core::config::model::export::GenaiPerf {
            enabled: false,
            json: false,
            csv: false,
        },
        console_txt: aiperf_core::config::model::export::ConsoleTxt {
            enabled: false,
            width: 140,
            title: "NVIDIA AIPerf".to_owned(),
            metrics: BTreeMap::new(),
            model_names: Vec::new(),
            trace_timing: false,
            gpu_telemetry: false,
            usage_diff_threshold_pct: 10.0,
            osl_mismatch_threshold_pct: 10.0,
            osl_mismatch_max_tokens: 10.0,
        },
        otel: None,
        mlflow: Some(aiperf_core::config::model::export::MlflowExport {
            enabled: true,
            artifact_globs: Vec::new(),
            tracking_uri: Some(format!("file://{}", mlruns.display())),
            experiment: None,
            run_name: None,
            parent_run_id: None,
            tags: BTreeMap::new(),
            params: BTreeMap::new(),
        }),
        wandb: None,
        server_metrics: None,
        parquet: None,
        plugin_exporters: Vec::new(),
    });

    let exports = ControllerExportContext::resolve(&run, &Default::default());
    let redirected = artifact_root.join("redirected-export");
    assert_eq!(exports.artifact_dir(), redirected.as_path());

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime");
    let local = tokio::task::LocalSet::new();
    // Live preparation consumes the context; only the handle it returns can
    // run the final exporters.
    let exports = local.block_on(&runtime, async {
        let (exports, live) = exports
            .prepare_mlflow(std::rc::Rc::new(SimClock::new()))
            .await;
        let mut live = live
            .expect("prepare redirected controller MLflow")
            .expect("enabled controller MLflow");
        live.release_after_report_commit().await;
        exports
    });

    let metadata_path = redirected.join("mlflow_export.json");
    assert!(
        metadata_path.exists(),
        "live preparation must persist identity in the redirected export directory"
    );
    assert!(
        !artifact_root.join("mlflow_export.json").exists(),
        "the artifact root must not become a second MLflow identity namespace"
    );
    let live_metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&metadata_path).expect("read live MLflow metadata"))
            .expect("decode live MLflow metadata");
    let live_run_id = live_metadata["run_id"]
        .as_str()
        .expect("live run id")
        .to_owned();

    let report = NativeReport::new(
        &aiperf_core::model::metrics::AccumulatorSummary::new(),
        None,
    );
    let outcomes = exports
        .run_final(
            &aiperf_results::export::ExporterRegistry::with_builtin_exporters()
                .expect("built-in exporters register"),
            &report,
        )
        .expect("run redirected final exporters");
    assert!(
        outcomes
            .iter()
            .any(|outcome| outcome.descriptor_id == "mlflow" && outcome.success),
        "final MLflow export should succeed"
    );

    let final_metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&metadata_path).expect("read final MLflow metadata"))
            .expect("decode final MLflow metadata");
    assert_eq!(
        final_metadata["run_id"].as_str(),
        Some(live_run_id.as_str())
    );
    assert_eq!(final_metadata["reused_live_run"], true);
    assert!(
        !artifact_root.join("mlflow_export.json").exists(),
        "final export must reuse the redirected metadata rather than create one at the root"
    );

    let backend_run_count = std::fs::read_dir(&mlruns)
        .expect("MLflow root")
        .filter_map(Result::ok)
        .filter(|entry| entry.path().is_dir())
        .flat_map(|experiment| {
            std::fs::read_dir(experiment.path())
                .expect("MLflow experiment")
                .filter_map(Result::ok)
                .filter(|entry| entry.path().is_dir())
        })
        .count();
    assert_eq!(
        backend_run_count, 1,
        "live and final controller MLflow must reuse one backend run"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn exited_local_worker_group_is_observed_terminal_for_escalation() {
    let child = tokio::process::Command::new("/bin/sh")
        .args(["-c", "exit 3"])
        .kill_on_drop(true)
        .spawn()
        .expect("spawn exiting worker group fixture");
    let mut watchers = ControllerProcessWatchers::default();
    watchers.watch_local_worker(child, 1);
    let failure = tokio::time::timeout(Duration::from_secs(5), watchers.recv_failure())
        .await
        .expect("watcher reports the exit")
        .expect("nonzero exit is a failure");
    assert!(failure.contains("worker group 1 exited"), "{failure}");
    watchers
        .terminate_pending(&BTreeSet::from([1]), Duration::from_secs(1))
        .await
        .expect("an exited and reaped child is observed terminal");
}

/// A worker group that exits cleanly during startup must surface through the production
/// watcher as a failure. This covers the wiring the unit tests cannot: the shared
/// startup flag starting closed, `watch_worker_group` cloning it into the watcher task,
/// and `recv_failure` reporting the clean exit.
#[cfg(unix)]
#[tokio::test]
async fn clean_exit_before_start_surfaces_as_a_failure_through_the_real_watcher() {
    let child = tokio::process::Command::new("/bin/sh")
        .args(["-c", "exit 0"])
        .kill_on_drop(true)
        .spawn()
        .expect("spawn clean-exiting worker group fixture");
    let mut watchers = ControllerProcessWatchers::default();
    watchers.watch_local_worker(child, 2);
    let failure = tokio::time::timeout(Duration::from_secs(5), watchers.recv_failure())
        .await
        .expect("watcher reports the clean exit")
        .expect("a clean pre-start exit is a failure");
    assert!(
        failure.contains("worker group 2 exited cleanly before the run started"),
        "{failure}"
    );
}

/// Once the controller publishes START through the real transition, the same clean exit is
/// a finished group and must not be reported as a run failure.
///
/// The child blocks on its stdin until the test closes it, so the ordering is exact: the
/// watcher is registered while startup is still open, START is published, and only then
/// does the child exit. A watcher that copied the gate's initial state instead of
/// retaining the shared transition would report a failure here.
#[cfg(unix)]
#[tokio::test]
async fn clean_exit_after_start_release_is_not_a_failure() {
    let mut command = tokio::process::Command::new("/bin/sh");
    command
        .args(["-c", "cat >/dev/null"])
        .kill_on_drop(true)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped());
    let mut child = command
        .spawn()
        .expect("spawn blocking worker group fixture");
    let pid = libc::pid_t::try_from(child.id().expect("worker group pid")).expect("native pid");
    let mut stdout = child.stdout.take().expect("piped stdout");
    let stdin = child.stdin.take().expect("piped stdin");

    let mut watchers = ControllerProcessWatchers::default();
    watchers.watch_local_worker(child, 2);
    watchers.publish_start().expect("publish START");

    // The child can only exit now, after START was published.
    drop(stdin);
    // The shell retains stdout through exit. EOF is a real child-exit
    // handshake, and signal 0 then verifies reaping on every supported Unix
    // host, without assuming Linux's /proc filesystem exists on macOS.
    tokio::time::timeout(Duration::from_secs(2), async {
        use tokio::io::AsyncReadExt as _;
        let mut byte = [0];
        assert_eq!(
            stdout.read(&mut byte).await.expect("child exit EOF"),
            0,
            "the child writes no output before closing stdout"
        );
        loop {
            // SAFETY: signal 0 only queries the test-owned child's existence.
            if unsafe { libc::kill(pid, 0) } == -1 {
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::ESRCH)
                );
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the worker group must have exited and been reaped before the assertion");
    // The child is gone; only the watcher's parked state remains to test.
    tokio::time::pause();

    assert!(
        tokio::time::timeout(Duration::from_millis(500), watchers.recv_failure())
            .await
            .is_err(),
        "a clean post-start exit must park rather than fail the run"
    );
}

#[tokio::test]
async fn owned_cleanup_timeout_retains_controller_scratch() {
    let scratch = ScratchLease::new().expect("create scratch");
    let scratch_path = scratch.path().to_path_buf();
    let mut watchers = ControllerProcessWatchers::default();
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    watchers.spawn_blocking(move || {
        started_tx.send(()).expect("signal blocking watcher start");
        let _ = release_rx.recv();
        String::new()
    });
    tokio::time::timeout(Duration::from_secs(1), started_rx)
        .await
        .expect("blocking watcher start deadline")
        .expect("wait for blocking watcher start");
    // spawn_blocking suppresses Tokio's automatic time advance. Arm the
    // cleanup timer before explicitly stepping it, keeping the blocking job
    // gated throughout. Resume before the watchdog so it is genuinely live.
    tokio::time::pause();
    {
        let cleanup = watchers.shutdown_with_timeout(Duration::from_millis(1));
        tokio::pin!(cleanup);
        assert!(futures::poll!(&mut cleanup).is_pending());
        tokio::time::advance(Duration::from_millis(2)).await;
        tokio::time::resume();
        assert!(
            tokio::time::timeout(Duration::from_secs(1), cleanup)
                .await
                .expect("armed cleanup timer must expire while the blocking job remains gated")
                .is_err()
        );
    }
    drop(watchers);

    let retained_path = scratch.retain_after_incomplete_teardown();
    assert_eq!(retained_path, scratch_path);
    assert!(retained_path.exists());
    std::fs::remove_dir_all(retained_path).expect("remove retained scratch");
    drop(release_tx);
}

#[cfg(unix)]
#[tokio::test]
async fn start_marker_refuses_fifo_without_blocking() {
    use std::os::unix::ffi::OsStrExt;

    let temporary = tempfile::tempdir().expect("temporary marker directory");
    let marker = temporary.path().join("controller-start.fifo");
    let marker_bytes = std::ffi::CString::new(marker.as_os_str().as_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(marker_bytes.as_ptr(), 0o600) }, 0);

    // Allow executor scheduling under a busy full suite, but require the
    // actual exclusive-create refusal, not the marker's deadline fallback.
    let error = tokio::time::timeout(
        Duration::from_secs(5),
        record_controller_start_marker(&marker),
    )
    .await
    .expect("FIFO marker refusal must not block")
    .expect_err("FIFO marker path must be refused");
    assert_eq!(
        error
            .downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind),
        Some(std::io::ErrorKind::AlreadyExists),
        "existing FIFO must be refused before opening: {error:#}"
    );
}

/// Production hub bootstrap serves registration, heartbeat and byte-exact
/// artifact delivery on the same Velo instance without an enabling toggle.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hub_bootstrap_serves_register_and_artifact() {
    use aiperf_engine::distributed::artifact_velo::probe::ship_worker_group_artifacts_velo;
    use aiperf_engine::distributed::transport::WorkerGroupClient;
    use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo};
    use aiperf_engine::distributed::transport::velo_transport::VeloWorkerGroupClient;
    use aiperf_engine::distributed::{ControllerTransport, WorkerGroupMessage};

    let dir = tempfile::tempdir().unwrap();
    let src_dir = dir.path().join("worker-group-src");
    std::fs::create_dir_all(&src_dir).unwrap();
    let rel = "inputs.json";
    std::fs::write(src_dir.join(rel), vec![3u8; 50_000]).unwrap();
    let landing = dir.path().join("landing");

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let endpoint = format!("tcp://{addr}");
    let velo = build_velo(BindSpec::TcpListener(listener))
        .await
        .expect("hub velo");
    let controller_peer = velo.messenger().peer_info();
    let run = run_with_dataset(synthetic_dataset(None));
    let (projection, slots) =
        aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract(&run).unwrap();
    let material = aiperf_core::protocol::controller::PrivateBootstrapMaterial::generate(
        aiperf_core::protocol::controller::join::TrustMode::Token,
        slots.clone(),
    )
    .unwrap();
    let worker_material = material.for_worker(slots).unwrap();
    let guard = aiperf_engine::distributed::admitted_session::AdmittedSessionGuard::controller(
        material.trust(),
        1,
    )
    .unwrap();
    let admission = aiperf_engine::distributed::admission_probe::Admission::prepare(
        &material,
        &projection,
        vec![projection.clone()],
        std::sync::Arc::clone(&guard),
        aiperf_engine::distributed::phaser::Phaser::with_planned_membership(1),
        None,
    )
    .unwrap();
    let phaser = admission.phaser().clone();
    phaser.advance(aiperf_engine::distributed::phaser::PhaseTransition::ShardsAvailable(1));
    let allowed: std::collections::HashSet<String> = [rel.to_owned()].into_iter().collect();

    let (mut transport, receiver, _server, _pull_plane) = build_distributed_hub(
        velo,
        admission,
        endpoint.clone(),
        Some((landing.clone(), allowed)),
    )
    .await
    .expect("build hub");
    let receiver = receiver.expect("artifact receiver mounted");

    // A worker group dials the hub by its tcp:// coordinate (the same anchor), registers,
    // and ships a heartbeat surfaced by the hub-mounted worker-group↔controller handlers.
    let worker_group_velo = build_velo(BindSpec::TcpLoopback)
        .await
        .expect("worker group velo");
    let connected =
        aiperf_engine::distributed::transport::connect::probe::connect_controller_until(
            &worker_group_velo,
            &endpoint,
            aiperf_engine::distributed::transport::connect::probe::RegistrationDeadline::after(
                std::time::Duration::from_secs(3),
            ),
        )
        .await
        .unwrap();
    let worker_guard = aiperf_engine::distributed::admitted_session::AdmittedSessionGuard::worker(
        material.trust(),
        0,
    )
    .unwrap();
    let mut worker_group = VeloWorkerGroupClient::new(
        std::sync::Arc::clone(&worker_group_velo),
        controller_peer.clone(),
        std::sync::Arc::clone(&worker_guard),
    )
    .expect("connect");
    let reply = aiperf_engine::distributed::admission_probe::join_worker(
        &worker_group_velo,
        &connected,
        &worker_material,
        &worker_guard,
        None,
        aiperf_engine::distributed::transport::connect::probe::RegistrationDeadline::after(
            std::time::Duration::from_secs(3),
        ),
        &mut aiperf_engine::distributed::admission_probe::Startup::default(),
    )
    .await
    .unwrap();
    assert_eq!(reply.run.benchmark_id, run.benchmark_id);

    use aiperf_core::model::distributed::heartbeat::HeartbeatAccumulator;
    let mut acc = HeartbeatAccumulator::new();
    acc.observe(Some(20.0), Some(5.0), Some(50.0));
    let hb = acc.snapshot(1, Default::default(), Default::default());
    worker_group
        .send(&WorkerGroupMessage::Heartbeat {
            worker_group_id: 0,
            heartbeat: Box::new(hb),
        })
        .await
        .expect("ship heartbeat");
    match transport
        .recv()
        .await
        .expect("recv")
        .expect("some")
        .payload()
        .clone()
    {
        WorkerGroupMessage::Heartbeat {
            worker_group_id, ..
        } => assert_eq!(worker_group_id, 0),
        other => panic!("expected heartbeat, got {other:?}"),
    }

    // The admission's phaser is always mounted on this same host. An earlier
    // dataset generation must not release START before successful preflight.
    use aiperf_engine::distributed::phaser::PhaseTransition;
    let mut phases = tokio::time::timeout(
        Duration::from_secs(3),
        aiperf_engine::distributed::transport::phaser_velo::PhaserClient::subscribe_for_probe(
            std::sync::Arc::clone(&worker_group_velo),
            &controller_peer,
            0,
            &worker_guard,
        ),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(
        phases.next().await.unwrap().transition,
        PhaseTransition::ShardsAvailable(1)
    );
    assert!(!phaser.is_started());
    assert!(
        phaser
            .complete_gate(aiperf_engine::distributed::admission_probe::START_GATE_ID)
            .is_none()
    );
    worker_group
        .send(&WorkerGroupMessage::Preflight {
            worker_group_id: 0,
            result: Ok(()),
        })
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), transport.await_all_preflight())
        .await
        .unwrap()
        .unwrap();
    phaser
        .complete_gate(aiperf_engine::distributed::admission_probe::START_GATE_ID)
        .unwrap();
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(3), phases.next())
            .await
            .unwrap()
            .unwrap()
            .transition,
        PhaseTransition::Started
    );

    // And the `/artifact` plugin streams a file over the same anchor.
    ship_worker_group_artifacts_velo(
        &worker_group_velo,
        &controller_peer,
        0,
        &worker_guard,
        &src_dir,
        &[rel.to_owned()],
    )
    .await
    .expect("ship artifact over hub");
    receiver
        .wait_for_worker_groups(std::iter::once(0), std::time::Duration::from_secs(30))
        .await
        .expect("artifact barrier");
    assert_eq!(
        std::fs::read(landing.join("worker-group-0").join(rel)).unwrap(),
        vec![3u8; 50_000],
        "hub-mode artifact landed byte-identical"
    );
    phaser.finalize();
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(3), phases.next())
            .await
            .unwrap()
            .unwrap()
            .transition,
        PhaseTransition::Done
    );
    assert!(
        tokio::time::timeout(Duration::from_secs(3), phases.next())
            .await
            .unwrap()
            .is_none(),
        "finalize must reach the worker before hub teardown"
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_uds_binding_is_connectable_and_cleans_up_after_its_lifetime() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::managed_uds_binding_is_connectable_and_cleans_up_after_its_lifetime"
        ),
        &[("AIPERF_DISTRIBUTED_LOCAL_TRANSPORT", Some("uds"))],
    ) {
        return;
    }
    let binding = local_binding().expect("managed uds binding");
    let ControllerBinding {
        bind,
        worker_group_coordinate,
        local_uds_dir: guard,
        ..
    } = binding;
    let socket = match &bind {
        BindSpec::UdsPath(path) => path.clone(),
        _ => panic!("the uds transport must bind a Unix socket"),
    };
    let directory = guard
        .as_ref()
        .expect("a managed uds binding holds its directory guard")
        .path()
        .to_path_buf();
    assert_eq!(socket.parent(), Some(directory.as_path()));
    assert_eq!(
        std::fs::metadata(&directory).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert_eq!(
        worker_group_coordinate,
        format!("uds://{}", socket.display())
    );

    // The managed socket answers a peer over UDS.
    let controller = aiperf_engine::distributed::transport::connect::build_velo(bind)
        .await
        .expect("build controller velo over uds");
    const ECHO: &str = "aiperf.test.managed_uds_echo";
    controller
        .register_handler(velo::Handler::unary_handler(ECHO, |ctx| Ok(Some(ctx.payload))).build())
        .unwrap();
    let client_dir = tempfile::tempdir().unwrap();
    let client = aiperf_engine::distributed::transport::connect::build_velo(BindSpec::UdsPath(
        client_dir.path().join("client.sock"),
    ))
    .await
    .expect("build client velo over uds");
    client.register_peer(controller.peer_info()).unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        client
            .refresh_handlers(controller.instance_id())
            .await
            .unwrap();
        let handlers = client
            .available_handlers(controller.instance_id())
            .await
            .unwrap();
        assert!(handlers.iter().any(|handler| handler == ECHO));
    })
    .await
    .expect("a peer reaches the managed uds handler");
    drop(client);
    drop(controller);

    // The managed directory is removed only when the guard's lifetime ends.
    assert!(directory.exists());
    drop(guard);
    assert!(!directory.exists());
}
