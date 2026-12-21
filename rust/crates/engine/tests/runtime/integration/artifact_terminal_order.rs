// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise both production finalizers with an externally held artifact acknowledgment.
//! Measurement-only cases use SimClock; native OTLP keeps its real I/O clock.
//! The channel handshake has no authored timing delay.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use aiperf_core::protocol::protocol_dto::ArtifactSpec;
use aiperf_engine::kernel::distributed_hooks::{
    DistributedExecutionHooks, DistributedOtelDrainRelease, DistributedRecordsShipper,
    DistributedWorkerGroupLiveSink, WorkerGroupPartitionPayload, WorkerGroupPhaseSignal,
};
use aiperf_engine::kernel::event_writer::Sequencer;
use aiperf_engine::runtime::application::{Application, EnvelopeV2, OperationV2};
use aiperf_engine::runtime::extensions::{
    AIPerfRegistry, AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory, ExtensionError,
};
use serde_json::{Value, json};

use crate::runtime_integration::native_graph_fixtures::seeded_document;

#[derive(Debug, Default)]
struct LiveDelivery {
    final_observation: AtomicBool,
    closed: AtomicBool,
}

impl DistributedWorkerGroupLiveSink for LiveDelivery {
    fn offer(
        &self,
        _: i64,
        _: Vec<aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupPhaseState>,
        _: u64,
        _: &mut dyn FnMut() -> aiperf_core::model::distributed::heartbeat::MetricsHeartbeat,
    ) {
    }
    fn finish(
        &self,
        _: aiperf_engine::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation,
    ) {
        self.final_observation.store(true, Ordering::SeqCst);
    }
    fn finish_delivery(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }
    fn offer_memory_inventory(
        &self,
        _: aiperf_core::protocol::runner_v2::event::MemoryInventoryV2,
    ) {
    }
}

#[derive(Debug)]
struct Hooks {
    events: Arc<Mutex<Vec<&'static str>>>,
    entered: mpsc::Sender<()>,
    release: Mutex<Option<mpsc::Receiver<()>>>,
    live: Arc<LiveDelivery>,
}

#[async_trait::async_trait(?Send)]
impl DistributedExecutionHooks for Hooks {
    async fn ship_artifacts_if_enabled(
        &self,
        directory: &Path,
        _: &ArtifactSpec,
        _: &[PathBuf],
    ) -> anyhow::Result<()> {
        assert!(self.live.final_observation.load(Ordering::SeqCst));
        assert!(
            !self.live.closed.load(Ordering::SeqCst),
            "liveness must span final-observation upload"
        );
        // The upload boundary sees closed, canonical files, not a measurement
        // snapshot taken later to make the ordering assertion pass.
        let records = identities(&directory.join("records.jsonl"));
        assert_eq!(records.len(), 3);
        assert_eq!(records, identities(&directory.join("raw.jsonl")));
        self.events.lock().unwrap().push("upload");
        let release = self.release.lock().unwrap().take().unwrap();
        self.entered.send(()).unwrap();
        // Blocking only this test reactor keeps the SimClock idle pump from
        // interpreting an intentionally external acknowledgment as a deadlock.
        release.recv_timeout(std::time::Duration::from_secs(30))?;
        self.events.lock().unwrap().push("done");
        Ok(())
    }

    fn wait_for_terminal_write_test_gate(&self, _: &Path) -> anyhow::Result<()> {
        assert!(
            self.live.closed.load(Ordering::SeqCst),
            "close liveness after terminal, before late-write gate"
        );
        self.events.lock().unwrap().push("post_terminal");
        Ok(())
    }

    fn has_artifact_upload_barrier(&self, _: &ArtifactSpec, _: &[PathBuf]) -> anyhow::Result<bool> {
        Ok(true)
    }

    fn records_shipper_from_env(
        &self,
    ) -> anyhow::Result<Option<Box<dyn DistributedRecordsShipper>>> {
        Ok(Some(Box::new(Shipper(self.events.clone()))))
    }

    fn worker_group_live_sink_from_env(
        &self,
        _: &str,
    ) -> anyhow::Result<Option<Arc<dyn DistributedWorkerGroupLiveSink>>> {
        Ok(Some(self.live.clone()))
    }

    fn controller_resolved_tokenizer_repository(&self, _: &str) -> Option<String> {
        None
    }

    async fn await_controller_phase_advance(&self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }

    async fn send_controller_phase_signal(
        &self,
        _: &str,
        _: WorkerGroupPhaseSignal,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    async fn connect_credit_work_source(
        &self,
        _: u32,
    ) -> anyhow::Result<Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>>
    {
        Ok(None)
    }
}

#[derive(Debug)]
struct Shipper(Arc<Mutex<Vec<&'static str>>>);

#[async_trait::async_trait(?Send)]
impl DistributedRecordsShipper for Shipper {
    fn ship(&self, _: WorkerGroupPartitionPayload) -> anyhow::Result<()> {
        self.0.lock().unwrap().push("terminal_plain");
        Ok(())
    }

    async fn ship_waiting_for_report_commit(
        &self,
        _: WorkerGroupPartitionPayload,
    ) -> anyhow::Result<Box<dyn DistributedOtelDrainRelease>> {
        self.0.lock().unwrap().push("terminal_otel");
        Ok(Box::new(Release(self.0.clone())))
    }
}

struct Release(Arc<Mutex<Vec<&'static str>>>);

#[async_trait::async_trait(?Send)]
impl DistributedOtelDrainRelease for Release {
    async fn await_report_commit(
        &mut self,
        _: std::time::Duration,
        has_artifact_upload_barrier: bool,
    ) -> anyhow::Result<bool> {
        // Other groups can still be uploading after this group's DONE.
        assert!(has_artifact_upload_barrier);
        self.0.lock().unwrap().push("report_commit");
        Ok(false)
    }

    async fn acknowledge_drained(self: Box<Self>) -> anyhow::Result<()> {
        unreachable!("fixture deliberately abandons only the telemetry tail")
    }
}

struct RegistryFactory(Arc<Hooks>);
impl AIPerfRegistryFactory for RegistryFactory {
    fn build(&self) -> Result<AIPerfRegistry, ExtensionError> {
        let mut registry = BuiltinAIPerfRegistryFactory.build()?;
        registry
            .register_distributed_hooks(self.0.clone())
            .map_err(|error| ExtensionError::rejected(error.to_string()))?;
        Ok(registry)
    }
}

fn identities(path: &Path) -> BTreeSet<String> {
    let text = std::fs::read_to_string(path).unwrap();
    let rows: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 3, "{}", path.display());
    let ids: BTreeSet<_> = rows
        .iter()
        .map(|row| {
            assert!(row["error"].is_null(), "{row}");
            row["metadata"]["x_request_id"].as_str().unwrap().to_owned()
        })
        .collect();
    assert_eq!(ids.len(), rows.len());
    ids
}

fn ordering_case(graph: bool, otel: bool) {
    let temporary = tempfile::tempdir().unwrap();
    let artifacts = temporary.path().join("artifacts");
    let mut document = seeded_document(temporary.path());
    document["artifact_dir"] = json!(artifacts);
    if !graph {
        document["cfg"]["datasets"] = json!([{
            "type": "synthetic", "entries": 3, "sampling": "sequential", "turn_delay_ratio": 1.0,
            "prompts": {"batch_size": 1, "isl": {"mean": 8.0, "stddev": 0.0}, "osl": {"mean": 2.0, "stddev": 0.0},
                "random_corpus_style": aiperf_core::config::model::random_range::RandomCorpusStyle::default()}
        }]);
        document["cfg"]["phases"] = json!([{"type": "concurrency", "name": "profiling",
            "concurrency": 1, "requests": 3, "exclude_from_results": false, "seamless": false}]);
        document["cfg"]["artifacts"]
            .as_object_mut()
            .unwrap()
            .remove("outputs_path");
    }
    if otel {
        // Native OTLP owns real I/O; only the measurement-only cases can use DES.
        document["cfg"]["transport"]["clock"] = json!("real");
        document["cfg"]["export"] = json!({
            "visibility": aiperf_core::model::report::export_config::MetricVisibility::default(),
            "genai_perf": {"enabled": false, "json": false, "csv": false},
            "console_txt": {"enabled": false, "width": 140, "title": "ordering",
                "metrics": {}, "model_names": ["mock"], "usage_diff_threshold_pct": 5.0,
                "osl_mismatch_threshold_pct": 5.0, "osl_mismatch_max_tokens": 5.0},
            "otel": {
            "enabled": true, "endpoint": "http://127.0.0.1:9/v1/metrics",
            "stream_metrics_enabled": true, "stream_timing_enabled": false,
            "resource_attributes": {}, "max_batch_records": 1000,
            "flush_interval_seconds": 60.0
        }});
    }
    let events = Arc::new(Mutex::new(Vec::new()));
    let (entered, waiting) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let live = Arc::new(LiveDelivery::default());
    let hooks = Arc::new(Hooks {
        events: events.clone(),
        entered,
        release: Mutex::new(Some(gate)),
        live: live.clone(),
    });
    let app = Application::new(
        format!("blake3:{}", "a".repeat(64)),
        &RegistryFactory(hooks),
        aiperf_engine::runtime::execution_factories::native_execution_factories(),
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new(),
        ),
    )
    .unwrap();
    let observed = events.clone();
    let observer = std::thread::spawn(move || {
        waiting
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap();
        let while_held = observed.lock().unwrap().clone();
        release.send(()).unwrap();
        while_held
    });
    let result = app.handle_v2(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Execute,
            run: serde_json::from_value(document).unwrap(),
        },
        &Sequencer::new(),
        None,
    );
    assert_eq!(result.exit_code, 0, "{:?}", result.response);
    assert!(
        live.closed.load(Ordering::SeqCst),
        "delivery closes after the complete producer returns"
    );
    let while_held = observer.join().unwrap();
    assert_eq!(
        while_held,
        ["upload"],
        "no terminal publication while DONE is held"
    );
    let expected = if otel {
        vec![
            "upload",
            "done",
            "terminal_otel",
            "post_terminal",
            "report_commit",
        ]
    } else {
        vec!["upload", "done", "terminal_plain", "post_terminal"]
    };
    assert_eq!(*events.lock().unwrap(), expected);
    let report: Value =
        serde_json::from_slice(&std::fs::read(artifacts.join("aiperf-v2.json")).unwrap()).unwrap();
    assert_eq!(
        report
            .pointer("/metrics/request_count/series/0/stats/total")
            .and_then(Value::as_f64),
        Some(3.0)
    );
    assert_eq!(
        report
            .pointer("/metrics/completed_request_count/series/0/stats/value")
            .and_then(Value::as_f64),
        Some(3.0)
    );
    assert_eq!(
        identities(&artifacts.join("records.jsonl")),
        identities(&artifacts.join("raw.jsonl"))
    );
}

macro_rules! ordering_test {
    ($name:ident, $graph:expr, $otel:expr) => {
        #[test]
        fn $name() {
            if aiperf_test_support::isolation::ran_in_child(
                concat!(module_path!(), "::", stringify!($name)),
                &[
                    ("AIPERF_WORKER_GROUP_ID", Some("0")),
                    ("AIPERF_WORKER_GROUP_COUNT", Some("1")),
                ],
            ) {
                return;
            }
            ordering_case($graph, $otel);
        }
    };
}

ordering_test!(scheduled_plain_waits_for_artifact_done, false, false);
ordering_test!(graph_plain_waits_for_artifact_done, true, false);
ordering_test!(scheduled_otel_waits_for_artifact_done, false, true);
ordering_test!(graph_otel_waits_for_artifact_done, true, true);
