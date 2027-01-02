// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production scheduled (linear) engine retained-memory census: raw census
//! artifacts, admission-before-dispatch and drained-final lifecycle
//! boundaries, and no-live suppression.

use std::{
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

use aiperf_core::clock::SimClock;
use aiperf_engine::kernel::{
    control_reader::LiveGpuTelemetry,
    event_writer,
    event_writer::{Sequencer, WriterOutcome},
};
use serde_json::{Value, json};
use {
    aiperf_engine::capture::execute::live_publisher::LivePublisherInputs,
    aiperf_engine::runtime::application::Application,
    aiperf_engine::runtime::application::EnvelopeV2,
    aiperf_engine::runtime::application::OperationV2,
    aiperf_engine::runtime::coordinator::ResponseV2,
    aiperf_engine::runtime::execution_factories::native_execution_factories,
    aiperf_engine::runtime::extensions::BuiltinAIPerfRegistryFactory,
    aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver,
    aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver,
};

const DEADLINE: Duration = Duration::from_secs(30);

/// One non-streaming chat completion for the fixture server.
const CHAT_COMPLETION: &str = concat!(
    "{\"id\":\"test\",\"object\":\"chat.completion\",\"created\":0,\"model\":\"mock\",",
    "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},",
    "\"finish_reason\":\"stop\"}],",
    "\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1,\"total_tokens\":5}}"
);

#[derive(Clone, Default)]
struct CapturedEvents(Arc<Mutex<Vec<u8>>>);

impl Write for CapturedEvents {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct Fixture {
    scratch: tempfile::TempDir,
    requests: Arc<AtomicUsize>,
}

impl Fixture {
    fn new() -> Self {
        let scratch = tempfile::tempdir().unwrap();
        std::fs::create_dir(scratch.path().join("artifacts")).unwrap();
        Self {
            scratch,
            requests: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn artifacts(&self) -> PathBuf {
        self.scratch.path().join("artifacts")
    }

    fn execute(&self, url: &str, live_inputs: bool, transport: Value) -> Vec<Value> {
        let application = Application::new(
            format!("blake3:{}", "1".repeat(64)),
            &BuiltinAIPerfRegistryFactory,
            native_execution_factories(),
            Arc::new(BuiltinRunnerGraphInputAdapterResolver::new()),
            Arc::new(BuiltinRunnerDatasetInputAdapterResolver::new()),
            Arc::new(
                aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new(
                ),
            ),
        )
        .unwrap();
        // The strict endpoint wire requires every materialized member; the
        // fixture builds on the endpoint owner's declared defaults.
        let mut endpoint = aiperf_core::config::model::endpoint::Endpoint::materialized(
            "chat",
            vec![url.to_owned()],
        );
        endpoint.streaming = false;
        let run = serde_json::from_value(json!({
            "benchmark_id": "linear-inventory", "artifact_dir": self.artifacts(),
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "mock"}]},
                "endpoint": serde_json::to_value(&endpoint).unwrap(),
                "datasets": [{"type": "synthetic", "entries": 2, "sampling": "sequential",
                    "turn_delay_ratio": 1.0,
                    "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {"value": 4.0}, "osl": {"value": 1.0}}}],
                "phases": [{"type": "concurrency", "name": "profiling",
                            "exclude_from_results": false, "seamless": false, "requests": 2, "concurrency": 1}],
                "transport": transport,
                "runtime": serde_json::to_value(aiperf_core::config::model::runtime::Runtime {
                    workers: Some(1),
                    ..Default::default()
                })
                .unwrap()
            },
            "cli_command": null, "label": "", "random_seed": 42,
            "planned_replay_traces": [], "sweep_id": null, "trial": 0,
            "variation": null, "variables": {}
        }))
        .unwrap();
        let output = CapturedEvents::default();
        let (events, writer) = event_writer::spawn(
            output.clone(),
            SimClock::new(),
            event_writer::EVENT_WRITE_DEADLINE,
        );
        let sequencer = Arc::new(Sequencer::new());
        let live = live_inputs.then(|| LivePublisherInputs {
            events: events.clone(),
            sequencer: sequencer.clone(),
            live_gpu_telemetry: LiveGpuTelemetry::unavailable(),
            owned_tree: None,
            memory_census_trigger: None,
            defer_complete_readiness_to_caller: false,
            complete_readiness: Arc::new(std::sync::OnceLock::new()),
        });
        let result = application.handle_v2(
            EnvelopeV2 {
                protocol_version: 2,
                operation: OperationV2::Execute,
                run,
            },
            &sequencer,
            live,
        );
        let ResponseV2::Terminal(terminal) = result.response else {
            panic!("execution must return a terminal");
        };
        let terminal_json = serde_json::to_value(terminal.as_ref()).unwrap();
        assert!(matches!(
            events.finish(&sequencer, *terminal),
            WriterOutcome::Completed
        ));
        assert!(matches!(writer.join().unwrap(), WriterOutcome::Completed));
        assert_eq!(result.exit_code, 0, "{terminal_json:#}");
        let bytes = output.0.lock().unwrap();
        String::from_utf8_lossy(&bytes)
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }
}

fn artifact(directory: &Path, point: &str) -> Value {
    serde_json::from_slice(
        &std::fs::read(directory.join(format!("memory_inventory_{point}.json"))).unwrap(),
    )
    .unwrap()
}

fn root(artifact: &Value) -> &Value {
    artifact["scopes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|scope| scope["scope"]["kind"] == "root")
        .expect("real root census")
}

/// The scheduled census contract at both publication points: honest coverage,
/// the actual prepared-dataset owners, and no graph-engine claims.
fn assert_scheduled(artifact: &Value) {
    assert_eq!(artifact["event"], "memory_inventory");
    assert_eq!(artifact["artifact_version"], 1);
    assert_eq!(artifact["benchmark_id"], "linear-inventory");
    assert!(artifact.get("sequence").is_none());
    let coverage = &artifact["coverage"];
    assert_eq!(coverage["workers_observed"], 0);
    assert_eq!(coverage["workers_expected"], 0);
    assert_eq!(coverage["workers_unavailable"], json!([]));
    let present = coverage["classes_present"].as_array().unwrap();
    assert_eq!(
        present.len(),
        2,
        "the scheduled census claims only the classes it walked: {present:?}"
    );
    for class in ["plans_arenas", "shared_store"] {
        assert!(present.iter().any(|value| value == class));
    }
    let absent = coverage["classes_absent"].as_array().unwrap();
    for class in ["active_sinks", "pins", "worker_statics"] {
        assert!(absent.iter().any(|value| value == class));
    }
    let note = coverage["residency_note"].as_str().unwrap();
    assert!(note.contains("scheduled engine retained census"), "{note}");
    assert!(note.contains("NOT a zero-worker claim"), "{note}");
    // The default dispatcher census seam declares no worker-local targets, so
    // no worker scope rows exist and the root row stands alone.
    assert_eq!(artifact["scopes"].as_array().unwrap().len(), 1);
    let footprint = &root(artifact)["footprint"];
    assert_eq!(footprint["overflowed"], false);
    assert_eq!(footprint["diagnostic_allocations_included"], false);
    assert!(
        footprint["accounted_bytes"].as_u64().unwrap() > 0,
        "the admitted resident dataset accounts real bytes"
    );
    let components = footprint["components"].as_array().unwrap();
    for owner in ["dataset.root.resident_owner", "dataset.conversations"] {
        assert!(
            components.iter().any(|row| row["name"] == owner),
            "missing actual prepared-dataset owner {owner}"
        );
    }
    assert!(
        !components
            .iter()
            .any(|row| row["name"].as_str().unwrap().starts_with("graph.")),
        "no graph-engine owner may appear on a scheduled census"
    );
    let untracked = footprint["untracked_owners"].as_array().unwrap();
    assert!(
        untracked
            .iter()
            .any(|value| value == "scheduled.phase_plans"),
        "phase plans stay labelled unknown, never silently omitted: {untracked:?}"
    );
    assert!(
        !untracked
            .iter()
            .any(|value| value.as_str().unwrap().starts_with("graph.")),
        "no graph-engine unknown label may appear on a scheduled census"
    );
}

#[test]
fn production_scheduled_artifacts_bracket_dispatch_and_drain() {
    let fixture = Fixture::new();
    let artifacts = fixture.artifacts();
    let requests = fixture.requests.clone();
    let (last_arrived_tx, last_arrived_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Arc::new(Mutex::new(release_rx));
    // Boundary violations inside the server handler are reported, not panicked:
    // a panic there would kill only the connection task and hide the message.
    let (violations_tx, violations_rx) = mpsc::channel::<String>();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let shutdown = Arc::new(tokio::sync::Notify::new());
    let server_shutdown = shutdown.clone();
    // The server thread gets its own clones; the harness keeps `artifacts`,
    // `requests`, and `fixture` for the mid-flight and post-run assertions.
    let server_artifacts = artifacts.clone();
    let server_requests = requests.clone();
    let server = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async move {
            let router = axum::Router::new().fallback(move |body: axum::body::Bytes| {
                let artifacts = server_artifacts.clone();
                let requests = server_requests.clone();
                let last_arrived_tx = last_arrived_tx.clone();
                let release_rx = release_rx.clone();
                let violations_tx = violations_tx.clone();
                async move {
                    let request: Value = serde_json::from_slice(&body).unwrap();
                    assert!(!request["messages"].as_array().unwrap().is_empty());
                    let ordinal = requests.fetch_add(1, Ordering::SeqCst) + 1;
                    if ordinal == 1 && !artifacts.join("memory_inventory_admission.json").exists() {
                        // Lifecycle boundary: the admission census is published
                        // after preparation and before the first dispatched
                        // turn.
                        let _ = violations_tx.send(
                            "the production admission census precedes the first dispatched turn"
                                .to_owned(),
                        );
                    }
                    // Every in-flight request proves the final census has not
                    // run: final follows the drained run, never dispatch.
                    if artifacts.join("memory_inventory_final.json").exists() {
                        let _ = violations_tx.send(format!(
                            "the final census must not exist while request {ordinal} is in flight"
                        ));
                    }
                    if ordinal == 2 {
                        // Hold the last response until the harness observes the
                        // missing final artifact mid-flight, then release the
                        // drain. The run cannot reach terminal processing while
                        // this response is withheld.
                        last_arrived_tx.send(()).unwrap();
                        tokio::task::spawn_blocking(move || {
                            release_rx.lock().unwrap().recv_timeout(DEADLINE).unwrap()
                        })
                        .await
                        .unwrap();
                    }
                    ([("content-type", "application/json")], CHAT_COMPLETION)
                }
            });
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            tokio::time::timeout(DEADLINE, async move {
                axum::serve(listener, router)
                    .with_graceful_shutdown(async move { server_shutdown.notified().await })
                    .await
            })
            .await
            .unwrap()
            .unwrap();
        });
    });
    let worker = {
        let url = format!("http://{address}/v1");
        // The fixture (and its tempdir) must outlive the run: return it so the
        // artifact reads below happen before any cleanup.
        std::thread::spawn(move || {
            let events = fixture.execute(&url, true, json!({"type": "http"}));
            (events, fixture)
        })
    };
    // The run is now blocked on the withheld final response: no final census
    // may exist before the dispatch pipeline drains past it.
    last_arrived_rx
        .recv_timeout(DEADLINE)
        .expect("the run reaches its last request");
    assert!(
        !artifacts.join("memory_inventory_final.json").exists(),
        "the final census must not exist while the last request is in flight"
    );
    release_tx.send(()).unwrap();
    let (events, _fixture) = worker.join().unwrap();
    shutdown.notify_one();
    server.join().unwrap();
    assert!(requests.load(Ordering::SeqCst) >= 2);
    // Handler-side boundary checks report here with their original messages.
    let violations = violations_rx.try_iter().collect::<Vec<_>>();
    assert!(
        violations.is_empty(),
        "lifecycle boundary violations: {violations:?}"
    );
    let admission = artifact(&artifacts, "admission");
    let final_census = artifact(&artifacts, "final");
    assert_scheduled(&admission);
    assert_scheduled(&final_census);
    assert_eq!(admission["revision"], 0);
    assert_eq!(final_census["revision"], 1);
    assert!(
        final_census["observed_at_ns"].as_i64().unwrap()
            >= admission["observed_at_ns"].as_i64().unwrap()
    );
    let memory_events = events
        .iter()
        .filter(|event| event["event"] == "memory_inventory")
        .collect::<Vec<_>>();
    assert_eq!(memory_events.len(), 2);
    for (event, census) in memory_events.iter().zip([&admission, &final_census]) {
        assert_eq!(event["point"], census["point"]);
        assert_eq!(event["revision"], census["revision"]);
        assert_eq!(event["coverage"], census["coverage"]);
    }
    assert!(
        events
            .windows(2)
            .all(|pair| pair[0]["sequence"].as_u64().unwrap()
                < pair[1]["sequence"].as_u64().unwrap())
    );
    let report: Value =
        serde_json::from_slice(&std::fs::read(artifacts.join("aiperf-v2.json")).unwrap()).unwrap();
    assert_eq!(
        report["metrics"]["request_error_rate"]["series"][0]["stats"]["value"],
        0.0
    );
    assert_eq!(
        report["metrics"]["input_sequence_length"]["series"][0]["stats"]["count"],
        2
    );
}

#[test]
fn production_scheduled_without_live_inputs_emits_no_inventory_artifacts() {
    let fixture = Fixture::new();
    let events = fixture.execute(
        "http://127.0.0.1:8000/v1",
        false,
        json!({"type": "dry_run", "clock": "real", "ttft_ms": 1, "itl_ms": 1}),
    );
    assert!(
        !fixture
            .artifacts()
            .join("memory_inventory_admission.json")
            .exists()
    );
    assert!(
        !fixture
            .artifacts()
            .join("memory_inventory_final.json")
            .exists()
    );
    assert!(
        !events
            .iter()
            .any(|event| event["event"] == "memory_inventory")
    );
}
