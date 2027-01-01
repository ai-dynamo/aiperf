// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The completion pipeline against the fake apiserver.
//!
//! Ports the cluster-facing halves of the oracle's completion-handler,
//! completion-adversarial and completion-index-adversarial tests: the
//! identity fences are real GETs against the fake's store, the JobSet delete
//! is a real DELETE with the UID precondition, the runs index is a real
//! SQLite database, and the Kubernetes events are recorded through the
//! engine's poster.
//!
//! Where the Python tests monkeypatch a helper to seize an exact call
//! boundary (e.g. deleting the exports from inside the JobSet delete), these
//! tests use the fake apiserver's request observer to interleave the same
//! effect at the real Kubernetes effect boundary — a stronger check of the
//! same ordering.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aiperf_core::kubernetes_contracts::vocabulary::annotations;
use aiperf_kube::operator::config::OperatorConfig;
use aiperf_kube::operator::engine::clock::EngineClock;
use aiperf_kube::operator::engine::error::{EngineError, HandlerError};
use aiperf_kube::operator::engine::events::{EventApi, PostingSettings, spawn_poster};
use aiperf_kube::operator::engine::handler::{HandlerArgs, HandlerKind, HandlerOutcome, Reason};
use aiperf_kube::operator::engine::patch::Patch;
use aiperf_kube::operator::handlers::HandlerContext;
use aiperf_kube::operator::handlers::reconcile::status_builder::StatusBuilder;
use aiperf_kube::operator::handlers::reconcile::timestamp;
use aiperf_kube::operator::objects::environment::ManifestEnvironment;
use aiperf_kube::runs_index::RunsIndex;
use aiperf_results::results_layout::{
    epoch_key_from_body, mark_ready_marker_cancelled, ready_marker_path, resolve_latest, run_dir,
};
use serde_json::{Map, Value, json};

use crate::operator_handlers_integration::fake_kube::FakeKube;

use aiperf_kube::operator::engine::cancellation::CancellationRegistry;

/// The authored epoch anchor every test clock shares (2023-11-14T22:13:20Z).
const NOW_NS: i64 = 1_700_000_000_000_000_000;
const NAMESPACE: &str = "aiperf-prod";
const JOB_ID: &str = "bench-7f2a";
const JOBSET: &str = "aiperf-bench-7f2a";
const UID: &str = "6f1c2b04-8a5d-4d1b-9c7e-2f0a1b3c4d5e";
const CREATION_TS: &str = "2023-11-14T22:13:00Z";

/// One event recorded through the engine poster.
#[derive(Clone, Debug, PartialEq)]
struct RecordedEvent {
    kind: String,
    reason: String,
    message: String,
}

#[derive(Clone, Default)]
struct RecordingEvents {
    events: Arc<Mutex<Vec<RecordedEvent>>>,
}

impl EventApi for RecordingEvents {
    fn post_event<'a>(
        &'a self,
        _namespace: &'a str,
        body: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
        self.events.lock().unwrap().push(RecordedEvent {
            kind: body["type"].as_str().unwrap_or("").to_owned(),
            reason: body["reason"].as_str().unwrap_or("").to_owned(),
            message: body["message"].as_str().unwrap_or("").to_owned(),
        });
        Box::pin(async { Ok(()) })
    }
}

/// The test context: fake apiserver client, simulated clock, a tempdir
/// results root, and a real runs index.
struct Harness {
    ctx: HandlerContext,
    _root: tempfile::TempDir,
    results_dir: PathBuf,
    events: RecordingEvents,
}

fn harness(fake: &FakeKube, env: &[(&str, &str)]) -> Harness {
    harness_with_index(fake, env, false)
}

fn harness_with_index(fake: &FakeKube, env: &[(&str, &str)], read_only_index: bool) -> Harness {
    crate::operator_handlers_integration::fake_kube::initialize_crypto_provider();
    let root = tempfile::tempdir().expect("tempdir");
    let index_path = root.path().join(".aiperf_index.sqlite");
    let index = if read_only_index {
        // Create the schema with a writer, then reopen read-only so every
        // index write fails — the completion must degrade, not corrupt.
        drop(RunsIndex::open(&index_path).expect("create schema"));
        RunsIndex::open_readonly(&index_path).expect("readonly index")
    } else {
        RunsIndex::open(&index_path).expect("open index")
    };
    let clock = EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), NOW_NS)
        .expect("clock");
    let env: BTreeMap<String, String> = env
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    Harness {
        ctx: HandlerContext::new(
            fake.client(),
            clock,
            Arc::new(OperatorConfig::from_map(&env).expect("config")),
            Arc::new(ManifestEnvironment::default()),
            root.path().to_owned(),
            Arc::new(index),
            Rc::new(CancellationRegistry::new(200)),
            Some(PathBuf::from("/unused/native-aiperf")),
        ),
        results_dir: root.path().to_owned(),
        _root: root,
        events: RecordingEvents::default(),
    }
}

/// Build the AIPerfJob body the completion handler consumes.
fn job_body(claimed: Option<&str>) -> Value {
    // An unclaimed body carries NO annotations key: the claim patch's
    // `add /metadata/annotations {}` op is part of the golden op list.
    let mut metadata = json!({
        "name": JOB_ID,
        "namespace": NAMESPACE,
        "uid": UID,
        "creationTimestamp": CREATION_TS,
        "generation": 1,
        "resourceVersion": "1",
    });
    if let Some(claimed) = claimed {
        metadata["annotations"] = json!({annotations::COMPLETION_CLAIMED: claimed});
    }
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": metadata,
        "spec": {
            "benchmark": {
                "models": {"items": [{"name": "meta-llama/Llama-3-8B"}]},
                "endpoint": {"urls": ["http://vllm.prod.svc:8000"]},
            }
        },
        "status": {
            "phase": "Running",
            "jobId": JOB_ID,
            "jobSetName": JOBSET,
            "workers": {"ready": 4, "total": 4},
            "startTime": "2023-11-14T22:12:20Z",
        },
    })
}

/// The epoch the fixture body derives.
fn epoch(body: &Value) -> String {
    epoch_key_from_body(body).expect("epoch")
}

/// Seed the fake apiserver with the AIPerfJob (and, by default, its owned
/// JobSet so the success-path delete has a target).
fn seed(fake: &FakeKube, body: &Value, with_jobset: bool) {
    use sha2::{Digest as _, Sha256};
    let run = json!({"kind": "aiperf.controller-projection", "version": 1, "projection": {"run": {"cfg": {"artifacts": {"export_stem": null}}}, "slots": []}}).to_string();
    let digest = format!("sha256:{:x}", Sha256::digest(run.as_bytes()));
    let cm = aiperf_kube::operator::objects::config_map::run_config_config_map(
        JOB_ID,
        NAMESPACE,
        UID,
        1,
        &digest,
        &digest,
        &run,
        &aiperf_kube::operator::handlers::create::aiperfjob_owner_reference(JOB_ID, UID),
    )
    .unwrap();
    fake.insert(
        "",
        "v1",
        "configmaps",
        NAMESPACE,
        &format!("{JOBSET}-config"),
        cm,
    );
    fake.insert(
        "aiperf.nvidia.com",
        "v1alpha1",
        "aiperfjobs",
        NAMESPACE,
        JOB_ID,
        body.clone(),
    );
    if with_jobset {
        fake.insert(
            "jobset.x-k8s.io",
            "v1alpha2",
            "jobsets",
            NAMESPACE,
            JOBSET,
            json!({
                "apiVersion": "jobset.x-k8s.io/v1alpha2",
                "kind": "JobSet",
                "metadata": {
                    "name": JOBSET,
                    "namespace": NAMESPACE,
                    "uid": "jobset-uid-1",
                    "ownerReferences": [{
                        "apiVersion": "aiperf.nvidia.com/v1alpha1",
                        "kind": "AIPerfJob",
                        "name": JOB_ID,
                        "uid": UID,
                        "controller": true,
                        "blockOwnerDeletion": true,
                    }],
                },
            }),
        );
    }
}

fn jobset_deleted(fake: &FakeKube) -> bool {
    let expected =
        format!("/apis/jobset.x-k8s.io/v1alpha2/namespaces/{NAMESPACE}/jobsets/{JOBSET}");
    fake.requests().iter().any(|request| {
        request.method == "DELETE" && request.path.split('?').next() == Some(expected.as_str())
    })
}

/// `handle_completion` the way the lifecycle caller runs it: a fresh
/// StatusBuilder over the body's status, finalized after the handler returns.
async fn run_completion(
    harness: &Harness,
    body: &Value,
    result: Option<aiperf_kube::operator::handlers::completion_fetch::ControllerFetchResult>,
) -> (HandlerOutcome, Map<String, Value>, Vec<RecordedEvent>) {
    let outcome_slot: Rc<RefCell<Option<HandlerOutcome>>> = Rc::new(RefCell::new(None));
    let overlay_slot: Rc<RefCell<Option<Map<String, Value>>>> = Rc::new(RefCell::new(None));
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let poster = spawn_poster(
                Rc::new(harness.events.clone()),
                PostingSettings::default(),
                harness.ctx.clock().clone(),
            );
            let args = HandlerArgs {
                kind: HandlerKind::Cause(Reason::Update),
                body: Rc::new(body.clone()),
                patch: Rc::new(RefCell::new(Patch::new())),
                old: Rc::new(None),
                new: Rc::new(None),
                diff: Rc::new(Vec::new()),
                initial: false,
                deleted: false,
                event_type: None,
                retry: 0,
                started_utc_ns: harness.ctx.clock().now_utc_ns(),
                runtime: Duration::ZERO,
                events: poster.sink(),
                clock: harness.ctx.clock().clone(),
            };
            let mut builder = StatusBuilder::new(args.body.get("status"));
            let outcome = match result {
                Some(result) => {
                    aiperf_kube::operator::handlers::completion::handle_completion_with_result(
                        &harness.ctx,
                        &args,
                        NAMESPACE,
                        JOBSET,
                        JOB_ID,
                        &mut builder,
                        result,
                        Some(UID),
                        body.pointer("/status/controllerFailure")
                            .and_then(Value::as_str),
                    )
                    .await
                }
                None => {
                    aiperf_kube::operator::handlers::completion::handle_completion(
                        &harness.ctx,
                        &args,
                        NAMESPACE,
                        JOBSET,
                        JOB_ID,
                        &mut builder,
                        Some(UID),
                    )
                    .await
                }
            };
            let now = timestamp::format_timestamp(
                chrono::DateTime::from_timestamp(NOW_NS / 1_000_000_000, 0).expect("ts"),
            );
            let overlay = builder.finalize(&now);
            let Value::Object(overlay) = overlay else {
                unreachable!("the builder finalizes to an object");
            };
            *overlay_slot.borrow_mut() = Some(overlay);
            *outcome_slot.borrow_mut() = Some(outcome);
            for _ in 0..10 {
                tokio::task::yield_now().await;
            }
            poster.stop().await;
        })
        .await;
    let events = harness.events.events.lock().unwrap().clone();
    let outcome = outcome_slot.borrow_mut().take().expect("outcome");
    let overlay = overlay_slot.borrow_mut().take().expect("overlay");
    (outcome, overlay, events)
}

fn write_export(root: &Path, ns: &str, job: &str, epoch: &str, name: &str, payload: &[u8]) {
    let dir = run_dir(root, ns, job, epoch);
    std::fs::create_dir_all(&dir).expect("mkdir");
    std::fs::write(dir.join(name), payload).expect("write");
}

fn metrics_payload() -> Value {
    json!({
        "metrics": {
            "request_throughput": {"avg": 4772.5, "p50": 4500.0, "p99": 5100.0, "unit": "req/s"},
            "request_latency": {"avg": 96.5, "p50": 71.2, "p99": 900.2, "unit": "ms"},
            "time_to_first_token": {"avg": 71.1, "p99": 240.0, "unit": "ms"},
            "request_count": {"avg": 8192.0, "unit": "requests"},
            "error_request_count": {"avg": 0.0, "unit": "requests"},
        },
        "input_config": {
            "models": {"items": [{"name": "meta-llama/Llama-3-8B"}]},
            "endpoint": {"urls": ["http://vllm.prod.svc:8000"]},
        },
        "start_time": "2023-11-14T22:12:20Z",
        "end_time": "2023-11-14T22:13:19Z",
    })
}

fn fetch_result(
    metrics: Option<Value>,
    downloaded: &[&str],
    checkpoints: &[&str],
    error: &str,
) -> aiperf_kube::operator::handlers::completion_fetch::ControllerFetchResult {
    aiperf_kube::operator::handlers::completion_fetch::ControllerFetchResult {
        metrics,
        downloaded: downloaded.iter().map(|s| (*s).to_owned()).collect(),
        checkpoints: checkpoints.iter().map(|s| (*s).to_owned()).collect(),
        error: error.to_owned(),
    }
}

/// A fresh claim timestamp one second behind the clock anchor.
fn fresh_claim() -> String {
    timestamp::format_timestamp(
        chrono::DateTime::from_timestamp(NOW_NS / 1_000_000_000 - 1, 0).expect("ts"),
    )
}

fn conditions_by_type(overlay: &Map<String, Value>) -> std::collections::HashMap<String, &Value> {
    overlay
        .get("conditions")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .filter_map(|c| Some((c["type"].as_str()?.to_owned(), c)))
                .collect()
        })
        .unwrap_or_default()
}

// ============================================================================
// handle_completion: terminal publication against the fake apiserver
// ============================================================================

#[tokio::test]
async fn partial_tree_without_key_exports_marks_failed() {
    // The transient retry gate is disabled here (budget 0) so the direct
    // Failed path runs, matching the Python test's settings patch.
    let fake = FakeKube::start().await;
    let harness = harness(
        &fake,
        &[("AIPERF_RESULTS_TRANSIENT_FETCH_RETRY_BUDGET_SEC", "0")],
    );
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, true);

    let (outcome, overlay, events) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            Some(json!({"metrics": {"request_throughput": {"avg": 101.0}}})),
            &["inputs.json", "checkpoints/run0.parquet"],
            &["checkpoints/run0.parquet"],
            "controller results incomplete: missing profile_export_aiperf.json",
        )),
    )
    .await;

    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Failed"));
    let conditions = conditions_by_type(&overlay);
    assert_eq!(conditions["ResultsAvailable"]["status"], json!("False"));
    assert!(
        conditions["ResultsAvailable"]["message"]
            .as_str()
            .expect("message")
            .contains("missing profile_export_aiperf.json")
    );
    assert!(!events.iter().any(|event| event.reason == "Completed"));
    assert!(
        !jobset_deleted(&fake),
        "a failed fetch keeps the JobSet for retry"
    );
}

#[tokio::test]
async fn retained_terminal_failure_cannot_be_promoted_by_disk_exports() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let connection =
        rusqlite::Connection::open(harness.results_dir.join(".aiperf_index.sqlite")).unwrap();
    connection
        .execute_batch(
            "CREATE TRIGGER require_atomic_failure_insert BEFORE INSERT ON runs
         WHEN NEW.phase = 'Failed' AND NEW.error IS NULL
         BEGIN SELECT RAISE(ABORT, 'Failed must publish its cause atomically'); END;
         CREATE TRIGGER require_atomic_failure_update BEFORE UPDATE ON runs
         WHEN NEW.phase = 'Failed' AND NEW.error IS NULL
         BEGIN SELECT RAISE(ABORT, 'Failed must publish its cause atomically'); END;",
        )
        .unwrap();
    let mut body = job_body(Some(&fresh_claim()));
    body["status"]["controllerFailure"] = json!("Controller executor failed (exit 1)");
    seed(&fake, &body, true);
    let epoch = epoch(&body);
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.json",
        &serde_json::to_vec(&metrics_payload()).unwrap(),
    );
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.csv",
        b"metric,value\n",
    );
    let (outcome, overlay, events) = run_completion(
        &harness,
        &body,
        Some(fetch_result(None, &[], &[], "connection refused")),
    )
    .await;
    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], "Failed");
    assert!(
        overlay["error"]
            .as_str()
            .unwrap()
            .contains("executor failed")
    );
    assert!(!events.iter().any(|event| event.reason == "Completed"));
    assert!(events.iter().any(|event| event.reason == "Failed"));
    let marker: Value = serde_json::from_slice(
        &std::fs::read(ready_marker_path(&run_dir(
            &harness.results_dir,
            NAMESPACE,
            JOB_ID,
            &epoch,
        )))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(marker["terminal_phase"], "Failed");
    assert_eq!(marker["terminal_error"], overlay["error"]);
    assert_eq!(marker["was_cancelled"], false);
    let conditions = conditions_by_type(&overlay);
    assert_eq!(conditions["ResultsAvailable"]["status"], "True");
    assert_eq!(
        conditions["ResultsAvailable"]["reason"],
        "TerminalFailureResultsStored"
    );
    assert!(
        !jobset_deleted(&fake),
        "failed-run artifacts and pods remain for diagnosis"
    );
    let row = harness
        .ctx
        .index()
        .get_run(NAMESPACE, JOB_ID, &epoch)
        .unwrap()
        .unwrap();
    assert_eq!(row.phase, "Failed");
    assert_eq!(row.error.as_deref(), overlay["error"].as_str());
    assert!(row.file_count > 0);
    let narrow = harness
        .ctx
        .index()
        .get_run_narrow_metrics(NAMESPACE, JOB_ID, Some(&epoch))
        .unwrap()
        .unwrap();
    assert_eq!(narrow["request_throughput_avg"], json!(4772.5));
}

#[tokio::test]
async fn files_only_success_latches_complete_condition() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, true);
    let epoch = epoch(&body);
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.json",
        &serde_json::to_vec(&metrics_payload()).unwrap(),
    );
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.csv",
        b"metric,value\n",
    );

    let (outcome, overlay, events) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            None,
            &["profile_export_aiperf.json", "profile_export_aiperf.csv"],
            &[],
            "",
        )),
    )
    .await;

    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Completed"));
    let conditions = conditions_by_type(&overlay);
    assert_eq!(conditions["ResultsAvailable"]["status"], json!("True"));
    assert_eq!(conditions["Complete"]["status"], json!("True"));
    assert_eq!(conditions["Failed"]["status"], json!("False"));
    assert_eq!(overlay["summary"]["request_latency"]["p99"], json!(900.2));
    assert_eq!(
        overlay["runEpoch"],
        Value::from(epoch.parse::<i64>().unwrap())
    );
    assert!(
        overlay["resultsPath"]
            .as_str()
            .expect("path")
            .ends_with(&epoch)
    );
    // The terminal transition clears the controller columns with explicit nulls.
    assert_eq!(overlay["currentPhase"], Value::Null);
    assert_eq!(overlay["subPhase"], Value::Null);

    // The JobSet delete carried the UID precondition, and the events fired in
    // order: results stored, then completed.
    assert!(jobset_deleted(&fake));
    let requests = fake.requests();
    let delete = requests
        .iter()
        .find(|request| request.method == "DELETE")
        .expect("delete request");
    assert_eq!(
        delete.body["preconditions"]["uid"],
        json!("jobset-uid-1"),
        "the delete is fenced on the owned JobSet's UID"
    );
    let completed = events
        .iter()
        .find(|event| event.reason == "Completed")
        .expect("completed event");
    assert_eq!(completed.kind, "Normal");
    assert_eq!(
        completed.message,
        format!("Benchmark {JOB_ID} completed successfully in 60.0s")
    );
    let stored = events
        .iter()
        .find(|event| event.reason == "ResultsStored")
        .expect("results stored event");
    assert_eq!(stored.kind, "Normal");
    assert!(stored.message.starts_with("Stored 2 result files to "));

    // The index row is Succeeded, latest, and carries the summary blob.
    let row = harness
        .ctx
        .index()
        .get_run(NAMESPACE, JOB_ID, &epoch)
        .expect("row")
        .expect("present");
    assert_eq!(row.phase, "Succeeded");
    assert_eq!(row.error, None);
    assert!(row.is_latest);
    let blob = harness
        .ctx
        .index()
        .get_summary_blob(NAMESPACE, JOB_ID, &epoch)
        .expect("blob")
        .expect("present");
    let decoded: Value =
        serde_json::from_slice(&aiperf_kube::runs_index::zstd_decompress(&blob).expect("zst"))
            .expect("json");
    assert_eq!(
        decoded["metrics"]["request_throughput"]["avg"],
        json!(4772.5)
    );

    // Marker bytes on disk are the parity artifact.
    let dest = run_dir(&harness.results_dir, NAMESPACE, JOB_ID, &epoch);
    let marker: Value =
        serde_json::from_slice(&std::fs::read(ready_marker_path(&dest)).expect("marker"))
            .expect("marker json");
    assert_eq!(
        marker,
        json!({
            "ready": true,
            "was_cancelled": false,
            "partial": false,
            "terminal_phase": "Succeeded",
        })
    );
    assert_eq!(
        resolve_latest(&harness.results_dir, NAMESPACE, JOB_ID).expect("latest"),
        Some(epoch.clone())
    );
}

#[tokio::test]
async fn observed_readiness_survives_worker_drain_and_successful_completion() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let mut body = job_body(Some(&fresh_claim()));
    body["status"]["workers"] = json!({"ready": 0, "total": 2000});
    seed(&fake, &body, true);
    let parent_key = (
        "aiperf.nvidia.com".into(),
        "v1alpha1".into(),
        "aiperfjobs".into(),
        NAMESPACE.into(),
        JOB_ID.into(),
    );
    let mut jobset = fake
        .get(&(
            "jobset.x-k8s.io".into(),
            "v1alpha2".into(),
            "jobsets".into(),
            NAMESPACE.into(),
            JOBSET.into(),
        ))
        .unwrap();
    jobset["spec"] = json!({"replicatedJobs": [{"name": "workers", "replicas": 10}]});
    for (ready, succeeded) in [(10, 0), (5, 5), (0, 10)] {
        body = fake.get(&parent_key).unwrap();
        assert_eq!(body["status"]["phase"], json!("Running"));
        jobset["status"] = json!({"replicatedJobsStatus": [
            {"name": "workers", "ready": ready, "succeeded": succeeded, "failed": 0},
        ]});
        aiperf_kube::operator::handlers::monitor::handle_jobset_progress_event(
            &harness.ctx,
            &aiperf_kube::operator::engine::events::EventSink::detached(),
            &body,
            &jobset,
            NAMESPACE,
            JOB_ID,
        )
        .await
        .unwrap();
        let stored = fake.get(&parent_key).unwrap();
        let condition = stored["status"]["conditions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|condition| condition["type"] == "WorkersReady")
            .unwrap();
        assert_eq!(condition["status"], json!("True"));
        assert_eq!(condition["reason"], json!("WorkersReady"));
        assert_eq!(condition["message"], json!("10 of 10 worker pod(s) ready"));
    }
    body = fake.get(&parent_key).unwrap();
    let epoch = epoch(&body);
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.json",
        &serde_json::to_vec(&metrics_payload()).unwrap(),
    );
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.csv",
        b"metric,value\n",
    );
    let (outcome, overlay, _) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            None,
            &["profile_export_aiperf.json", "profile_export_aiperf.csv"],
            &[],
            "",
        )),
    )
    .await;
    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Completed"));
    let conditions = conditions_by_type(&overlay);
    assert_eq!(conditions["WorkersReady"]["status"], json!("True"));
    assert_eq!(conditions["WorkersReady"]["reason"], json!("WorkersReady"));
    assert_eq!(conditions["Complete"]["status"], json!("True"));
}

#[tokio::test]
async fn completion_does_not_turn_unobserved_or_partial_readiness_true() {
    for readiness in [
        None,
        Some(("False", "0 of 10 worker pod(s) ready")),
        Some(("False", "5 of 10 worker pod(s) ready")),
        Some(("True", "10 of 10 worker pod(s) ready")),
    ] {
        let fake = FakeKube::start().await;
        let harness = harness(&fake, &[]);
        let mut body = job_body(Some(&fresh_claim()));
        let expected = readiness.map(|(status, message)| {
            json!({
                "type": "WorkersReady", "status": status,
                "reason": if status == "True" { "WorkersReady" } else { "WorkersStarting" },
                "message": message, "lastTransitionTime": "2023-11-14T22:12:20Z",
            })
        });
        if let Some(condition) = &expected {
            body["status"]["conditions"] = json!([condition]);
        }
        seed(&fake, &body, true);
        let epoch = epoch(&body);
        write_export(
            &harness.results_dir,
            NAMESPACE,
            JOB_ID,
            &epoch,
            "profile_export_aiperf.json",
            &serde_json::to_vec(&metrics_payload()).unwrap(),
        );
        write_export(
            &harness.results_dir,
            NAMESPACE,
            JOB_ID,
            &epoch,
            "profile_export_aiperf.csv",
            b"metric,value\n",
        );
        let (outcome, overlay, _) = run_completion(
            &harness,
            &body,
            Some(fetch_result(
                None,
                &["profile_export_aiperf.json", "profile_export_aiperf.csv"],
                &[],
                "",
            )),
        )
        .await;
        assert!(outcome.is_ok());
        assert_eq!(overlay["phase"], json!("Completed"));
        let conditions = conditions_by_type(&overlay);
        assert_eq!(conditions["Complete"]["status"], json!("True"));
        assert_eq!(
            conditions.get("WorkersReady").copied(),
            expected.as_ref(),
            "terminal success cannot fabricate or replace a readiness observation"
        );
    }
}

#[tokio::test]
async fn losing_the_export_during_the_jobset_delete_fails_closed() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, true);
    let epoch = epoch(&body);
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.json",
        &serde_json::to_vec(&metrics_payload()).unwrap(),
    );
    let export =
        run_dir(&harness.results_dir, NAMESPACE, JOB_ID, &epoch).join("profile_export_aiperf.json");

    // Delete the export at the exact JobSet-delete boundary, then let the
    // delete succeed: the post-delete revalidation must demote the run.
    let observer_file = export.clone();
    fake.observe(move |request| {
        if request.method == "DELETE" && request.path.contains("/jobsets/") {
            let _ = std::fs::remove_file(&observer_file);
        }
    });

    let (outcome, overlay, events) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            Some(json!({"metrics": {"request_throughput": {"avg": 1.0}}})),
            &["profile_export_aiperf.json"],
            &[],
            "",
        )),
    )
    .await;

    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Failed"));
    let conditions = conditions_by_type(&overlay);
    assert_eq!(conditions["ResultsAvailable"]["status"], json!("False"));
    assert_eq!(conditions["Complete"]["status"], json!("False"));
    assert_eq!(conditions["Failed"]["status"], json!("True"));
    assert!(!events.iter().any(|event| event.reason == "Completed"));
    assert!(!events.iter().any(|event| event.reason == "ResultsStored"));
}

#[tokio::test]
async fn fresh_transient_fetch_failure_retries_instead_of_terminalizing() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, true);

    let (outcome, overlay, events) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            Some(json!({"metrics": {"throughput": 100}})),
            &[],
            &[],
            "ConnectionResetError: controller closed mid-stream",
        )),
    )
    .await;

    // The transient gate raises BEFORE any terminal write: no phase, no
    // conditions, no events, and the JobSet survives for the retry.
    let error = outcome.expect_err("transient retry must requeue");
    let message = error.to_string();
    assert!(
        message.contains(&format!("{NAMESPACE}/{JOB_ID}")),
        "{message}"
    );
    assert!(message.contains("ConnectionResetError"), "{message}");
    assert!(
        message.contains("claim age 1.0s of 60s budget"),
        "{message}"
    );
    match error {
        HandlerError::Temporary { delay, .. } => {
            assert_eq!(delay, Some(Duration::from_secs_f64(5.0)));
        }
        other => panic!("expected a temporary retry, got {other:?}"),
    }
    assert!(!overlay.contains_key("phase"), "{overlay:?}");
    assert!(!overlay.contains_key("conditions"), "{overlay:?}");
    assert!(events.is_empty(), "{events:?}");
    assert!(!jobset_deleted(&fake));
}

#[tokio::test]
async fn far_future_claim_does_not_retry_transient_fetch_failure() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(Some("2999-01-01T00:00:00Z"));
    seed(&fake, &body, true);

    let (outcome, overlay, _) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            Some(json!({"metrics": {"throughput": 100}})),
            &[],
            &[],
            "ConnectionResetError: controller closed mid-stream",
        )),
    )
    .await;

    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Failed"));
    let conditions = conditions_by_type(&overlay);
    assert_eq!(
        conditions["ResultsAvailable"]["reason"],
        json!("ResultsFetchFailed")
    );
}

#[tokio::test]
async fn transient_fetch_failure_after_the_budget_marks_failed() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    // The claim is 120 seconds old; the default budget is 60.
    let stale_claim = timestamp::format_timestamp(
        chrono::DateTime::from_timestamp(NOW_NS / 1_000_000_000 - 120, 0).expect("ts"),
    );
    let body = job_body(Some(&stale_claim));
    seed(&fake, &body, true);

    let (outcome, overlay, _) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            Some(json!({"metrics": {"throughput": 100}})),
            &[],
            &[],
            "ConnectionResetError: controller closed mid-stream",
        )),
    )
    .await;

    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Failed"));
    let conditions = conditions_by_type(&overlay);
    assert_eq!(
        conditions["ResultsAvailable"]["reason"],
        json!("ResultsFetchFailed")
    );
}

#[tokio::test]
async fn transient_retry_without_a_claim_annotation_falls_through() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(None);
    seed(&fake, &body, true);

    let (outcome, overlay, _) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            Some(json!({"metrics": {"throughput": 100}})),
            &[],
            &[],
            "ConnectionResetError",
        )),
    )
    .await;

    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Failed"));
}

#[tokio::test]
async fn cancellation_after_the_claim_skips_fetch_and_status() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, true);
    harness
        .ctx
        .cancellation()
        .request(&CancellationRegistry::job_key(NAMESPACE, JOB_ID, Some(UID)));

    // No result is supplied and NO fetch provider is installed: if the
    // pipeline reached the fetch it would fail loudly. Ok(None) with an empty
    // overlay proves the short-circuit.
    let (outcome, overlay, events) = run_completion(&harness, &body, None).await;
    assert!(outcome.is_ok());
    assert!(!overlay.contains_key("phase"), "{overlay:?}");
    assert!(!overlay.contains_key("conditions"), "{overlay:?}");
    assert!(events.is_empty());
    assert!(!jobset_deleted(&fake));
}

#[tokio::test]
async fn incomplete_export_fails_status_marker_and_index_despite_healthy_live_metrics() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, true);
    let epoch = epoch(&body);
    let reason = "Run stopped before all records were processed.";
    let mut summary = metrics_payload();
    summary["was_cancelled"] = json!(false);
    summary["is_complete"] = json!(false);
    summary["incomplete_reason"] = json!(reason);
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.json",
        &serde_json::to_vec(&summary).unwrap(),
    );
    harness
        .ctx
        .index()
        .upsert_run_created(NAMESPACE, JOB_ID, &epoch, &body["spec"])
        .expect("seed row");
    let live = json!({"metrics": {"request_error_rate": {"avg": 0.0}}});
    let (outcome, overlay, events) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            Some(live),
            &["profile_export_aiperf.json"],
            &[],
            "",
        )),
    )
    .await;

    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], "Failed");
    assert_eq!(overlay["error"], reason);
    assert!(jobset_deleted(&fake));
    assert_eq!(
        conditions_by_type(&overlay)["ResultsAvailable"]["status"],
        "True"
    );
    assert!(!events.iter().any(|event| event.reason == "Completed"));
    let dest = run_dir(&harness.results_dir, NAMESPACE, JOB_ID, &epoch);
    let marker: Value =
        serde_json::from_slice(&std::fs::read(ready_marker_path(&dest)).unwrap()).unwrap();
    assert_eq!(marker["terminal_phase"], "Failed");
    assert_eq!(marker["terminal_error"], reason);
    let row = harness
        .ctx
        .index()
        .get_run(NAMESPACE, JOB_ID, &epoch)
        .unwrap()
        .unwrap();
    assert_eq!(row.phase, "Failed");
    assert_eq!(row.error.as_deref(), Some(reason));
}

#[tokio::test]
async fn exported_cancellation_reaches_status_marker_and_index() {
    for export_kind in ["json", "native_csv"] {
        let fake = FakeKube::start().await;
        let harness = harness(&fake, &[]);
        let mut body = job_body(Some(&fresh_claim()));
        body["status"]["phases"] = json!({"profiling": {
            "requestsCompleted": 15, "requestsTotal": 10000, "isRecordsComplete": false
        }});
        seed(&fake, &body, true);
        let epoch = epoch(&body);
        let mut payload = metrics_payload();
        payload["was_cancelled"] = json!(true);
        payload["requests_cancelled"] = json!(3);
        let downloaded: Vec<&str> = if export_kind == "json" {
            payload["is_complete"] = json!(false);
            write_export(
                &harness.results_dir,
                NAMESPACE,
                JOB_ID,
                &epoch,
                "profile_export_aiperf.json",
                &serde_json::to_vec(&payload).unwrap(),
            );
            vec!["profile_export_aiperf.json"]
        } else {
            write_export(
                &harness.results_dir,
                NAMESPACE,
                JOB_ID,
                &epoch,
                "aiperf-v2.json",
                &serde_json::to_vec(&json!({"summary": {"was_cancelled": true}})).unwrap(),
            );
            write_export(
                &harness.results_dir,
                NAMESPACE,
                JOB_ID,
                &epoch,
                "profile_export_aiperf.csv",
                b"metric,value\n",
            );
            vec!["aiperf-v2.json", "profile_export_aiperf.csv"]
        };
        harness
            .ctx
            .index()
            .upsert_run_created(NAMESPACE, JOB_ID, &epoch, &body["spec"])
            .expect("seed row");

        let (outcome, overlay, _) = run_completion(
            &harness,
            &body,
            Some(fetch_result(
                Some(json!({"metrics": payload["metrics"].clone()})),
                &downloaded,
                &[],
                "",
            )),
        )
        .await;

        assert!(outcome.is_ok(), "{export_kind}");
        assert_eq!(overlay["phase"], json!("Cancelled"), "{export_kind}");
        assert!(jobset_deleted(&fake), "{export_kind}");
        assert_ne!(
            overlay
                .get("phases")
                .and_then(|p| p.pointer("/profiling/isRecordsComplete")),
            Some(&json!(true)),
            "{export_kind}"
        );
        assert_eq!(overlay["error"], Value::Null, "{export_kind}");
        let dest = run_dir(&harness.results_dir, NAMESPACE, JOB_ID, &epoch);
        let marker: Value =
            serde_json::from_slice(&std::fs::read(ready_marker_path(&dest)).expect("marker"))
                .expect("marker json");
        assert_eq!(marker["was_cancelled"], json!(true), "{export_kind}");
        assert_eq!(
            marker["terminal_phase"],
            json!("Cancelled"),
            "{export_kind}"
        );
        let row = harness
            .ctx
            .index()
            .get_run(NAMESPACE, JOB_ID, &epoch)
            .expect("row")
            .expect("present");
        assert_eq!(row.phase, "Cancelled", "{export_kind}");
        assert_eq!(row.error, None, "{export_kind}");
    }
}

#[tokio::test]
async fn cancellation_accepted_during_index_update_wins_the_staged_status() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, true);
    let epoch = epoch(&body);
    let mut payload = metrics_payload();
    payload["was_cancelled"] = json!(false);
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.json",
        &serde_json::to_vec(&payload).unwrap(),
    );
    harness
        .ctx
        .index()
        .upsert_run_created(NAMESPACE, JOB_ID, &epoch, &body["spec"])
        .expect("seed row");

    // The cancellation lands at the JobSet-delete boundary (the observer
    // writes the intent and flips the marker, exactly as on_cancel does); the
    // late cancel-intent re-check after the index update must catch it.
    let dest = run_dir(&harness.results_dir, NAMESPACE, JOB_ID, &epoch);
    let observer_dest = dest.clone();
    fake.observe(move |request| {
        if request.method == "DELETE" && request.path.contains("/jobsets/") {
            // The marker may not exist yet at the delete boundary; the intent
            // file is what the pipeline's late cancel check reads, and the
            // later marker write honors it.
            let _ = mark_ready_marker_cancelled(&observer_dest);
        }
    });

    let (outcome, overlay, events) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            Some(json!({"metrics": payload["metrics"].clone()})),
            &["profile_export_aiperf.json"],
            &[],
            "",
        )),
    )
    .await;

    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Cancelled"));
    assert_eq!(overlay["error"], Value::Null);
    let marker: Value =
        serde_json::from_slice(&std::fs::read(ready_marker_path(&dest)).expect("marker"))
            .expect("marker json");
    assert_eq!(marker["terminal_phase"], json!("Cancelled"));
    let row = harness
        .ctx
        .index()
        .get_run(NAMESPACE, JOB_ID, &epoch)
        .expect("row")
        .expect("present");
    assert_eq!(row.phase, "Cancelled");
    assert_eq!(row.error, None);
    assert!(events.iter().any(|event| event.reason == "Cancelled"));
    assert!(!events.iter().any(|event| event.reason == "Completed"));
}

#[tokio::test]
async fn index_upsert_failure_keeps_results_available_and_degrades() {
    let fake = FakeKube::start().await;
    let harness = harness_with_index(&fake, &[], true);
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, true);
    let epoch = epoch(&body);
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.json",
        &serde_json::to_vec(&metrics_payload()).unwrap(),
    );
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.csv",
        b"metric,value\n",
    );

    let (outcome, overlay, events) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            Some(json!({"metrics": metrics_payload()["metrics"].clone()})),
            &["profile_export_aiperf.json", "profile_export_aiperf.csv"],
            &[],
            "",
        )),
    )
    .await;

    // The phase still reflects the actual result — the index failure does not
    // flip the job to Failed; results are on disk.
    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Completed"));
    let conditions = conditions_by_type(&overlay);
    assert_eq!(conditions["ResultsAvailable"]["status"], json!("True"));
    assert_eq!(conditions["Complete"]["status"], json!("True"));
    assert_eq!(conditions["IndexUpdated"]["status"], json!("False"));
    assert_eq!(
        conditions["IndexUpdated"]["reason"],
        json!("IndexUpdateFailed")
    );
    assert!(
        conditions["IndexUpdated"]["message"]
            .as_str()
            .expect("message")
            .contains("Index write failed: ")
    );
    let index_event = events
        .iter()
        .find(|event| event.reason == "IndexUpdateFailed")
        .expect("index event");
    assert_eq!(index_event.kind, "Warning");
    assert!(
        index_event
            .message
            .starts_with("Job index update failed (results still on disk): ")
    );
    assert!(events.iter().any(|event| event.reason == "Completed"));
    assert!(jobset_deleted(&fake));
    assert!(
        !aiperf_kube::runs_index::catalog_is_complete(&harness.results_dir),
        "the catalog stays marked incomplete when the index write never landed"
    );
}

#[tokio::test]
async fn csv_only_success_indexes_succeeded_without_a_summary_blob() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let mut body = job_body(Some(&fresh_claim()));
    body["status"]["summary"] = json!({"request_count":{"avg":999},"request_latency":{"p99":999}});
    seed(&fake, &body, true);
    let epoch = epoch(&body);
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.csv",
        b"metric,value\n",
    );

    let (outcome, overlay, _) = run_completion(
        &harness,
        &body,
        Some(fetch_result(None, &["profile_export_aiperf.csv"], &[], "")),
    )
    .await;

    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Completed"));
    assert!(
        overlay.get("summary").is_none(),
        "CSV publication preserves summary by omission"
    );
    let mut merged = body["status"].clone();
    json_patch::merge(&mut merged, &Value::Object(overlay.clone()));
    assert_eq!(merged["summary"], body["status"]["summary"]);
    assert_eq!(merged["phase"], "Completed");
    let row = harness
        .ctx
        .index()
        .get_run(NAMESPACE, JOB_ID, &epoch)
        .expect("row")
        .expect("present");
    // A csv-authoritative run that succeeded is Succeeded with no error; the
    // summary blob stays unusable, and that is not a failure.
    assert_eq!(row.phase, "Succeeded");
    assert_eq!(row.error, None);
    assert!(
        harness
            .ctx
            .index()
            .get_summary_blob(NAMESPACE, JOB_ID, &epoch)
            .expect("blob")
            .is_none()
    );
    assert_eq!(
        overlay["runEpoch"],
        Value::from(epoch.parse::<i64>().unwrap())
    );
    let conditions = conditions_by_type(&overlay);
    assert_eq!(conditions["ResultsAvailable"]["status"], json!("True"));
}

#[tokio::test]
async fn sweep_child_linkage_survives_the_completed_upsert() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, true);
    let epoch = epoch(&body);
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.json",
        &serde_json::to_vec(&metrics_payload()).unwrap(),
    );
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.csv",
        b"metric,value\n",
    );
    harness
        .ctx
        .index()
        .upsert_run_created(NAMESPACE, JOB_ID, &epoch, &body["spec"])
        .expect("create");
    // The sweep-half of the linkage lives on the RUN row; the Python test
    // writes it with a direct SQL UPDATE, so do the same here.
    {
        let conn = rusqlite::Connection::open(harness.results_dir.join(".aiperf_index.sqlite"))
            .expect("open for linkage");
        conn.execute(
            "UPDATE runs SET sweep_namespace = ?1, sweep_name = ?2, sweep_epoch = ?3, \
             sweep_variation_idx = ?4 WHERE namespace = ?5 AND job_id = ?6 AND epoch = ?7",
            rusqlite::params![
                NAMESPACE,
                "token-sweep-8a4e",
                "1714064400",
                3,
                NAMESPACE,
                JOB_ID,
                epoch
            ],
        )
        .expect("linkage");
    }

    let (outcome, overlay, _) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            Some(json!({"metrics": metrics_payload()["metrics"].clone()})),
            &["profile_export_aiperf.json", "profile_export_aiperf.csv"],
            &[],
            "",
        )),
    )
    .await;
    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Completed"));
    let row = harness
        .ctx
        .index()
        .get_run(NAMESPACE, JOB_ID, &epoch)
        .expect("row")
        .expect("present");
    // The completion upsert preserved the sweep linkage already stored on
    // the run row.
    assert_eq!(row.phase, "Succeeded");
    assert_eq!(row.sweep_namespace.as_deref(), Some(NAMESPACE));
    assert_eq!(row.sweep_name.as_deref(), Some("token-sweep-8a4e"));
    assert_eq!(row.sweep_epoch.as_deref(), Some("1714064400"));
    assert_eq!(row.sweep_variation_idx, Some(3));
}

#[tokio::test]
async fn a_stale_parent_abandons_before_any_side_effect() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(Some(&fresh_claim()));
    // The live CR belongs to a replacement incarnation.
    let mut replacement = body.clone();
    replacement["metadata"]["uid"] = json!("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee");
    seed(&fake, &replacement, true);
    let epoch = epoch(&body);
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.json",
        &serde_json::to_vec(&metrics_payload()).unwrap(),
    );

    let (outcome, overlay, events) = run_completion(
        &harness,
        &body,
        Some(fetch_result(None, &["profile_export_aiperf.json"], &[], "")),
    )
    .await;
    assert!(outcome.is_ok());
    assert!(!overlay.contains_key("phase"), "{overlay:?}");
    assert!(events.is_empty());
    assert!(!jobset_deleted(&fake));
    // The ready marker was never written.
    let dest = run_dir(&harness.results_dir, NAMESPACE, JOB_ID, &epoch);
    assert!(!ready_marker_path(&dest).is_file());
}

// ============================================================================
// try_claim_completion
// ============================================================================

#[tokio::test]
async fn claim_win_patches_the_annotation_with_the_exact_ops() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(None);
    seed(&fake, &body, false);

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(claimed);
    let requests = fake.requests();
    let patch = requests
        .iter()
        .find(|request| request.method == "PATCH")
        .expect("claim patch");
    let ops = patch.body.as_array().expect("op list");
    assert_eq!(
        ops[0],
        json!({"op": "test", "path": "/metadata/uid", "value": UID})
    );
    assert_eq!(
        ops[1],
        json!({"op": "test", "path": "/metadata/resourceVersion", "value": "1"})
    );
    assert_eq!(
        ops[2],
        json!({"op": "add", "path": "/metadata/annotations", "value": {}})
    );
    let claim_op = &ops[3];
    assert_eq!(
        claim_op["path"],
        json!("/metadata/annotations/aiperf.nvidia.com~1completion-claimed")
    );
    // The claim value is the injected-clock timestamp at the anchor.
    assert_eq!(
        claim_op["value"],
        json!(timestamp::format_timestamp(
            chrono::DateTime::from_timestamp(NOW_NS / 1_000_000_000, 0).expect("ts")
        ))
    );

    // A second call resolves from the in-process latch: no new PATCH.
    let before = fake.requests().len();
    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(!claimed);
    assert_eq!(fake.requests().len(), before);
}

#[tokio::test]
async fn snapshot_claim_with_a_live_claim_loses_without_repatching() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    // Both the snapshot and the live CR carry the claim: a genuine prior
    // claim is a decisive lost race, verified against the live state.
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, false);

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(!claimed);
    assert!(
        !fake
            .requests()
            .iter()
            .any(|request| request.method == "PATCH"),
        "a confirmed live claim never re-patches"
    );
    assert!(
        fake.requests()
            .iter()
            .any(|request| request.method == "GET"),
        "the snapshot claim was verified against the live CR"
    );
}

#[tokio::test]
async fn snapshot_claim_without_a_live_claim_falls_through_to_the_atomic_patch() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    // The snapshot carries a (stale or forged) claim but the live CR does
    // not: the atomic claim still runs, guarded by the test ops.
    let body = job_body(Some(&fresh_claim()));
    let mut live = body.clone();
    live["metadata"]["annotations"] = json!({});
    seed(&fake, &live, false);

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(claimed);
    assert!(
        fake.requests()
            .iter()
            .any(|request| request.method == "PATCH")
    );
}

#[tokio::test]
async fn claim_conflict_with_a_live_claim_is_cached_as_a_lost_race() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    // The PATCH conflicts (409) and the live re-read shows the claim.
    let mut live = job_body(None);
    live["metadata"]["annotations"] = json!({annotations::COMPLETION_CLAIMED: fresh_claim()});
    seed(&fake, &live, false);
    let path =
        format!("/apis/aiperf.nvidia.com/v1alpha1/namespaces/{NAMESPACE}/aiperfjobs/{JOB_ID}");
    fake.reply(
        Some("PATCH"),
        Some(&path),
        409,
        json!({"kind": "Status", "status": "Failure", "reason": "Conflict", "code": 409}),
    );
    let body = job_body(None);

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(!claimed);
    // The lost race is cached: a second call skips the API entirely.
    let before = fake.requests().len();
    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(!claimed);
    assert_eq!(fake.requests().len(), before);
}

#[tokio::test]
async fn claim_rejected_422_is_not_cached_and_retries() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(None);
    seed(&fake, &body, false);
    let path =
        format!("/apis/aiperf.nvidia.com/v1alpha1/namespaces/{NAMESPACE}/aiperfjobs/{JOB_ID}");
    fake.reply(
        Some("PATCH"),
        Some(&path),
        422,
        json!({"kind": "Status", "status": "Failure", "reason": "UnprocessableEntity", "code": 422}),
    );

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(!claimed);
    // 422 is not cached as a lost race: the next call re-submits (and the
    // script has run out, so the store applies it for real).
    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(claimed);
    assert_eq!(
        fake.requests()
            .iter()
            .filter(|request| request.method == "PATCH")
            .count(),
        2
    );
}

/// A snapshot completion claim whose live verification fails must never be
/// treated as won. The annotation is user-writable, so only an explicit
/// `Some(false)` from the live CR proves the claim is absent; a failed read is
/// indeterminate and fails closed. Re-running the non-idempotent
/// `handle_completion` on an indeterminate read would re-fetch results,
/// re-emit events, and re-delete the JobSet.
#[tokio::test]
async fn snapshot_claim_with_a_failed_live_read_is_never_treated_as_won() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(Some(&fresh_claim()));
    // The live CR carries no claim, so a *successful* read would return
    // `Some(false)` and fall through to the atomic patch; the failing read is
    // what must change the outcome.
    let mut live = job_body(None);
    live["metadata"]["annotations"] = json!({});
    seed(&fake, &live, false);
    let path =
        format!("/apis/aiperf.nvidia.com/v1alpha1/namespaces/{NAMESPACE}/aiperfjobs/{JOB_ID}");
    fake.reply(
        Some("GET"),
        Some(&path),
        500,
        json!({"kind": "Status", "status": "Failure", "reason": "InternalError", "code": 500}),
    );

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(
        !claimed,
        "a claim must never be won when the live read failed"
    );
    assert!(
        !fake
            .requests()
            .iter()
            .any(|request| request.method == "PATCH"),
        "an unverifiable live claim must not be re-patched"
    );
    // The indeterminate read is cached as a lost race: a later tick skips the
    // apiserver entirely rather than re-running the completion.
    let before = fake.requests().len();
    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(!claimed);
    assert_eq!(fake.requests().len(), before);
}

/// The startup-failure snapshot claim takes the same fail-closed path: a
/// failed live read must not let the completion claim win against a possible
/// (but unverifiable) competing startup-failure claim.
#[tokio::test]
async fn snapshot_startup_failure_claim_with_a_failed_live_read_is_never_treated_as_won() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let mut body = job_body(None);
    body["metadata"]["annotations"] =
        json!({annotations::STARTUP_FAILURE_CLAIMED: "ImagePull:pod:container"});
    let mut live = job_body(None);
    live["metadata"]["annotations"] = json!({});
    seed(&fake, &live, false);
    let path =
        format!("/apis/aiperf.nvidia.com/v1alpha1/namespaces/{NAMESPACE}/aiperfjobs/{JOB_ID}");
    fake.reply(
        Some("GET"),
        Some(&path),
        503,
        json!({"kind": "Status", "status": "Failure", "reason": "ServiceUnavailable", "code": 503}),
    );

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(!claimed);
    assert!(
        !fake
            .requests()
            .iter()
            .any(|request| request.method == "PATCH"),
        "an unverifiable startup-failure claim must not be re-patched"
    );
}

/// A claim patch that fails with a server error other than 409/422 is not a
/// lost race: it must stay retryable so a later tick can win the claim.
#[tokio::test]
async fn claim_patch_server_error_is_not_cached_and_retries() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(None);
    seed(&fake, &body, false);
    let path =
        format!("/apis/aiperf.nvidia.com/v1alpha1/namespaces/{NAMESPACE}/aiperfjobs/{JOB_ID}");
    fake.reply(
        Some("PATCH"),
        Some(&path),
        500,
        json!({"kind": "Status", "status": "Failure", "reason": "InternalError", "code": 500}),
    );

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(!claimed);
    // Not cached: the script has run out, so the retry's patch lands for real.
    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(claimed);
    assert_eq!(
        fake.requests()
            .iter()
            .filter(|request| request.method == "PATCH")
            .count(),
        2
    );
}

/// A 409 whose live re-read also fails is indeterminate: the operator must not
/// cache a lost race it could not verify, so a later tick retries the claim.
#[tokio::test]
async fn claim_conflict_with_a_failed_reread_stays_retryable() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(None);
    seed(&fake, &body, false);
    let path =
        format!("/apis/aiperf.nvidia.com/v1alpha1/namespaces/{NAMESPACE}/aiperfjobs/{JOB_ID}");
    fake.reply(
        Some("PATCH"),
        Some(&path),
        409,
        json!({"kind": "Status", "status": "Failure", "reason": "Conflict", "code": 409}),
    );
    fake.reply(
        Some("GET"),
        Some(&path),
        503,
        json!({"kind": "Status", "status": "Failure", "reason": "ServiceUnavailable", "code": 503}),
    );

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(!claimed);
    // The conflict could not be resolved against live state, so it is not
    // cached as a lost race: the retry's patch lands for real.
    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(claimed);
    assert_eq!(
        fake.requests()
            .iter()
            .filter(|request| request.method == "PATCH")
            .count(),
        2
    );
}

#[tokio::test]
async fn snapshot_startup_failure_claim_verified_against_the_live_cr() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let mut body = job_body(None);
    body["metadata"]["annotations"] =
        json!({annotations::STARTUP_FAILURE_CLAIMED: "ImagePull:pod:container"});
    seed(&fake, &body, false);

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    // The live CR carries the startup-failure claim, so the completion claim
    // is refused — the two claims are mutually exclusive.
    assert!(!claimed);
    assert!(
        !fake
            .requests()
            .iter()
            .any(|request| request.method == "PATCH")
    );
}

// ============================================================================
// The fetch path through the installed client cache
// ============================================================================

/// A scripted results-fetch client: `download_all_results` writes the given
/// files into the destination directory and returns their names.
struct WritingClient {
    metrics: Option<Value>,
    files: Vec<(String, Vec<u8>)>,
}

impl aiperf_kube::operator::engine::fetch_client::ResultsFetchClient for WritingClient {
    fn get_metrics<'a>(
        &'a self,
        _host: &'a str,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<
                        Option<Value>,
                        aiperf_kube::operator::engine::fetch_client::FetchError,
                    >,
                > + 'a,
        >,
    > {
        let metrics = self.metrics.clone();
        Box::pin(async move { Ok(metrics) })
    }

    fn get_results_list<'a>(
        &'a self,
        _host: &'a str,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<
                        Option<Vec<Value>>,
                        aiperf_kube::operator::engine::fetch_client::FetchError,
                    >,
                > + 'a,
        >,
    > {
        // The completion pipeline never lists directly; the sweep harvest owns
        // the list-first flow and its own suite scripts this method.
        Box::pin(async move { Ok(None) })
    }

    fn download_all_results<'a>(
        &'a self,
        _host: &'a str,
        dest_dir: &'a Path,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<
                        Vec<String>,
                        aiperf_kube::operator::engine::fetch_client::FetchError,
                    >,
                > + 'a,
        >,
    > {
        let files = self.files.clone();
        Box::pin(async move {
            std::fs::create_dir_all(dest_dir).expect("mkdir");
            let mut names = Vec::new();
            for (name, bytes) in files {
                std::fs::write(dest_dir.join(&name), &bytes).expect("write");
                names.push(name);
            }
            Ok(names)
        })
    }

    fn get_progress<'a>(
        &'a self,
        _host: &'a str,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<Value, aiperf_kube::operator::engine::fetch_client::FetchError>,
                > + 'a,
        >,
    > {
        Box::pin(async move { Ok(json!({"phases": {}})) })
    }

    fn send_shutdown<'a>(
        &'a self,
        _host: &'a str,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<bool, aiperf_kube::operator::engine::fetch_client::FetchError>,
                > + 'a,
        >,
    > {
        Box::pin(async move { Ok(true) })
    }
}

struct SingleClientCache {
    client: Rc<WritingClient>,
}

impl aiperf_kube::operator::engine::fetch_client::ResultsFetchClients for SingleClientCache {
    fn acquire<'a>(
        &'a self,
        _key: &'a str,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Rc<
                        dyn aiperf_kube::operator::engine::fetch_client::ResultsFetchClient,
                    >,
                > + 'a,
        >,
    > {
        let client: Rc<dyn aiperf_kube::operator::engine::fetch_client::ResultsFetchClient> =
            self.client.clone();
        Box::pin(async move { client })
    }

    fn release<'a>(&'a self, _key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
        Box::pin(async {})
    }

    fn sidecar_client(
        &self,
    ) -> Rc<dyn aiperf_kube::operator::engine::fetch_client::ResultsFetchClient> {
        let client: Rc<dyn aiperf_kube::operator::engine::fetch_client::ResultsFetchClient> =
            self.client.clone();
        client
    }

    fn close<'a>(&'a self, _key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
        Box::pin(async {})
    }
}

#[tokio::test]
async fn handle_completion_fetches_and_publishes_through_the_client_cache() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, true);
    let epoch = epoch(&body);
    aiperf_kube::operator::engine::fetch_client::install_fetch_clients(Rc::new(
        SingleClientCache {
            client: Rc::new(WritingClient {
                metrics: Some(json!({"metrics": metrics_payload()["metrics"].clone()})),
                files: vec![(
                    "profile_export_aiperf.json".to_owned(),
                    serde_json::to_vec(&metrics_payload()).unwrap(),
                )],
            }),
        },
    ));

    let (outcome, overlay, events) = run_completion(&harness, &body, None).await;

    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Completed"));
    let conditions = conditions_by_type(&overlay);
    assert_eq!(conditions["ResultsAvailable"]["status"], json!("True"));
    assert!(jobset_deleted(&fake));
    assert!(events.iter().any(|event| event.reason == "Completed"));
    let dest = run_dir(&harness.results_dir, NAMESPACE, JOB_ID, &epoch);
    assert!(ready_marker_path(&dest).is_file());
}

#[tokio::test]
async fn claim_conflict_without_a_live_claim_stays_retryable() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    // The PATCH conflicts (409) but the live CR carries NO claim: not a lost
    // race, not cached — a later call retries and wins.
    let body = job_body(None);
    seed(&fake, &body, false);
    let path =
        format!("/apis/aiperf.nvidia.com/v1alpha1/namespaces/{NAMESPACE}/aiperfjobs/{JOB_ID}");
    fake.reply(
        Some("PATCH"),
        Some(&path),
        409,
        json!({"kind": "Status", "status": "Failure", "reason": "Conflict", "code": 409}),
    );

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(!claimed);
    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(claimed, "a 409 without a live claim must not be cached");
}

#[tokio::test]
async fn recreated_cr_uid_mismatch_never_claims() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[]);
    // The snapshot carries a claim annotation and the live CR belongs to a
    // replacement incarnation: the live re-read's UID mismatch fails safe.
    let body = job_body(Some(&fresh_claim()));
    let mut live = body.clone();
    live["metadata"]["uid"] = json!("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee");
    live["metadata"]["annotations"] = json!({});
    seed(&fake, &live, false);

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(!claimed);
    assert!(
        !fake
            .requests()
            .iter()
            .any(|request| request.method == "PATCH"),
        "a stale-identity callback never submits the claim patch"
    );
}

#[tokio::test]
async fn retention_pass_prunes_old_runs_and_drops_their_index_rows() {
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[("AIPERF_RESULTS_RETAIN_RUNS", "1")]);
    let body = job_body(Some(&fresh_claim()));
    seed(&fake, &body, true);
    let epoch = epoch(&body);

    // Two older runs besides the current one; retention keeps only the
    // protected (current) epoch.
    let older = ["1699999000000000", "1699999500000000"];
    for (index, old) in older.iter().enumerate() {
        let dir = run_dir(&harness.results_dir, NAMESPACE, JOB_ID, old);
        std::fs::create_dir_all(&dir).expect("mkdir");
        // Strictly increasing mtimes so the count policy ranks them.
        let seconds = 1_699_999_000 + index as i64 * 500;
        filetime::set_file_mtime(&dir, filetime::FileTime::from_unix_time(seconds, 0))
            .expect("set mtime");
        harness
            .ctx
            .index()
            .upsert_run_created(NAMESPACE, JOB_ID, old, &body["spec"])
            .expect("seed row");
    }
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.json",
        &serde_json::to_vec(&metrics_payload()).unwrap(),
    );
    write_export(
        &harness.results_dir,
        NAMESPACE,
        JOB_ID,
        &epoch,
        "profile_export_aiperf.csv",
        b"metric,value\n",
    );

    let (outcome, overlay, _) = run_completion(
        &harness,
        &body,
        Some(fetch_result(
            Some(json!({"metrics": metrics_payload()["metrics"].clone()})),
            &["profile_export_aiperf.json", "profile_export_aiperf.csv"],
            &[],
            "",
        )),
    )
    .await;
    assert!(outcome.is_ok());
    assert_eq!(overlay["phase"], json!("Completed"));

    // The prune deleted the two oldest runs on disk; the fire-and-forget
    // index drops land on the blocking pool, so poll them to completion.
    for old in older {
        assert!(
            !run_dir(&harness.results_dir, NAMESPACE, JOB_ID, old).exists(),
            "old run dir pruned: {old}"
        );
    }
    let index = harness.ctx.index_handle();
    tokio::time::timeout(Duration::from_secs(10), async move {
        loop {
            let index = Arc::clone(&index);
            let remaining = tokio::task::spawn_blocking(move || {
                index
                    .get_run(NAMESPACE, JOB_ID, "1699999000000000")
                    .expect("get")
                    .is_some()
                    || index
                        .get_run(NAMESPACE, JOB_ID, "1699999500000000")
                        .expect("get")
                        .is_some()
            })
            .await
            .expect("join");
            if !remaining {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the index drops land");
    assert!(
        harness
            .ctx
            .index()
            .get_run(NAMESPACE, JOB_ID, &epoch)
            .expect("get")
            .is_some(),
        "the protected epoch is never reaped"
    );
}

/// Run one dashboard-refresh case in a fresh process with
/// `AIPERF_DASHBOARD_PORT` pinned in the process environment.
///
/// `post_dashboard_refresh` must not read the process environment after
/// startup, so this exists only for the negative control that proves a
/// mutated environment cannot redirect the refresh.
fn dashboard_refresh_in_child_with(test: &str, port: Option<&str>) -> bool {
    aiperf_test_support::isolation::ran_in_child(test, &[("AIPERF_DASHBOARD_PORT", port)])
}

/// A won completion claim fires the dashboard sidecar's `/admin/refresh`
/// (fire-and-forget), mirroring the oracle's post-completion dashboard
/// refresh. The configured port is the startup-resolved value.
#[tokio::test]
async fn a_won_claim_posts_a_dashboard_refresh() {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener");
    let port = listener.local_addr().expect("addr").port();
    let fake = FakeKube::start().await;
    let port_text = port.to_string();
    let harness = harness(&fake, &[("AIPERF_DASHBOARD_PORT", port_text.as_str())]);
    let body = job_body(None);
    seed(&fake, &body, false);

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let mut buffer = vec![0_u8; 2048];
        let read = stream.read(&mut buffer).await.expect("read");
        let request = String::from_utf8_lossy(&buffer[..read]).to_string();
        let _ = stream
            .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await;
        let _ = stream.shutdown().await;
        request
    });

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(claimed, "the claim is won");
    // Bounded: a regression that stops sending the refresh must fail this test
    // rather than park it on `accept` forever.
    let request = tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .expect("the dashboard refresh POST arrives within the bound")
        .expect("listener task");
    assert!(
        request.starts_with("POST /admin/refresh "),
        "the dashboard refresh POST arrived: {request:?}"
    );
}

/// A zero configured `AIPERF_DASHBOARD_PORT` suppresses the refresh: the
/// early return is the only thing that stops the connection.
///
/// The process environment carries a live port while the startup config
/// carries zero, so a regression that re-read the environment instead of the
/// latched configuration would connect to the listener.
#[tokio::test]
async fn a_zero_dashboard_port_never_connects() {
    if dashboard_refresh_in_child_with(
        concat!(
            module_path!(),
            "::",
            stringify!(a_zero_dashboard_port_never_connects)
        ),
        None,
    ) {
        return;
    }
    // A std non-blocking listener: `WouldBlock` proves no connection arrived.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("listener");
    listener.set_nonblocking(true).expect("nonblocking");
    let port = listener.local_addr().expect("addr").port();
    // SAFETY: this test runs in its own child process (`ran_in_child`), so the
    // process-global environment is not shared with any other test.
    unsafe { std::env::set_var("AIPERF_DASHBOARD_PORT", port.to_string()) };
    let fake = FakeKube::start().await;
    let harness = harness(&fake, &[("AIPERF_DASHBOARD_PORT", "0")]);
    let body = job_body(None);
    seed(&fake, &body, false);

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(claimed, "the claim is won");
    assert!(
        matches!(listener.accept(), Err(ref error) if error.kind() == std::io::ErrorKind::WouldBlock),
        "a zero configured port suppresses the refresh; the process environment cannot redirect it"
    );
}

/// A dashboard-refresh transport failure is swallowed: the claim still wins.
#[tokio::test]
async fn a_failed_dashboard_refresh_never_fails_the_claim() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener");
    let port = listener.local_addr().expect("addr").port();
    let fake = FakeKube::start().await;
    let port_text = port.to_string();
    let harness = harness(&fake, &[("AIPERF_DASHBOARD_PORT", port_text.as_str())]);
    let body = job_body(None);
    seed(&fake, &body, false);

    // The sidecar accepts then drops the connection: the transport error must
    // never reach the caller.
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept");
        drop(stream);
    });

    let claimed = aiperf_kube::operator::handlers::completion::try_claim_completion(
        &harness.ctx,
        NAMESPACE,
        JOB_ID,
        &body,
    )
    .await
    .expect("never errs");
    assert!(claimed, "a refresh failure never fails the claim");
    server.await.expect("listener task");
}
