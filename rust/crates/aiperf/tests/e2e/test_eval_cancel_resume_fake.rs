// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binary eval cancellation and banked resume; containers alone are synthetic.
//! Fake container state is process-local, so real Docker cleanup is not claimed.

#![cfg(all(target_os = "linux", feature = "fake-container-runtime"))]

use crate::git_fixture::git;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use aiperf_mock_server::MockServerConfig;
use axum::{
    Json, Router,
    extract::State,
    routing::{get, post},
};
use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::common::AIPerfHarness;

const URL: &str = "https://example.invalid/eval-cancel-tasks.git";
const FAKE_ENV: &str = "AIPERF_EVAL_FAKE_CONTAINER_RUNTIME";
// Bank alpha before gating beta even when host capacity admits only one trial.
const AUTHORED_SEED: u64 = 0;
// The Hub members carry different names, so the same seeded shuffle ranks them
// differently: this is the seed whose order banks the healthy "first" member
// before the gated "second" one, which the hub fixture requires.
const HUB_SEED: u64 = 2;

#[test]
fn authored_seed_banks_alpha_before_gated_beta() {
    let order = aiperf_eval::runs::scheduler::plan::repetition_order(
        &[(0, "alpha".to_owned()), (1, "beta".to_owned())],
        &["default".to_owned()],
        1,
        AUTHORED_SEED,
    )
    .expect("distinct fixture ordinals");
    let tasks: Vec<_> = order.iter().map(|trial| trial.task_id.as_str()).collect();
    assert_eq!(tasks, ["alpha", "beta"]);
}

#[test]
fn hub_seed_banks_first_before_gated_second() {
    let order = aiperf_eval::runs::scheduler::plan::repetition_order(
        &[(0, "first".to_owned()), (1, "second".to_owned())],
        &["default".to_owned()],
        1,
        HUB_SEED,
    )
    .expect("distinct fixture ordinals");
    let tasks: Vec<_> = order.iter().map(|trial| trial.task_id.as_str()).collect();
    assert_eq!(tasks, ["first", "second"]);
}

fn binary() -> PathBuf {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf")).into()
}

fn write(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn commit(root: &Path) -> String {
    git(root, &["add", "."]);
    git(
        root,
        &[
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "-qm",
            "Synthetic fixture",
        ],
    );
    git(root, &["rev-parse", "HEAD"])
}

struct Fixture {
    root: tempfile::TempDir,
    tasks: PathBuf,
    lock: PathBuf,
    fake: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let tasks = root.path().join("tasks");
        fs::create_dir(&tasks).unwrap();
        git(&tasks, &["init", "--quiet", "--object-format=sha1"]);
        for name in ["alpha", "beta"] {
            let task = tasks.join(name);
            write(
                &task.join("task.toml"),
                &format!(
                    "schema_version = \"1.0\"\n[task]\nname = \"aiperf/cancel-{name}\"\n[environment]\nworkdir = \"/testbed\"\nnetwork = \"no-network\"\n[agent]\ntimeout_sec = 300\n[verifier]\ntimeout_sec = 120\n"
                ),
            );
            let instruction = if name == "beta" {
                "cancel-target: write the answer."
            } else {
                "Write the answer."
            };
            write(&task.join("instruction.md"), instruction);
            write(
                &task.join("environment/Dockerfile"),
                "FROM alpine:3.20\nWORKDIR /testbed\n",
            );
            write(
                &task.join("environment/fake-image.json"),
                &json!({"task":name,"files":{"answer.txt":"41"}}).to_string(),
            );
            write(&task.join("tests/test.sh"), "#!/bin/sh\nexit 0\n");
            write(
                &task.join("tests/fake-expect.json"),
                r#"{"answer.txt":"42"}"#,
            );
        }
        let revision = commit(&tasks);
        let registry = root.path().join("registry");
        fs::create_dir(&registry).unwrap();
        git(&registry, &["init", "--quiet", "--object-format=sha1"]);
        let members: Vec<_> = ["alpha", "beta"]
            .into_iter()
            .map(|name| json!({"name":name,"git_url":URL,"git_commit_id":revision,"path":name}))
            .collect();
        write(
            &registry.join("registry.json"),
            &json!([{"name":"cancel","version":"1.0","description":"Synthetic cancellation fixture","tasks":members}]).to_string(),
        );
        let registry_revision = commit(&registry);
        let lock = root.path().join("lock.json");
        let output = Command::new(binary())
            .args(["eval", "dataset", "lock", "-o"])
            .arg(&lock)
            .args([
                "--repository",
                &format!("{URL}={}", tasks.display()),
                "--max-source-bytes",
                "1048576",
                "--max-source-entries",
                "100",
                "--harbor-dataset",
                "cancel@1.0",
                "--registry-url",
                "https://example.invalid/eval-cancel-registry.git",
                "--registry-revision",
                &registry_revision,
                "--registry-repository",
            ])
            .arg(&registry)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let fake = root.path().join("fake.json");
        // Preparation, suite execution and resume each open a provider. Share
        // the image store as a daemon would so prepared immutable IDs survive.
        write(
            &fake,
            &json!({"image_store": root.path().join("fake-image-store.json")}).to_string(),
        );
        Self {
            root,
            tasks,
            lock,
            fake,
        }
    }

    fn authored(&self, url: &str, capture_raw: bool) -> PathBuf {
        let path = self.root.path().join("eval.yaml");
        write(
            &path,
            &format!(
                r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: "{lock}"
  repositories: {{ "{URL}": "{tasks}" }}
  max_source_bytes: 1048576
  max_source_entries: 100
  tasks: [alpha, beta]
endpoint_profiles:
  default: {{ urls: ["{url}/v1"], model: fixture-model, streaming: true }}
agent:
  kind: native
  preset: aiperf-shell-v1
  limits: {{ model_calls: 8, wall_time_seconds: 120 }}
  sampling: {{ temperature: null, max_output_tokens: null }}
sandbox: {{ verifier_egress: none }}
run:
  seed: {AUTHORED_SEED}
  retry: {{ max_trials: 1 }}
  concurrency: {{ trials: 2 }}
capture: {{ raw: {capture_raw} }}
"#,
                lock = self.lock.display(),
                tasks = self.tasks.display()
            ),
        );
        path
    }
}

#[derive(Clone)]
struct GateState {
    hold: tokio::sync::watch::Sender<bool>,
    received: Arc<AtomicUsize>,
    target_requests: Arc<AtomicUsize>,
    target_completed: Arc<AtomicUsize>,
    upstream: String,
}

struct Gate {
    state: GateState,
    url: String,
    server: tokio::task::JoinHandle<()>,
}

impl Gate {
    async fn new(upstream: &str) -> Self {
        let state = GateState {
            hold: tokio::sync::watch::Sender::new(true),
            received: Arc::new(AtomicUsize::new(0)),
            target_requests: Arc::new(AtomicUsize::new(0)),
            target_completed: Arc::new(AtomicUsize::new(0)),
            upstream: upstream.to_owned(),
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = Router::new()
            .route(
                "/v1/models",
                get(|| async { Json(json!({"data": [{"id": "fixture-model"}]})) }),
            )
            .route(
                "/v1/chat/completions",
                post(
                    |State(state): State<GateState>, Json(body): Json<Value>| async move {
                        let is_target = body.to_string().contains("cancel-target");
                        let target_index = if is_target {
                            state.target_requests.fetch_add(1, Ordering::SeqCst)
                        } else {
                            0
                        };
                        if is_target && target_index > 0 {
                            let mut hold = state.hold.subscribe();
                            let is_held = *hold.borrow_and_update();
                            if is_held {
                                state.received.fetch_add(1, Ordering::SeqCst);
                                // Persisted state closes the release-before-wait race;
                                // no real-time polling is needed for this synthetic gate.
                                hold.wait_for(|held| !*held).await.unwrap();
                            }
                        }
                        let response = reqwest::Client::new()
                            .post(format!("{}/v1/chat/completions", state.upstream))
                            .json(&body)
                            .send()
                            .await
                            .unwrap();
                        let bytes = response.bytes().await.unwrap();
                        if is_target {
                            state.target_completed.fetch_add(1, Ordering::SeqCst);
                        }
                        ([("content-type", "text/event-stream")], bytes)
                    },
                ),
            )
            .with_state(state.clone());
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        Self { state, url, server }
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        self.state.hold.send_replace(false);
        self.server.abort();
    }
}

struct EvalChild(Child);

impl Drop for EvalChild {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

fn artifact_bytes(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut bytes = BTreeMap::new();
    for entry in fs::read_dir(root).unwrap() {
        let entry = entry.unwrap();
        let kind = entry.file_type().unwrap();
        assert!(!kind.is_symlink());
        if kind.is_dir() {
            bytes.extend(artifact_bytes(&entry.path()));
        } else {
            assert!(kind.is_file());
            bytes.insert(entry.path(), fs::read(entry.path()).unwrap());
        }
    }
    bytes
}

fn events(run: &Path) -> Vec<Value> {
    fs::read_to_string(run.join("journal.jsonl"))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .map(|row| row["event"].clone())
        .collect()
}

// A past wire receipt is not a pending call: its agent may already have hit
// its wall limit. Cancel only while beta's Agent stage remains unsealed.
fn target_agent_is_active(current: &[Value]) -> bool {
    current.iter().any(|event| {
        event["kind"] == "trial_started" && event["key"]["repetition"]["task_id"] == "beta"
    }) && !current.iter().any(|event| {
        event["kind"] == "closed"
            || (event["key"]["repetition"]["task_id"] == "beta"
                && matches!(
                    event["kind"].as_str(),
                    Some("agent_stage_sealed" | "trial_finished")
                ))
    })
}

#[test]
fn cancellation_checkpoint_requires_an_unsealed_target_agent() {
    let mut current = vec![json!({
        "kind": "trial_finished", "key": {"repetition": {"task_id": "alpha"}}
    })];
    assert!(!target_agent_is_active(&current));
    current.push(json!({
        "kind": "trial_started", "key": {"repetition": {"task_id": "alpha"}}
    }));
    assert!(!target_agent_is_active(&current));
    current.push(json!({
        "kind": "trial_started", "key": {"repetition": {"task_id": "beta"}}
    }));
    assert!(target_agent_is_active(&current));
    current.push(json!({
        "kind": "agent_stage_sealed", "key": {"repetition": {"task_id": "alpha"}}
    }));
    assert!(target_agent_is_active(&current));
    for kind in ["agent_stage_sealed", "trial_finished", "closed"] {
        let mut terminal = current.clone();
        terminal.push(json!({"kind": kind, "key": {"repetition": {"task_id": "beta"}}}));
        assert!(!target_agent_is_active(&terminal), "accepted {kind}");
    }
}

fn interrupted_capture(attempt: &Path, capture_raw: bool) {
    let document: Value =
        serde_json::from_slice(&fs::read(attempt.join("trial.json")).unwrap()).unwrap();
    assert_eq!(document["key"]["repetition"]["task_id"], "beta");
    assert_eq!(document["key"]["trial_index"], 0);
    assert!(!attempt.join("verify-0/verification.json").exists());
    let records: Vec<Value> = fs::read_to_string(attempt.join("records.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        records.len(),
        2,
        "completed and cancelled records must survive"
    );
    // The suite projection classifies the unabsorbed abort as the typed
    // cancellation it is (499/RequestCancellationError with the fixed policy
    // wording), while the shared metric settlement keeps `was_cancelled` false
    // and no cancellation instant: the cancellation is a record-level typed
    // failure, not a rewritten metric flag. The raw row below carries the
    // retention-aware cancellation evidence that proves the exchange never
    // completed.
    assert!(
        records
            .iter()
            .all(|row| row["metadata"]["was_cancelled"] == false)
    );
    let failed_records: Vec<_> = records
        .iter()
        .filter(|row| !row["error"].is_null())
        .collect();
    assert_eq!(failed_records.len(), 1);
    let pending_record = failed_records[0];
    assert_eq!(pending_record["error"]["code"], 499);
    assert_eq!(pending_record["error"]["type"], "RequestCancellationError");
    assert_eq!(
        pending_record["error"]["message"],
        "request was cancelled by benchmark policy"
    );
    assert!(pending_record["metadata"]["cancellation_time_monotonic_ns"].is_null());
    let stop = json!({"cancelled": {"source": "operator"}});
    assert_eq!(document["agent"]["stop"], stop);
    assert_eq!(document["agent"]["counters"]["model_calls"], 2);
    let trajectory_bytes = fs::read(attempt.join("trajectory.jsonl")).unwrap();
    let trajectory: Vec<Value> = std::str::from_utf8(&trajectory_bytes)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        document["agent"]["trajectory"]["sha256"],
        format!("{:x}", Sha256::digest(&trajectory_bytes))
    );
    assert_eq!(document["agent"]["trajectory"]["records"], trajectory.len());
    assert_eq!(trajectory.last().unwrap()["event"]["stopped"]["stop"], stop);
    let inspected = Command::new(binary())
        .args(["eval", "inspect"])
        .arg(attempt)
        .args(["--format", "json", "--redact"])
        .output()
        .unwrap();
    assert!(
        inspected.status.success(),
        "{}",
        String::from_utf8_lossy(&inspected.stderr)
    );
    let view: Value = serde_json::from_slice(&inspected.stdout).unwrap();
    assert_eq!(view["format"], "aiperf.eval.inspect/1");
    assert_eq!(view["header"]["sealed"], true);
    assert_eq!(
        view["header"]["stop"],
        serde_json::to_string(&stop).unwrap()
    );
    if !capture_raw {
        assert!(view.get("client_capture").is_none());
        assert!(document.get("client_capture").is_none());
        assert!(!attempt.join("raw.jsonl").exists());
        return;
    }
    let label = &document["client_capture"];
    assert_eq!(view["client_capture"]["plane"], "client");
    assert_eq!(view["client_capture"]["raw"]["status"], "partial");
    assert_eq!(view["client_capture"]["reconciliation"]["model_calls"], 2);
    assert_eq!(label["plane"], "client");
    assert_eq!(label["raw"]["path"], "raw.jsonl");
    assert_eq!(label["raw"]["status"], "partial");
    assert!(
        label["raw"]["partial_reasons"]
            .as_array()
            .unwrap()
            .contains(&json!("exchange_incomplete"))
    );
    assert_eq!(label["raw_bytes"], "absent");
    let raw_bytes = fs::read(attempt.join("raw.jsonl")).unwrap();
    assert_eq!(
        label["raw"]["digest"],
        format!("sha256:{:x}", Sha256::digest(&raw_bytes))
    );
    let raw: Vec<Value> = std::str::from_utf8(&raw_bytes)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(raw.len(), 2);
    assert_eq!(label["raw"]["rows"], 2);
    let ids = |rows: &[Value]| -> BTreeSet<String> {
        rows.iter()
            .map(|row| row["metadata"]["x_request_id"].as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(ids(&raw).len(), raw.len());
    assert_eq!(ids(&raw), ids(&records));
    assert!(raw.iter().all(|row| row["payload"].is_object()));
    assert_eq!(raw.iter().filter(|row| row["status"] == 200).count(), 1);
    let pending: Vec<_> = raw
        .iter()
        .filter(|row| row["responses"].as_array().unwrap().is_empty())
        .collect();
    assert_eq!(pending.len(), 1);
    assert!(pending[0].get("status").is_none());
    assert_eq!(pending[0]["metadata"]["was_cancelled"], false);
    assert!(
        pending[0]["metadata"]
            .get("cancellation_time_monotonic_ns")
            .is_none()
    );
    assert_eq!(
        pending[0]["metadata"]["x_request_id"],
        pending_record["metadata"]["x_request_id"]
    );
    assert_eq!(
        pending[0]["metadata"]["request_end_monotonic_ns"],
        pending_record["metadata"]["request_end_monotonic_ns"]
    );
    assert_eq!(pending[0]["error"]["code"], 499);
    assert_eq!(pending[0]["error"]["type"], "RequestCancellationError");
    assert_eq!(
        pending[0]["error"]["message"],
        "request cancelled before a completed transport exchange was retained"
    );
    assert_eq!(label["reconciliation"]["model_calls"], 2);
    assert_eq!(label["reconciliation"]["records"], 2);
    assert_eq!(label["reconciliation"]["raw_rows"], 2);
    assert_eq!(label["reconciliation"]["request_only_rows"], 1);
    assert_eq!(label["reconciliation"]["completed_calls"], 1);
}

async fn resume(mut command: Command, fake: &Path, stderr: &Path) {
    let mut child = EvalChild(
        command
            .env(FAKE_ENV, fake)
            .stdout(Stdio::null())
            .stderr(fs::File::create(stderr).unwrap())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        if let Some(status) = child.0.try_wait().unwrap() {
            assert!(status.success(), "{}", fs::read_to_string(stderr).unwrap());
            break;
        }
        assert!(Instant::now() < deadline, "resume did not terminate");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn named_shortcut(fixture: &Fixture, url: &str) -> Command {
    let mut command = Command::new(binary());
    command
        .args(["eval", "run", "--dataset-lock"])
        .arg(&fixture.lock)
        .arg("--repository")
        .arg(format!("{URL}={}", fixture.tasks.display()))
        .args([
            "-m",
            "fixture-model",
            "--url",
            &format!("{url}/v1"),
            "--verifier-egress",
            "none",
            "--n-concurrent",
            "2",
            "--ui",
            "none",
            "--job-name",
            "representative",
        ])
        .arg("--jobs-dir")
        .arg(fixture.root.path().join("jobs"))
        .arg("--cache-dir")
        .arg(fixture.root.path().join("cache"));
    command
}

fn recovery_command(fixture: &Fixture, url: &str, run: &Path, named: bool) -> Command {
    if named {
        named_shortcut(fixture, url)
    } else {
        let mut command = Command::new(binary());
        command.args(["eval", "resume"]).arg(run);
        command
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_hub_interrupted_run_resumes_without_registry_or_rewriting_banked_artifacts() {
    for concurrency in [1, 2] {
        hub_interrupted_run_resumes(concurrency).await;
    }
}

async fn hub_interrupted_run_resumes(concurrency: u32) {
    use crate::test_eval_hub::{hub_with_second_task, native};

    let hub = hub_with_second_task(true);
    let home = tempfile::tempdir().unwrap();
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: vec!["write answer.txt 42".to_owned()],
        ..MockServerConfig::default()
    })
    .await;
    let gate = Gate::new(&harness.mock.url).await;
    let jobs = home.path().join("jobs");
    let run = jobs.join("hub-interrupted");
    let fake = home.path().join("runtime.json");
    write(
        &fake,
        &json!({"image_store": home.path().join("image-store.json")}).to_string(),
    );
    let stderr = home.path().join("initial.stderr");
    // Bank first before the gated second even when resource admission serializes
    // trials. Exercise both serial and parallel capacity, independent of host RAM.
    let mut command = native(&hub, home.path());
    command
        .args([
            "eval",
            "run",
            "-d",
            "example/suite@latest",
            "-m",
            "fixture-model",
            "--url",
        ])
        .arg(format!("{}/v1", gate.url))
        .arg("--jobs-dir")
        .arg(&jobs)
        .args([
            "--job-name",
            "hub-interrupted",
            "--seed",
            &HUB_SEED.to_string(),
            "--n-concurrent",
            &concurrency.to_string(),
            "--ui",
            "none",
        ]);
    let mut child = EvalChild(
        command
            .env(FAKE_ENV, &fake)
            .stdout(Stdio::null())
            .stderr(fs::File::create(&stderr).unwrap())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        assert!(
            child.0.try_wait().unwrap().is_none(),
            "eval exited before interruption: {}",
            fs::read_to_string(&stderr).unwrap()
        );
        if gate.state.received.load(Ordering::SeqCst) > 0
            && events(&run).iter().any(|event| {
                event["kind"] == "trial_finished"
                    && event["key"]["repetition"]["task_id"] == "first"
            })
        {
            assert!(
                !events(&run).iter().any(|event| {
                    event["kind"] == "trial_finished"
                        && event["key"]["repetition"]["task_id"] == "second"
                }),
                "the gated Hub task must still be unfinished at the interruption point"
            );
            break;
        }
        assert!(
            Instant::now() < deadline,
            "banked Hub interruption point not reached"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let banked_path = run.join("trials/default/first/rep-0/trial-0");
    let banked = artifact_bytes(&banked_path);
    assert!(banked.keys().any(|path| path.ends_with("raw.jsonl")));
    assert!(banked.keys().any(|path| path.ends_with("trajectory.jsonl")));
    let plan = fs::read(run.join("plan.json")).unwrap();
    let lock = fs::read(run.join("dataset.lock.json")).unwrap();
    kill(Pid::from_raw(child.0.id() as i32), Signal::SIGINT).unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(status) = child.0.try_wait().unwrap() {
            assert!(
                !status.success(),
                "Hub run returned success after SIGINT; gated requests={}; stderr={}; events={:?}",
                gate.state.received.load(Ordering::SeqCst),
                fs::read_to_string(&stderr).unwrap(),
                events(&run),
            );
            break;
        }
        assert!(
            Instant::now() < deadline,
            "interrupted Hub run did not retire; stderr={}; events={:?}",
            fs::read_to_string(&stderr).unwrap(),
            events(&run),
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        fs::read_to_string(&stderr)
            .unwrap()
            .contains("cancelled by operator shutdown signal")
    );
    assert!(!events(&run).iter().any(|event| event["kind"] == "closed"));
    assert!(!events(&run).iter().any(|event| {
        event["kind"] == "trial_finished" && event["key"]["repetition"]["task_id"] == "second"
    }));
    let journal = fs::read(run.join("journal.jsonl")).unwrap();
    let interrupted_path = run.join("trials/default/second/rep-0/trial-0");
    let interrupted = artifact_bytes(&interrupted_path);
    assert!(
        interrupted
            .keys()
            .any(|path| path.ends_with("trajectory.jsonl"))
    );
    let mut recovery = native(&hub, home.path());
    recovery
        .args([
            "eval",
            "run",
            "-d",
            "example/suite@latest",
            "-m",
            "fixture-model",
            "--url",
        ])
        .arg(format!("{}/v1", gate.url))
        .arg("--jobs-dir")
        .arg(&jobs)
        .args([
            "--job-name",
            "hub-interrupted",
            "--seed",
            &HUB_SEED.to_string(),
            "--n-concurrent",
            &concurrency.to_string(),
            "--offline",
            "--ui",
            "none",
        ]);
    let calls = Arc::clone(&hub.calls);
    let call_count = calls.load(Ordering::SeqCst);
    drop(hub);
    gate.state.hold.send_replace(false);
    resume(recovery, &fake, &home.path().join("resume.stderr")).await;
    assert_eq!(calls.load(Ordering::SeqCst), call_count);
    assert_eq!(fs::read(run.join("plan.json")).unwrap(), plan);
    assert_eq!(fs::read(run.join("dataset.lock.json")).unwrap(), lock);
    assert_eq!(artifact_bytes(&banked_path), banked);
    assert_eq!(artifact_bytes(&interrupted_path), interrupted);
    assert!(
        fs::read(run.join("journal.jsonl"))
            .unwrap()
            .starts_with(&journal)
    );
    let final_events = events(&run);
    for task in ["first", "second"] {
        let finished = final_events
            .iter()
            .filter(|event| {
                event["kind"] == "trial_finished" && event["key"]["repetition"]["task_id"] == task
            })
            .collect::<Vec<_>>();
        assert_eq!(finished.len(), 1, "task {task} must bank exactly once");
        assert_eq!(finished[0]["reward"], 1.0);
    }
    assert!(final_events.iter().any(|event| event["kind"] == "closed"));
}

async fn cancel_resume(signal: Signal, shortcut: bool, named: bool, capture_raw: bool) {
    let fixture = Fixture::new();
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: vec!["write answer.txt 42".to_owned()],
        ..MockServerConfig::default()
    })
    .await;
    let gate = Gate::new(&harness.mock.url).await;
    let run = fixture.root.path().join("run");
    let stderr = fixture.root.path().join("stderr.txt");
    let mut command = Command::new(binary());
    command.args(["eval", "run"]);
    if shortcut {
        command
            .arg("--dataset-lock")
            .arg(&fixture.lock)
            .arg("--repository")
            .arg(format!("{URL}={}", fixture.tasks.display()))
            .args([
                "-m",
                "fixture-model",
                "--url",
                &format!("{}/v1", gate.url),
                "--verifier-egress",
                "none",
                "--n-concurrent",
                "2",
                "--ui",
                "simple",
            ])
            .arg("--cache-dir")
            .arg(fixture.root.path().join("cache"));
    } else {
        command.arg(fixture.authored(&gate.url, capture_raw));
    }
    let run = if named {
        command = named_shortcut(&fixture, &gate.url);
        fixture.root.path().join("jobs/representative")
    } else {
        command.arg("-o").arg(&run);
        run
    };
    let mut child = EvalChild(
        command
            .env(FAKE_ENV, &fixture.fake)
            .stdout(Stdio::null())
            .stderr(fs::File::create(&stderr).unwrap())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(120);
    let (banked, banked_record) = loop {
        assert!(
            child.0.try_wait().unwrap().is_none(),
            "eval exited before cancellation: {}",
            fs::read_to_string(&stderr).unwrap()
        );
        let current = events(&run);
        if gate.state.received.load(Ordering::SeqCst) > 0
            && target_agent_is_active(&current)
            && let Some(finished) = current.iter().find(|event| {
                event["kind"] == "trial_finished"
                    && event["key"]["repetition"]["task_id"] == "alpha"
            })
        {
            break (
                finished["key"].clone(),
                finished["record"].as_str().unwrap().to_owned(),
            );
        }
        assert!(
            Instant::now() < deadline,
            "banked/wire cancellation point not reached"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    let banked_attempt = run
        .join(banked_record)
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let banked_bytes = artifact_bytes(&banked_attempt);
    let plan_bytes = fs::read(run.join("plan.json")).unwrap();
    assert_eq!(gate.state.target_completed.load(Ordering::SeqCst), 1);
    assert_eq!(gate.state.target_requests.load(Ordering::SeqCst), 2);
    kill(Pid::from_raw(child.0.id() as i32), signal).unwrap();
    let exit_deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(status) = child.0.try_wait().unwrap() {
            assert!(!status.success());
            break;
        }
        assert!(
            Instant::now() < exit_deadline,
            "signal failed to retire eval"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        fs::read_to_string(&stderr)
            .unwrap()
            .contains("cancelled by operator shutdown signal")
    );
    if !named {
        let diagnostic = fs::read_to_string(&stderr).unwrap();
        assert!(
            diagnostic.contains(&format!("aiperf eval resume -- '{}'", run.display())),
            "{diagnostic}"
        );
        assert!(!diagnostic.contains("status DIR"), "{diagnostic}");
    }
    let interrupted = fs::read(run.join("journal.jsonl")).unwrap();
    let prior = events(&run);
    assert!(!prior.iter().any(|event| event["kind"] == "closed"));
    assert!(!prior.iter().any(|event| event["kind"] == "trial_finished"
        && event["key"]["repetition"]["task_id"] == "beta"));
    let interrupted_attempt = run.join("trials/default/beta/rep-0/trial-0");
    interrupted_capture(&interrupted_attempt, capture_raw);
    let interrupted_bytes = artifact_bytes(&interrupted_attempt);
    let progress_check = if !shortcut && signal == Signal::SIGINT && capture_raw {
        let hold = gate.state.hold.clone();
        let progress_path = fixture.root.path().join("resume.stderr");
        Some(tokio::spawn(async move {
            let deadline = Instant::now() + Duration::from_secs(90);
            loop {
                let output = fs::read_to_string(&progress_path).unwrap_or_default();
                if output
                    .lines()
                    .filter(|line| {
                        line.contains("pending repetitions ·") && line.contains("active trials")
                    })
                    .count()
                    >= 2
                {
                    // Both the replay count and a periodic heartbeat are visible
                    // while the resumed request is still gated, before summary.
                    hold.send_replace(false);
                    break;
                }
                if Instant::now() >= deadline {
                    hold.send_replace(false);
                    panic!("resume emitted no periodic progress before completion: {output}");
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }))
    } else {
        gate.state.hold.send_replace(false);
        None
    };
    resume(
        recovery_command(&fixture, &gate.url, &run, named),
        &fixture.fake,
        &fixture.root.path().join("resume.stderr"),
    )
    .await;
    if let Some(progress_check) = progress_check {
        progress_check.await.unwrap();
    }
    let final_bytes = fs::read(run.join("journal.jsonl")).unwrap();
    assert!(final_bytes.starts_with(&interrupted));
    assert_eq!(fs::read(run.join("plan.json")).unwrap(), plan_bytes);
    assert_eq!(artifact_bytes(&banked_attempt), banked_bytes);
    assert_eq!(artifact_bytes(&interrupted_attempt), interrupted_bytes);
    let final_events = events(&run);
    for kind in ["trial_started", "trial_finished"] {
        assert_eq!(
            final_events
                .iter()
                .filter(|event| event["kind"] == kind && event["key"] == banked)
                .count(),
            1,
            "banked task reran"
        );
    }
    let finished: Vec<_> = final_events
        .iter()
        .filter(|event| event["kind"] == "trial_finished")
        .collect();
    assert_eq!(finished.len(), 2);
    assert!(finished.iter().all(|event| event["reward"] == json!(1.0)));
    assert!(
        finished
            .iter()
            .any(|event| event["key"]["repetition"]["task_id"] == "beta"
                && event["key"]["trial_index"] == 1)
    );
    resume(
        recovery_command(&fixture, &gate.url, &run, named),
        &fixture.fake,
        &fixture.root.path().join("again.stderr"),
    )
    .await;
    assert_eq!(fs::read(run.join("journal.jsonl")).unwrap(), final_bytes);
    // The cancelled run's log survives and the resume appends to it: a named
    // shortcut resumes by re-running (another "eval run starting"), the others
    // through `eval resume`.
    let log = fs::read_to_string(run.join("logs/aiperf.log")).unwrap();
    assert!(log.contains("eval run starting"), "{log}");
    if named {
        assert!(log.matches("eval run starting").count() >= 2, "{log}");
    } else {
        assert!(log.contains("eval resume starting"), "{log}");
    }
}

#[tokio::test]
async fn authored_sigint_preserves_banked_task_and_resumes() {
    cancel_resume(Signal::SIGINT, false, false, true).await;
}

#[tokio::test]
async fn authored_sigint_raw_off_preserves_cancelled_records_and_resumes() {
    cancel_resume(Signal::SIGINT, false, false, false).await;
}

#[tokio::test]
async fn authored_sigterm_preserves_banked_task_and_resumes() {
    cancel_resume(Signal::SIGTERM, false, false, true).await;
}

#[tokio::test]
async fn shortcut_sigint_preserves_banked_task_and_resumes() {
    cancel_resume(Signal::SIGINT, true, false, true).await;
}

#[tokio::test]
async fn shortcut_sigterm_preserves_banked_task_and_resumes() {
    cancel_resume(Signal::SIGTERM, true, false, true).await;
}

#[tokio::test]
async fn named_shortcut_sigint_readmits_and_preserves_banked_task() {
    cancel_resume(Signal::SIGINT, true, true, true).await;
}

#[tokio::test]
async fn named_shortcut_failed_preflight_leaves_name_reusable() {
    let fixture = Fixture::new();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let failed = named_shortcut(&fixture, &format!("http://{address}"))
        .env(FAKE_ENV, &fixture.fake)
        .output()
        .unwrap();
    assert!(!failed.status.success());
    let failure_stderr = String::from_utf8(failed.stderr).unwrap();
    assert!(failure_stderr.contains("Protected preflight diagnostics:"));
    assert!(failure_stderr.contains("requested job was not created"));
    assert!(failure_stderr.contains("endpoint preflight could not connect or timed out"));
    let diagnostics: Vec<_> = fs::read_dir(fixture.root.path().join("cache/preflight-failures"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(diagnostics.len(), 1);
    let report: Value =
        serde_json::from_slice(&fs::read(diagnostics[0].join("preflight.json")).unwrap()).unwrap();
    assert_eq!(report["schema"], "aiperf.eval.preflight/1");
    assert_eq!(report["non_scoring"], true);
    assert_eq!(report["models_checked"], false);
    assert_eq!(report["probe_attempted"], false);
    assert_eq!(report["error_code"], "E-PRE-TRANSPORT");
    let run = fixture.root.path().join("jobs/representative");
    assert!(!run.exists(), "failed preflight stranded the requested job");
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: vec!["write answer.txt 42".to_owned()],
        ..MockServerConfig::default()
    })
    .await;
    let gate = Gate::new(&harness.mock.url).await;
    gate.state.hold.send_replace(false);
    resume(
        named_shortcut(&fixture, &gate.url),
        &fixture.fake,
        &fixture.root.path().join("healthy.stderr"),
    )
    .await;
    assert!(run.join("plan.json").is_file());
    let final_events = events(&run);
    assert_eq!(
        final_events
            .iter()
            .filter(|event| event["kind"] == "trial_finished")
            .count(),
        2
    );
    assert!(final_events.iter().any(|event| event["kind"] == "closed"));
}

/// The Harbor shortcut under `--ui dashboard` on a pseudo-terminal: the
/// page shows the shortcut's own preparation steps (dataset resolution,
/// sources, endpoint preflight, images) and then the suite, and the summary
/// prints after the terminal is restored. Image preparation is requested
/// explicitly (`--eager-images`): the default is Harbor-style per-trial
/// builds, which have no up-front images step to show.
#[tokio::test]
async fn shortcut_dashboard_shows_preparation_then_the_suite() {
    use crate::pty::{PtyRun, tail};
    let fixture = Fixture::new();
    let harness = AIPerfHarness::new_with(MockServerConfig {
        workers: 2,
        no_tokenizer: true,
        ttft: 1500.0,
        itl: 1.0,
        chat_bash_script: true,
        chat_bash_script_commands: vec!["write answer.txt 42".to_owned()],
        ..MockServerConfig::default()
    })
    .await;
    let run = fixture.root.path().join("run");
    let pty = PtyRun::spawn_with_env(
        &format!(
            "eval run --dataset-lock {} --repository {URL}={} -m gpt-4o --url {}/v1 \
             --verifier-egress none --n-concurrent 2 --ui dashboard --eager-images \
             --cache-dir {} -o {}",
            fixture.lock.display(),
            fixture.tasks.display(),
            harness.mock.url,
            fixture.root.path().join("cache").display(),
            run.display(),
        ),
        &[(FAKE_ENV, fixture.fake.to_str().unwrap())],
    );
    pty.wait_for(b"\x1b[?1049h", "the alternate screen");
    pty.wait_for_dashboard("Repetition Map (2)");
    pty.wait_for_line("the shortcut's completed preparation steps", |line| {
        line.contains("✓ sources") && line.contains("✓ preflight") && line.contains("✓ images")
    });
    pty.wait_for_line("image preparation progress", |line| {
        line.contains("Images:") && line.contains("of 2 images")
    });
    let (code, text) = pty.finish();
    assert_eq!(code, Some(0), "exit; output tail: {}", tail(&text));
    let leave = text
        .rfind("\x1b[?1049l")
        .expect("left the alternate screen");
    let summary = text
        .find("aiperf.eval.run-summary/1")
        .expect("the suite summary JSON");
    assert!(leave < summary, "terminal restored before the summary");
    assert_eq!(text.matches("\x1b[?1049h").count(), 1);
}

/// The `--web` viewer URL under `--ui dashboard`: the notice is a console
/// notice, so the dashboard's own log pane draws it. A raw write while the
/// alternate screen is active lands on the screen at the cursor and corrupts
/// the view, which repaints only the cells it believes changed.
#[tokio::test]
async fn shortcut_dashboard_draws_the_viewer_url_instead_of_writing_it_raw() {
    use crate::pty::{PtyRun, tail};
    let fixture = Fixture::new();
    let harness = AIPerfHarness::new_with(MockServerConfig {
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: vec!["write answer.txt 42".to_owned()],
        ..MockServerConfig::default()
    })
    .await;
    let run = fixture.root.path().join("run");
    let pty = PtyRun::spawn_with_env(
        &format!(
            "eval run --dataset-lock {} --repository {URL}={} -m gpt-4o --url {}/v1 \
             --verifier-egress none --n-concurrent 2 --ui dashboard --eager-images --web \
             --cache-dir {} -o {}",
            fixture.lock.display(),
            fixture.tasks.display(),
            harness.mock.url,
            fixture.root.path().join("cache").display(),
            run.display(),
        ),
        &[(FAKE_ENV, fixture.fake.to_str().unwrap())],
    );
    pty.wait_for(b"\x1b[?1049h", "the alternate screen");
    let (code, text) = pty.finish();
    assert_eq!(code, Some(0), "exit; output tail: {}", tail(&text));
    let (drawn, raw) = crate::pty::notice_writes(&text, "eval web viewer: ");
    assert_eq!(
        raw,
        0,
        "the viewer URL was written to the terminal while the dashboard owned it; output tail: {}",
        tail(&text)
    );
    assert!(
        drawn > 0,
        "the dashboard never drew the viewer URL in its log pane; output tail: {}",
        tail(&text)
    );
}
