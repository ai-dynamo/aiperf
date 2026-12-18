// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ordered graph media GETs while another group's inference request remains in flight.

use crate::common::*;
use axum::{Json, Router, extract::State, http::StatusCode, routing::post};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::watch;

const IMAGE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../workloads/assets/dataset_synthesis/source_images/0bfd8fdf-457f-43c8-9253-a2346d37d26a_1024.jpg"
));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Hold,
    Fetch,
    FailAfterFetch,
    Cancel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Retain,
    Fold,
    Failure,
    Cancel,
    ZeroOwned,
    Local,
    Unwired,
    BindFailure,
    Eviction,
}

impl Arm {
    fn groups(self) -> u32 {
        if self == Self::Local { 1 } else { 2 }
    }

    fn sessions(self) -> usize {
        if matches!(self, Self::ZeroOwned | Self::Local) {
            1
        } else {
            2
        }
    }

    fn delayed(self) -> bool {
        matches!(
            self,
            Self::Retain | Self::Fold | Self::Failure | Self::Cancel
        )
    }

    fn serving(self) -> bool {
        self != Self::Unwired
    }

    fn succeeds(self) -> bool {
        !matches!(
            self,
            Self::Failure | Self::Cancel | Self::BindFailure | Self::Eviction
        )
    }
}

struct Provider {
    base: String,
    arm: Arm,
    deadline: Instant,
    late_seen: watch::Sender<bool>,
    action: watch::Sender<Action>,
    events: Mutex<Vec<Value>>,
}

impl Provider {
    fn record(&self, mut event: Value) {
        let mut events = self.events.lock().unwrap();
        event["sequence"] = json!(events.len());
        events.push(event);
    }

    fn events(&self) -> Vec<Value> {
        self.events.lock().unwrap().clone()
    }
}

async fn observed<T: Clone + Send + Sync + 'static>(
    mut receiver: watch::Receiver<T>,
    predicate: impl Fn(&T) -> bool + Send,
    deadline: Instant,
) -> Result<T, String> {
    loop {
        let value = receiver.borrow_and_update().clone();
        if predicate(&value) {
            return Ok(value);
        }
        tokio::time::timeout(
            deadline.saturating_duration_since(Instant::now()),
            receiver.changed(),
        )
        .await
        .map_err(|_| "provider observation deadline".to_owned())?
        .map_err(|_| "provider observation channel closed".to_owned())?;
    }
}

fn strings(value: &Value, values: &mut Vec<String>) {
    match value {
        Value::String(value) => values.push(value.clone()),
        Value::Array(items) => items.iter().for_each(|item| strings(item, values)),
        Value::Object(fields) => fields.values().for_each(|item| strings(item, values)),
        _ => {}
    }
}

async fn inference(
    State(provider): State<Arc<Provider>>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let outcome: Result<(StatusCode, Value), String> = async {
        let mut values = Vec::new();
        strings(&body, &mut values);
        let marker = if values.iter().any(|value| value == "PRIMARY") {
            "PRIMARY"
        } else if values.iter().any(|value| value == "LATE") {
            "LATE"
        } else {
            return Err(format!("request lacks an authored marker: {body}"));
        };
        let urls: Vec<_> = values
            .iter()
            .filter(|value| value.starts_with(&provider.base))
            .collect();
        if urls.len() != usize::from(provider.arm.serving()) {
            return Err(format!("unexpected media URLs: {urls:?}"));
        }
        let mut rid = None;
        if let Some(url) = urls.first() {
            let parsed = reqwest::Url::parse(url).map_err(|error| error.to_string())?;
            let query: BTreeMap<_, _> = parsed
                .query_pairs()
                .map(|(key, value)| (key.into_owned(), value.into_owned()))
                .collect();
            rid = Some(
                query.get("rid")
                    .filter(|rid| !rid.is_empty())
                    .ok_or("missing real RID")?
                    .clone(),
            );
            if query.get("mi").and_then(|value| value.parse::<u32>().ok()) != Some(0)
                || query.get("td").and_then(|value| value.parse::<u64>().ok()).is_none()
            {
                return Err("missing real media ordinal/dispatch tag".to_owned());
            }
        }
        provider.record(json!({"event":"post", "marker":marker, "rid":rid, "body":body}));
        let action = if marker == "LATE" {
            provider.late_seen.send_replace(true);
            if provider.arm.delayed() {
                observed(
                    provider.action.subscribe(),
                    |action| *action != Action::Hold,
                    provider.deadline,
                )
                .await?
            } else {
                Action::Fetch
            }
        } else {
            Action::Fetch
        };
        if action == Action::Cancel {
            provider.record(json!({"event":"provider_cancel", "marker":marker}));
            return Ok((
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error":"controlled provider cancellation"}),
            ));
        }
        // Repeat the primary's GET on success arms: per-fetch and per-RID
        // populations must differ, and late GETs have genuinely different lags.
        let repeats = if marker == "PRIMARY" && matches!(provider.arm, Arm::Retain | Arm::Fold | Arm::Local) { 2 } else { 1 };
        for url in urls.into_iter().flat_map(|url| std::iter::repeat_n(url, repeats)) {
            provider.record(json!({"event":"get_started", "marker":marker, "rid":rid, "url":url}));
            // A separate no-proxy client and Connection: close forbid a held or
            // reused content connection from disguising early listener teardown.
            let response = reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(10))
                .pool_max_idle_per_host(0)
                .build()
                .map_err(|error| error.to_string())?
                .get(url)
                .header("Connection", "close")
                .send()
                .await
                .map_err(|error| error.to_string())?;
            let status = response.status().as_u16();
            let bytes = response.bytes().await.map_err(|error| error.to_string())?;
            provider.record(json!({
                "event":"get_completed", "marker":marker, "rid":rid,
                "status":status, "bytes":bytes.len()
            }));
            if status != 200 || bytes.as_ref() != IMAGE {
                return Err(format!("{marker} GET returned {status}/{} bytes", bytes.len()));
            }
        }
        if provider.arm == Arm::Eviction {
            // Every real POST has fetched before any response can complete.
            // With two controller-issued credits, neither group can finish
            // and receive another credit while the test identifies WG1.
            let action = observed(provider.action.subscribe(),
                |action| *action != Action::Hold, provider.deadline).await?;
            if action == Action::Cancel {
                provider.record(json!({"event":"provider_cancel", "marker":marker}));
                return Ok((StatusCode::SERVICE_UNAVAILABLE,
                    json!({"error":"controlled provider cancellation"})));
            }
        }
        if marker == "PRIMARY" && provider.arm.sessions() == 2 {
            // The nonprimary POST is already in flight before primary can finish.
            observed(
                provider.late_seen.subscribe(),
                |seen| *seen,
                provider.deadline,
            )
            .await?;
        }
        if action == Action::FailAfterFetch {
            provider.record(json!({"event":"provider_failure", "marker":marker}));
            return Ok((
                StatusCode::BAD_GATEWAY,
                json!({"error":"controlled late provider failure"}),
            ));
        }
        provider.record(json!({"event":"response", "marker":marker, "rid":rid}));
        Ok((StatusCode::OK, json!({
            "id": format!("reply-{marker}"), "object":"chat.completion", "model":DEFAULT_MODEL,
            "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
        })))
    }.await;
    match outcome {
        Ok((status, body)) => (status, Json(body)),
        Err(error) => {
            provider.record(json!({"event":"provider_error", "cause":error}));
            (StatusCode::BAD_GATEWAY, Json(json!({"error":error})))
        }
    }
}

#[cfg(target_os = "linux")]
fn process_gone(error: &std::io::Error) -> bool {
    // Linux procfs can return ENOENT or ESRCH while a process/task is reaped.
    error.kind() == std::io::ErrorKind::NotFound || matches!(error.raw_os_error(), Some(2 | 3))
}

#[cfg(target_os = "linux")]
#[test]
fn proc_reap_races_do_not_hide_real_observer_errors() {
    for code in [2, 3] {
        assert!(process_gone(&std::io::Error::from_raw_os_error(code)));
    }
    for code in [5, 13] {
        assert!(!process_gone(&std::io::Error::from_raw_os_error(code)));
    }
    assert!(!process_gone(&std::io::Error::other(
        "malformed observation"
    )));
}

#[cfg(target_os = "linux")]
fn process_start(pid: u32) -> Result<Option<u64>, String> {
    let stat = match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => stat,
        Err(error) if process_gone(&error) => return Ok(None),
        Err(error) => return Err(error.to_string()),
    };
    // comm may contain spaces or parentheses; field 22 follows the final ')'.
    stat.rsplit_once(')')
        .and_then(|(_, tail)| tail.split_whitespace().nth(19))
        .and_then(|ticks| ticks.parse().ok())
        .map(Some)
        .ok_or_else(|| format!("malformed process identity for {pid}"))
}

#[cfg(target_os = "linux")]
fn capture_children(pid: u32, seen: &mut BTreeMap<u32, u64>) -> Result<(), String> {
    let Some(start) = process_start(pid)? else {
        return Ok(());
    };
    if seen.get(&pid).is_some_and(|previous| *previous != start) {
        return Err(format!(
            "owned process PID {pid} was recycled during observation"
        ));
    }
    seen.insert(pid, start);
    let tasks = match std::fs::read_dir(format!("/proc/{pid}/task")) {
        Ok(tasks) => tasks,
        Err(error) if process_gone(&error) => return Ok(()),
        Err(error) => return Err(error.to_string()),
    };
    let mut children = BTreeSet::new();
    for task in tasks {
        let task = match task {
            Ok(task) => task,
            Err(error) if process_gone(&error) => continue,
            Err(error) => return Err(error.to_string()),
        };
        let path = task.path().join("children");
        match std::fs::read_to_string(path) {
            Ok(ids) => {
                for id in ids.split_whitespace() {
                    children.insert(id.parse::<u32>().map_err(|error| error.to_string())?);
                }
            }
            Err(error) if process_gone(&error) => {}
            Err(error) => return Err(error.to_string()),
        }
    }
    for child in children {
        capture_children(child, seen)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn proc_bytes(pid: u32, name: &str) -> Result<Option<Vec<u8>>, String> {
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    let path = format!("/proc/{pid}/{name}");
    let file = match std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(nix::libc::O_NOFOLLOW)
        .open(path)
    {
        Ok(file) => file,
        Err(error) if process_gone(&error) => return Ok(None),
        Err(error) => return Err(format!("read owned process {pid}/{name}: {error}")),
    };
    let mut bytes = Vec::new();
    match file.take(1024 * 1024 + 1).read_to_end(&mut bytes) {
        Ok(_) => {}
        Err(error) if process_gone(&error) => return Ok(None),
        Err(error) => return Err(format!("read owned process {pid}/{name}: {error}")),
    }
    if bytes.len() > 1024 * 1024 {
        return Err(format!(
            "owned process {pid}/{name} exceeds observation bound"
        ));
    }
    Ok(Some(bytes))
}

#[cfg(target_os = "linux")]
fn admitted_worker_processes(root: u32) -> Result<BTreeMap<u32, (u32, u64)>, String> {
    let mut instances = BTreeMap::new();
    capture_children(root, &mut instances)?;
    let mut workers = BTreeMap::new();
    for (pid, start) in instances {
        let Some(command) = proc_bytes(pid, "cmdline")? else {
            continue;
        };
        if !command
            .split(|byte| *byte == 0)
            .any(|arg| arg == b"--worker-group")
        {
            continue;
        }
        let Some(environment) = proc_bytes(pid, "environ")? else {
            continue;
        };
        // Inspect only these public identity keys, never log the environment:
        // the same owned process may also hold private bootstrap credentials.
        let value = |key: &[u8]| {
            environment
                .split(|byte| *byte == 0)
                .find_map(|entry| entry.strip_prefix(key))
                .and_then(|value| std::str::from_utf8(value).ok())
                .and_then(|value| value.parse::<u32>().ok())
        };
        let id = value(b"AIPERF_WORKER_GROUP_ID=").ok_or("missing actual worker group identity")?;
        if value(b"AIPERF_WORKER_GROUP_COUNT=") != Some(2) || id >= 2 {
            return Err("owned worker group has unexpected membership".into());
        }
        if process_start(pid)? != Some(start) {
            return Err("owned worker identity changed before freeze".into());
        }
        if workers.insert(id, (pid, start)).is_some() {
            return Err("duplicate owned worker group process identity".into());
        }
    }
    Ok(workers)
}

#[cfg(target_os = "linux")]
struct FrozenWorker {
    pidfd: std::os::fd::OwnedFd,
}

#[cfg(target_os = "linux")]
impl FrozenWorker {
    fn freeze(pid: u32, start: u64) -> Result<Self, String> {
        use std::os::fd::FromRawFd;
        // SAFETY: pidfd_open has no pointer arguments. The owned descriptor pins
        // this exact process instance across all subsequent signal operations.
        let fd = unsafe { nix::libc::syscall(nix::libc::SYS_pidfd_open, pid, 0) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        // SAFETY: the successful syscall returned a new owned descriptor.
        let pidfd = unsafe { std::os::fd::OwnedFd::from_raw_fd(fd as i32) };
        if process_start(pid)? != Some(start) {
            return Err("worker process instance changed before SIGSTOP".into());
        }
        let frozen = Self { pidfd };
        frozen.signal(nix::libc::SIGSTOP)?;
        Ok(frozen)
    }

    fn signal(&self, signal: i32) -> Result<(), String> {
        use std::os::fd::AsRawFd;
        // SAFETY: the live owned pidfd selects the process; the null siginfo
        // pointer requests ordinary signal delivery and flags are zero.
        let result = unsafe {
            nix::libc::syscall(
                nix::libc::SYS_pidfd_send_signal,
                self.pidfd.as_raw_fd(),
                signal,
                std::ptr::null::<nix::libc::siginfo_t>(),
                0,
            )
        };
        if result < 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Drop for FrozenWorker {
    fn drop(&mut self) {
        // Unwind safety only, never evidence of native cleanup. Successful
        // arms check every observed instance has gone BEFORE this guard drops.
        let _ = self.signal(nix::libc::SIGCONT);
        let _ = self.signal(nix::libc::SIGKILL);
    }
}

fn log_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    line.split_whitespace().find_map(|field| {
        field
            .strip_prefix(key)?
            .strip_prefix('=')
            .map(|value| value.trim_matches(['"', ',']))
    })
}

fn eviction_of_one(line: &str) -> bool {
    line.contains("evicting a worker group that stopped proving liveness on its credit lane")
        && log_field(line, "worker")
            .and_then(|name| name.strip_prefix("worker-group-"))
            .and_then(|id| id.parse::<u32>().ok())
            == Some(1)
        && log_field(line, "reclaimed")
            .and_then(|value| value.parse::<u64>().ok())
            .is_some_and(|count| count >= 1)
}

#[test]
fn content_gate_eviction_observation_requires_exact_identity_and_real_loss() {
    let event = "evicting a worker group that stopped proving liveness on its credit lane";
    assert!(eviction_of_one(&format!(
        "{event} worker=worker-group-0000000001 reclaimed=1"
    )));
    for suffix in [
        "worker=worker-group-0000000010 reclaimed=1",
        "peer=worker-group-0000000001 reclaimed=1",
        "worker=worker-group-0000000001 reclaimed=0",
    ] {
        assert!(!eviction_of_one(&format!("{event} {suffix}")));
    }
    assert_eq!(
        log_field(
            "gate=\"aiperf.content_server.drain\" worker_group_id=0",
            "gate"
        ),
        Some("aiperf.content_server.drain")
    );
}

struct Release {
    gate: PathBuf,
    action: watch::Sender<Action>,
}

impl Drop for Release {
    fn drop(&mut self) {
        let held = *self.action.borrow() == Action::Hold;
        if held {
            self.action.send_replace(Action::Cancel);
        }
        let _ = std::fs::write(self.gate.join("release"), b"release");
    }
}

struct AbortServer(tokio::task::AbortHandle);

impl Drop for AbortServer {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn config(root: &Path, url: &str, port: u16, arm: Arm) -> PathBuf {
    let content = root.join("content");
    std::fs::create_dir(&content).unwrap();
    std::fs::write(content.join("primary.jpg"), IMAGE).unwrap();
    std::fs::write(content.join("late.jpg"), IMAGE).unwrap();
    let input = root.join("graph.jsonl");
    let mut rows = String::new();
    for (index, marker) in ["PRIMARY", "LATE"].into_iter().enumerate() {
        let mut parts = vec![json!({"type":"text","text":marker})];
        if arm.serving() {
            let file = if index == 0 { "primary" } else { "late" };
            parts.push(json!({
                "type": "image_url",
                "image_url": {"url": format!("http://127.0.0.1:{port}/content/{file}.jpg")}
            }));
        }
        rows.push_str(
            &json!({"session_id":format!("{index}-{marker}"), "turns":[{
                "model":DEFAULT_MODEL,"messages":[{"role":"user","content":parts}],"max_tokens":4
            }]})
            .to_string(),
        );
        rows.push('\n');
    }
    std::fs::write(&input, rows).unwrap();
    let serving = if arm.serving() {
        format!(
            "    contentDir: {}\n",
            serde_json::to_string(&content).unwrap()
        )
    } else {
        String::new()
    };
    let path = root.join("graph.yaml");
    let input = serde_json::to_string(&input).unwrap();
    let sessions = arm.sessions();
    let groups = arm.groups();
    let dispatch = if arm == Arm::Eviction {
        "centralized"
    } else {
        "independent"
    };
    std::fs::write(
        &path,
        format!(
            r#"schemaVersion: "2.0"
randomSeed: 7
benchmark:
  model: {DEFAULT_MODEL}
  endpoint:
    url: {url}/v1/chat/completions
    type: chat
    streaming: false
  dataset:
    type: file
    path: {input}
    format: dag_jsonl
    sampling: sequential
  phases:
    type: concurrency
    concurrency: 2
    sessions: {sessions}
  contentServer:
    host: 127.0.0.1
    port: {port}
{serving}  gpu_telemetry: {{enabled: false}}
  server_metrics: {{enabled: false}}
  artifacts:
    records: [jsonl]
    raw: true
runtime:
  workers: {groups}
  worker_groups: {groups}
  dispatch: {dispatch}
"#
        ),
    )
    .unwrap();
    path
}

async fn wait_until(
    profile: &mut RunningProfile,
    deadline: Instant,
    mut ready: impl FnMut() -> bool,
) -> Result<(), String> {
    loop {
        if Instant::now() >= deadline {
            return Err("ordered observation deadline".to_owned());
        }
        if ready() {
            return Ok(());
        }
        if profile
            .try_wait()
            .map_err(|error| error.to_string())?
            .is_some()
        {
            return Err("native child exited before ordered observation".to_owned());
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn failure_artifacts(result: &RunResult, events: &[Value]) {
    let report_path = result.artifacts.dir.join("aiperf-v2.json");
    let report: Option<Value> = report_path
        .is_file()
        .then(|| serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap());
    let mut rows = Vec::new();
    if let Some(path) = result.artifacts.find_file("**/media_records.jsonl") {
        for line in std::fs::read_to_string(path).unwrap().lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            assert!(
                events
                    .iter()
                    .any(|event| event["event"] == "get_completed" && event["rid"] == row["rid"]),
                "saved failure row must join a real GET: {row}"
            );
            rows.push(row);
        }
    }
    let counters = report
        .as_ref()
        .and_then(|report| report.get("media_counters"));
    if let Some(counters) = counters.filter(|value| !value.is_null()) {
        let total = counters["total_fetches"].as_u64().unwrap() as usize;
        assert!(total >= rows.len());
        assert!(
            total
                <= events
                    .iter()
                    .filter(|event| event["event"] == "get_completed")
                    .count()
        );
    }
    eprintln!(
        "failed/cancelled actual artifact evidence {}",
        json!({
            "report_path":report.as_ref().map(|_|report_path),"media_counters":counters,"saved_rows":rows
        })
    );
}

async fn run_arm(arm: Arm) {
    let root = tempfile::tempdir().unwrap();
    let artifacts = root.path().join("artifacts");
    let scratch = root.path().join("workers");
    let gate = root.path().join("terminal-gate");
    for path in [&artifacts, &scratch, &gate] {
        std::fs::create_dir(path).unwrap();
    }
    let scratch = std::fs::canonicalize(scratch).unwrap();
    let blocker = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = blocker.local_addr().unwrap().port();
    let occupied = if arm == Arm::BindFailure {
        Some(blocker)
    } else {
        drop(blocker);
        None
    };
    // Leave the unchanged 180s subprocess cap headroom for failure/cancel drain.
    let deadline = Instant::now() + scaled_deadline(Duration::from_secs(120));
    let (late_seen, _) = watch::channel(false);
    let (action, _) = watch::channel(Action::Hold);
    let provider = Arc::new(Provider {
        base: format!("http://127.0.0.1:{port}/content/"),
        arm,
        deadline,
        late_seen,
        action,
        events: Mutex::new(Vec::new()),
    });
    let app = Router::new()
        .route("/v1/chat/completions", post(inference))
        .with_state(provider.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (shutdown, stopped) = tokio::sync::oneshot::channel();
    let mut server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let _server_guard = AbortServer(server.abort_handle());
    let path = config(root.path(), &format!("http://{address}"), port, arm);
    let folded = if arm == Arm::Fold { "1" } else { "0" };
    let liveness = scaled_deadline(Duration::from_secs(5))
        .as_secs()
        .to_string();
    let collect = scaled_deadline(Duration::from_secs(45))
        .as_secs()
        .to_string();
    let mut environment = vec![
        ("AIPERF_RUNTIME_EXACT_FOLD", folded),
        ("AIPERF_E2E_FAULTS", "1"),
        ("AIPERF_E2E_WORKER_TERMINAL_GATE", gate.to_str().unwrap()),
        ("TMPDIR", scratch.to_str().unwrap()),
    ];
    if arm == Arm::Eviction {
        environment.push((
            "AIPERF_DISTRIBUTED_CREDIT_LIVENESS_TIMEOUT_SECS",
            liveness.as_str(),
        ));
        environment.push(("AIPERF_DISTRIBUTED_COLLECT_TIMEOUT_SECS", collect.as_str()));
    }
    let mut profile = spawn_child_with_binary(
        Path::new(&exec_binary()),
        vec![
            "profile".into(),
            "--config".into(),
            path.display().to_string(),
            "--artifact-dir".into(),
            artifacts.display().to_string(),
            "--ui".into(),
            "simple".into(),
            "--log-level".into(),
            "debug".into(),
            "--tokenizer".into(),
            "builtin".into(),
        ],
        &environment,
        &["AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME"],
        180,
        &artifacts,
        None,
    );
    // Drop order releases provider/terminal waits before RunningProfile reaps children.
    let release = Release {
        gate: gate.clone(),
        action: provider.action.clone(),
    };
    let content_drains = profile.content_drain_observer();
    let lifecycle_events = profile.content_lifecycle_observer();
    #[cfg(target_os = "linux")]
    let mut frozen_worker = None;
    #[cfg(target_os = "linux")]
    let mut freeze_at: Option<Instant> = None;
    #[cfg(target_os = "linux")]
    let (stop_children, children) = {
        let pid = profile.id();
        let mut seen = BTreeMap::new();
        let initial = capture_children(pid, &mut seen);
        let (stop, mut stopped) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(async move {
            initial?;
            loop {
                capture_children(pid, &mut seen)?;
                tokio::select! {
                    _ = &mut stopped => return Ok::<_, String>(seen),
                    _ = tokio::time::sleep(Duration::from_millis(10)) => {}
                }
            }
        });
        (stop, task)
    };
    #[cfg(target_os = "linux")]
    let _children_guard = AbortServer(children.abort_handle());
    let mut bindings = BTreeMap::<String, u32>::new();
    let observation: Result<(), String> = async {
        if arm == Arm::Eviction {
            #[cfg(not(target_os = "linux"))]
            return Err("owned eviction witness requires Linux process identities/pidfds".into());
            #[cfg(target_os = "linux")]
            {
                wait_until(&mut profile, deadline, || {
                    let events = provider.events();
                    events
                        .iter()
                        .filter(|event| event["event"] == "post")
                        .count()
                        == 2
                        && events
                            .iter()
                            .filter(|event| event["event"] == "get_completed")
                            .count()
                            == 2
                        && !events.iter().any(|event| event["event"] == "response")
                })
                .await?;
                let workers = admitted_worker_processes(profile.id())?;
                if workers.keys().copied().collect::<Vec<_>>() != vec![0, 1] {
                    return Err(format!(
                        "actual admitted worker process identities missing: {workers:?}"
                    ));
                }
                let (pid, start) = workers[&1];
                frozen_worker = Some(FrozenWorker::freeze(pid, start)?);
                let stopped_at = Instant::now();
                freeze_at = Some(stopped_at);
                provider.record(json!({"event":"worker_stopped", "worker_group_id":1,
                    "pid":pid, "start_ticks":start}));
                let settle = stopped_at + scaled_deadline(Duration::from_secs(30));
                // Keep both real credits in flight until the issuer diagnoses
                // WG1's loss. Releasing WG0 first would permit its drain Ready
                // to precede the sweep required by this witness's causal DAG.
                wait_until(&mut profile, settle, || {
                    lifecycle_events
                        .borrow()
                        .iter()
                        .any(|line| eviction_of_one(line))
                })
                .await?;
                provider.record(json!({"event":"liveness_sweep_observed", "worker_group_id":1}));
                provider.action.send_replace(Action::Fetch);
                wait_until(&mut profile, settle, || {
                    content_drains.borrow().contains(&0)
                })
                .await?;
                if content_drains.borrow().contains(&1) {
                    return Err("evicted WG1 must never report content execution drain".into());
                }
                wait_until(&mut profile, settle, || gate.join("ready-0").is_file()).await?;
                let directory = std::fs::canonicalize(
                    std::fs::read_to_string(gate.join("ready-0"))
                        .map_err(|error| error.to_string())?,
                )
                .map_err(|error| error.to_string())?;
                if !directory.starts_with(&scratch) {
                    return Err("primary terminal directory escaped owned scratch".into());
                }
                let rows = std::fs::read_to_string(directory.join("profile_export.jsonl"))
                    .map_err(|error| error.to_string())?;
                let rows: Vec<Value> = rows
                    .lines()
                    .map(serde_json::from_str)
                    .collect::<Result<_, _>>()
                    .map_err(|error| error.to_string())?;
                if rows.len() != 1
                    || !rows[0].get("error").is_none_or(Value::is_null)
                    || rows[0]["metadata"]["was_cancelled"] != false
                    || rows[0]["metadata"]["request_end_ns"].as_i64().is_none()
                {
                    return Err(format!(
                        "actual primary completion missing before terminal release: {rows:?}"
                    ));
                }
                let rid = rows[0]["metadata"]["x_request_id"]
                    .as_str()
                    .filter(|rid| !rid.is_empty())
                    .ok_or("missing primary actual completion RID")?;
                bindings.insert(rid.to_owned(), 0);
            }
        }
        if arm.delayed() {
            wait_until(&mut profile, deadline, || {
                content_drains.borrow().contains(&0)
            })
            .await?;
            if gate.join("ready-0").exists() {
                return Err(
                    "primary terminal shipped before held nonprimary execution drained".into(),
                );
            }
            let events = provider.events();
            if !events.iter().any(|event| {
                event["event"] == "get_completed"
                    && event["marker"] == "PRIMARY"
                    && event["status"] == 200
            }) || !events
                .iter()
                .any(|event| event["event"] == "post" && event["marker"] == "LATE")
                || events
                    .iter()
                    .any(|event| event["event"] == "get_started" && event["marker"] == "LATE")
            {
                return Err(format!("missing decisive in-flight ordering: {events:?}"));
            }
            provider.record(json!({"event":"primary_drain_observed"}));
            #[cfg(unix)]
            if arm == Arm::Cancel {
                nix::sys::signal::kill(
                    nix::unistd::Pid::from_raw(profile.id() as i32),
                    nix::sys::signal::Signal::SIGINT,
                )
                .map_err(|error| error.to_string())?;
                provider.record(json!({"event":"native_sigint"}));
                let cancelled = profile.phase_drain_observer();
                wait_until(&mut profile, deadline, || {
                    let groups = cancelled.borrow();
                    groups.contains(&0) && groups.contains(&1)
                })
                .await?;
            }
            provider.action.send_replace(match arm {
                Arm::Failure => Action::FailAfterFetch,
                Arm::Cancel => Action::Cancel,
                _ => Action::Fetch,
            });
        }
        if arm.succeeds() && arm.groups() > 1 {
            let ready = [gate.join("ready-0"), gate.join("ready-1")];
            let mut held = None;
            loop {
                let seen = ready.each_ref().map(|path| path.is_file());
                if seen.iter().any(|ready| *ready) && held.is_none() {
                    held = Some(Instant::now() + Duration::from_secs(45));
                }
                let until = held.map_or(deadline, |hold| hold.min(deadline));
                if Instant::now() >= until {
                    return Err("terminal startup/hold budget expired".into());
                }
                if seen.iter().all(|ready| *ready) {
                    break;
                }
                if profile
                    .try_wait()
                    .map_err(|error| error.to_string())?
                    .is_some()
                {
                    return Err("native exited before both terminal directories".into());
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let until = held.unwrap().min(deadline);
            let mut directories = BTreeSet::new();
            let mut completed = [0usize; 2];
            for (group, ready) in ready.iter().enumerate() {
                let directory = std::fs::canonicalize(
                    std::fs::read_to_string(ready).map_err(|error| error.to_string())?,
                )
                .map_err(|error| error.to_string())?;
                if !directory.starts_with(&scratch) || !directories.insert(directory.clone()) {
                    return Err("worker directories are not distinct/confined".into());
                }
                let rows = std::fs::read_to_string(directory.join("profile_export.jsonl"))
                    .map_err(|error| error.to_string())?;
                for line in rows.lines() {
                    let row: Value =
                        serde_json::from_str(line).map_err(|error| error.to_string())?;
                    if !row.get("error").is_none_or(Value::is_null)
                        || row["metadata"]["was_cancelled"] != false
                        || row["metadata"]["request_end_ns"].as_i64().is_none()
                    {
                        return Err(format!("non-successful worker record: {row}"));
                    }
                    let rid = row["metadata"]["x_request_id"]
                        .as_str()
                        .filter(|rid| !rid.is_empty())
                        .ok_or("missing actual worker RID")?;
                    if bindings.insert(rid.to_owned(), group as u32).is_some() {
                        return Err("duplicate actual worker RID".into());
                    }
                    completed[group] += 1;
                }
            }
            let expected = if arm == Arm::ZeroOwned {
                [1, 0]
            } else {
                [1, 1]
            };
            if completed != expected {
                return Err(format!(
                    "actual group completions {completed:?}, expected {expected:?}"
                ));
            }
            if arm.serving() {
                wait_until(&mut profile, until, || content_drains.borrow().contains(&1)).await?;
            }
            if Instant::now() >= until {
                return Err("terminal hold expired before artifact inspection finished".into());
            }
        }
        Ok(())
    }
    .await;
    // An explicit failed eviction observation is already a failing oracle:
    // cancel this owned run for cleanup rather than waiting for its backstop.
    #[cfg(unix)]
    if arm == Arm::Eviction && observation.is_err() && matches!(profile.try_wait(), Ok(None)) {
        let _ = nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(profile.id() as i32),
            nix::sys::signal::Signal::SIGINT,
        );
    }
    // Release even on every explicit observation failure, before collecting output.
    let terminal_release = std::fs::write(gate.join("release"), b"release");
    drop(release);
    let result = tokio::task::spawn_blocking(move || profile.finish())
        .await
        .expect("join owned native profile");
    assert!(
        !result.output().contains("AIPERF_E2E_HARNESS_TIMEOUT"),
        "{arm:?}: native cleanup required harness deadline escalation; observation={observation:?}; exit={}\noutput={}\nartifacts={}\nprovider={:?}",
        result.exit_code,
        result.output(),
        artifact_inventory(&artifacts),
        provider.events()
    );
    #[cfg(target_os = "linux")]
    let children = {
        let _ = stop_children.send(());
        children.await.expect("join owned process observer")
    };
    let _ = shutdown.send(());
    let provider_stopped =
        tokio::time::timeout(scaled_deadline(Duration::from_secs(10)), &mut server).await;
    let provider_timed_out = provider_stopped.is_err();
    let provider_clean = matches!(provider_stopped, Ok(Ok(())));
    if provider_timed_out {
        server.abort();
        let _ = server.await;
    }
    let events = provider.events();
    std::fs::write(
        root.path().join("provider-ledger.json"),
        serde_json::to_vec_pretty(&events).unwrap(),
    )
    .unwrap();
    eprintln!(
        "{arm:?}: provider ledger {}",
        serde_json::to_string(&events).unwrap()
    );
    let diagnostic = format!(
        "{arm:?}: exit={}\noutput={}\nartifacts={}\nprovider={events:?}",
        result.exit_code,
        result.output(),
        artifact_inventory(&artifacts)
    );
    // Keep full native output in failure diagnostics, not successful proof logs;
    // the eviction arm still prints its selected controller causal events.
    eprintln!("{arm:?}: native exit={}", result.exit_code);
    assert!(
        observation.is_ok(),
        "{}: {diagnostic}",
        observation.unwrap_err()
    );
    assert!(
        terminal_release.is_ok(),
        "terminal release failed: {diagnostic}"
    );
    assert!(
        provider_clean,
        "provider connections did not drain: {diagnostic}"
    );
    #[cfg(target_os = "linux")]
    {
        let children = children.unwrap_or_else(|error| panic!("{error}: {diagnostic}"));
        if arm == Arm::Eviction {
            assert!(
                frozen_worker.is_some(),
                "the exact WG1 process was never frozen: {diagnostic}"
            );
        }
        eprintln!("{arm:?}: observed native process instances {children:?}");
        if arm != Arm::BindFailure {
            let minimum = if arm.groups() == 1 { 2 } else { 4 };
            assert!(
                children.len() >= minimum,
                "native tree was not observed: {diagnostic}"
            );
        }
        for (pid, start) in children {
            assert_ne!(
                process_start(pid).unwrap(),
                Some(start),
                "observed native process {pid}/{start} survived teardown: {diagnostic}"
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    eprintln!("{arm:?}: process-instance cleanup observation requires Linux /proc");
    if arm != Arm::BindFailure {
        let closed = std::net::TcpListener::bind(("127.0.0.1", port));
        assert!(
            closed.is_ok(),
            "content listener survived native teardown: {diagnostic}"
        );
    }
    // BindFailure never owned a native listener: releasing this fixture's
    // blocker is not evidence of native cleanup. Process checks above still apply.
    drop(occupied);
    if arm == Arm::BindFailure {
        assert!(
            result.exit_code > 0 && result.output().contains("binding content server"),
            "{diagnostic}"
        );
        assert!(
            events.is_empty(),
            "no inference may dispatch before publication: {diagnostic}"
        );
        assert!(
            !artifacts.join("aiperf-v2.json").exists(),
            "a failed listener cannot manufacture a report: {diagnostic}"
        );
        failure_artifacts(&result, &events);
        return;
    }
    assert!(
        !events
            .iter()
            .any(|event| event["event"] == "provider_error"),
        "{diagnostic}"
    );
    if arm == Arm::Cancel {
        assert_eq!(result.exit_code, 0, "{diagnostic}");
        assert!(
            !events
                .iter()
                .any(|event| event["event"] == "get_started" && event["marker"] == "LATE"),
            "{diagnostic}"
        );
        assert!(
            !result
                .output()
                .contains("cancelled distributed partial report drain timed out"),
            "cooperative cancellation must commit its partial report: {diagnostic}"
        );
        assert!(
            !result
                .output()
                .contains("worker groups did not acknowledge cancel before escalation"),
            "cooperative cancellation must not require native worker termination: {diagnostic}"
        );
        assert!(artifacts.join("aiperf-v2.json").is_file(), "{diagnostic}");
        let report = result.artifacts.native_json();
        assert_eq!(report["summary"]["was_cancelled"], true, "{diagnostic}");
        assert_eq!(
            report["media_counters"],
            json!({"total_fetches":1,"completed_fetches":1,"incomplete_fetches":0,"unmatched":0,"negative_ttmf":0}),
            "only the actual completed primary GET is counted: {diagnostic}"
        );
        let primary = events
            .iter()
            .find(|event| event["event"] == "post" && event["marker"] == "PRIMARY")
            .unwrap();
        let raw = result.artifacts.raw_records();
        assert_eq!(
            raw.iter()
                .filter(|row| {
                    row["payload"] == primary["body"]
                        && row["metadata"]["x_request_id"] == primary["rid"]
                        && row["metadata"]["was_cancelled"] == false
                })
                .count(),
            1,
            "completed primary record must survive cancellation: {diagnostic}"
        );
        let media = result
            .artifacts
            .find_file("**/media_records.jsonl")
            .expect("observed primary media survives cooperative cancellation");
        let media = std::fs::read_to_string(media).unwrap();
        let media: Vec<Value> = media
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        crate::media_metrics::assert_media_metrics(&report, &media);
        assert_eq!(media.len(), 1, "{diagnostic}");
        assert_eq!(media[0]["rid"], primary["rid"], "{diagnostic}");
        assert_eq!(media[0]["status"], 200, "{diagnostic}");
        failure_artifacts(&result, &events);
        return;
    }
    if arm == Arm::Eviction {
        assert_eq!(result.exit_code, 1, "{diagnostic}");
        #[cfg(target_os = "linux")]
        {
            let elapsed = freeze_at
                .expect("actual WG1 freeze must have occurred")
                .elapsed();
            assert!(
                elapsed < scaled_deadline(Duration::from_secs(30)),
                "eviction must settle before its 45s collection backstop: {elapsed:?}; {diagnostic}"
            );
        }
        let output = result.output();
        assert!(
            !output.contains("distributed run timed out with"),
            "{diagnostic}"
        );
        assert!(output.contains("no longer waiting for it"), "{diagnostic}");
        assert!(
            output.contains("controller-owned routing completed every phase"),
            "{diagnostic}"
        );
        assert!(
            output.lines().any(|line| {
                line.contains("controller-owned routing completed every phase")
                    && log_field(line, "worker_loss")
                        .and_then(|value| value.parse::<u64>().ok())
                        .is_some_and(|count| count >= 1)
            }),
            "the actual held WG1 credit must be diagnosed lost: {diagnostic}"
        );
        let lifecycle = lifecycle_events.borrow();
        eprintln!("Eviction: actual controller lifecycle events {lifecycle:?}");
        let sweep = lifecycle
            .iter()
            .position(|line| eviction_of_one(line))
            .expect("actual WG1 sweep");
        let is_drain = |line: &str| log_field(line, "gate") == Some("aiperf.content_server.drain");
        let ready: Vec<_> = lifecycle
            .iter()
            .enumerate()
            .filter(|(_, line)| {
                is_drain(line)
                    && line.contains("content-server gate Ready accounted")
                    && log_field(line, "worker_group_id") == Some("0")
            })
            .collect();
        let excused: Vec<_> = lifecycle
            .iter()
            .enumerate()
            .filter(|(_, line)| {
                is_drain(line)
                    && line.contains("content-server gate member excused")
                    && log_field(line, "worker_group_id") == Some("1")
                    && log_field(line, "cause") == Some("Liveness")
            })
            .collect();
        let released: Vec<_> = lifecycle
            .iter()
            .enumerate()
            .filter(|(_, line)| is_drain(line) && line.contains("content-server gate released"))
            .collect();
        assert_eq!(ready.len(), 1, "{diagnostic}");
        assert_eq!(excused.len(), 1, "{diagnostic}");
        assert_eq!(released.len(), 1, "{diagnostic}");
        assert!(
            sweep < ready[0].0
                && sweep < excused[0].0
                && ready[0].0 < released[0].0
                && excused[0].0 < released[0].0,
            "actual causal DAG, not a fabricated total order: {lifecycle:?}; {diagnostic}"
        );
        assert!(
            !lifecycle.iter().any(|line| is_drain(line)
                && line.contains("content-server gate Ready accounted")
                && log_field(line, "worker_group_id") == Some("1")),
            "{diagnostic}"
        );
        assert_eq!(
            content_drains.borrow().iter().copied().collect::<Vec<_>>(),
            vec![0],
            "{diagnostic}"
        );
        assert!(artifacts.join("aiperf-v2.json").is_file(), "{diagnostic}");
        let report = result.artifacts.native_json();
        assert_eq!(report["summary"]["was_cancelled"], false, "{diagnostic}");
        assert_eq!(
            report["run"]["graph_facts_omission"]["missing_worker_group_ids"],
            json!([1]),
            "{diagnostic}"
        );
        let exported = result.artifacts.json();
        assert_eq!(exported["is_complete"], false, "{diagnostic}");
        assert_eq!(exported["was_cancelled"], false, "{diagnostic}");
        assert!(
            exported["incomplete_reason"]
                .as_str()
                .unwrap()
                .contains("liveness eviction"),
            "{diagnostic}"
        );
        let raw = result.artifacts.raw_records();
        assert_eq!(
            raw.len(),
            1,
            "no evicted WG1 record may be fabricated: {diagnostic}"
        );
        let rid = raw[0]["metadata"]["x_request_id"].as_str().unwrap();
        assert_eq!(bindings.get(rid), Some(&0), "{diagnostic}");
        assert_eq!(raw[0]["metadata"]["was_cancelled"], false, "{diagnostic}");
        assert!(
            events.iter().any(|event| event["event"] == "post"
                && event["rid"] == rid
                && event["body"] == raw[0]["payload"]),
            "{diagnostic}"
        );
        let gets: Vec<_> = events
            .iter()
            .filter(|event| event["event"] == "get_completed")
            .collect();
        assert_eq!(
            gets.len(),
            2,
            "both real provider GETs completed before freeze: {diagnostic}"
        );
        assert!(
            gets.iter()
                .all(|get| get["status"] == 200 && get["bytes"] == IMAGE.len()),
            "{diagnostic}"
        );
        assert_eq!(
            report["media_counters"],
            json!({"total_fetches":gets.len(),"completed_fetches":gets.len(),"incomplete_fetches":0,"unmatched":0,"negative_ttmf":0}),
            "{diagnostic}"
        );
        let media = result
            .artifacts
            .find_file("**/media_records.jsonl")
            .expect("actual observed media");
        let media = std::fs::read_to_string(media).unwrap();
        let media: Vec<Value> = media
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        crate::media_metrics::assert_media_metrics(&report, &media);
        let media_rids: BTreeSet<_> = media
            .iter()
            .map(|row| row["rid"].as_str().unwrap())
            .collect();
        assert_eq!(media.len(), gets.len(), "{diagnostic}");
        assert_eq!(media_rids.len(), gets.len(), "{diagnostic}");
        assert!(
            media
                .iter()
                .all(|row| row["status"] == 200 && gets.iter().any(|get| get["rid"] == row["rid"])),
            "{diagnostic}"
        );
        assert!(
            media_rids.contains(rid),
            "completed WG0 media must survive: {diagnostic}"
        );
        return;
    }
    if arm == Arm::Failure {
        assert!(
            result.exit_code > 0 && result.output().contains("502"),
            "{diagnostic}"
        );
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "provider_failure"),
            "{diagnostic}"
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event["event"] == "get_completed")
                .count(),
            2,
            "{diagnostic}"
        );
        failure_artifacts(&result, &events);
        return;
    }
    assert!(result.success(), "{diagnostic}");
    let output = result.output();
    let retention: Vec<_> = output
        .lines()
        .filter(|line| line.contains("graph record retention path selected"))
        .collect();
    assert_eq!(retention.len(), arm.groups() as usize, "{diagnostic}");
    let expected = format!("exact_fold={}", arm == Arm::Fold);
    assert!(
        retention.iter().all(|line| line.contains(&expected)),
        "{diagnostic}"
    );
    let raw = result.artifacts.raw_records();
    assert_eq!(raw.len(), arm.sessions(), "{diagnostic}");
    for post in events.iter().filter(|event| event["event"] == "post") {
        let matched: Vec<_> = raw
            .iter()
            .filter(|row| row["payload"] == post["body"])
            .collect();
        assert_eq!(
            matched.len(),
            1,
            "actual raw request must equal received wire: {diagnostic}"
        );
        if arm.serving() {
            assert_eq!(
                matched[0]["metadata"]["x_request_id"], post["rid"],
                "{diagnostic}"
            );
        }
    }
    let report = result.artifacts.native_json();
    let gets: Vec<_> = events
        .iter()
        .filter(|event| event["event"] == "get_completed")
        .collect();
    if !arm.serving() {
        assert!(
            gets.is_empty()
                && report.get("media_counters").is_none()
                && report.get("media_metrics").is_none(),
            "{diagnostic}"
        );
        assert!(
            content_drains.borrow().is_empty(),
            "unwired execution must not signal: {diagnostic}"
        );
        return;
    }
    let expected_fetches =
        arm.sessions() + usize::from(matches!(arm, Arm::Retain | Arm::Fold | Arm::Local));
    assert_eq!(gets.len(), expected_fetches, "{diagnostic}");
    if arm.groups() == 1 {
        assert!(
            content_drains.borrow().is_empty(),
            "local execution has no controller gate: {diagnostic}"
        );
    }
    assert_eq!(
        report["media_counters"],
        json!({"total_fetches":gets.len(),"completed_fetches":gets.len(),"incomplete_fetches":0,"unmatched":0,"negative_ttmf":0}),
        "{diagnostic}"
    );
    let path = result
        .artifacts
        .find_file("**/media_records.jsonl")
        .expect("actual media rows");
    let rows = std::fs::read_to_string(path).unwrap();
    let media_rows: Vec<Value> = rows
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    crate::media_metrics::assert_media_metrics(&report, &media_rows);
    let mut observed_rids = BTreeSet::new();
    let mut fetch_groups = BTreeSet::new();
    for line in rows.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        assert_eq!(row["status"], 200, "{diagnostic}");
        let rid = row["rid"].as_str().expect("media RID");
        observed_rids.insert(rid.to_owned());
        assert!(
            gets.iter()
                .any(|get| get["rid"] == rid && get["bytes"] == IMAGE.len()),
            "{diagnostic}"
        );
        if arm.groups() > 1 {
            fetch_groups.insert(
                *bindings
                    .get(rid)
                    .expect("actual worker completion for media RID"),
            );
        }
    }
    assert_eq!(observed_rids.len(), arm.sessions(), "{diagnostic}");
    if arm.groups() > 1 {
        let expected = if arm == Arm::ZeroOwned {
            vec![0]
        } else {
            vec![0, 1]
        };
        assert_eq!(
            fetch_groups.into_iter().collect::<Vec<_>>(),
            expected,
            "{diagnostic}"
        );
        for post in events.iter().filter(|event| event["event"] == "post") {
            let rid = post["rid"].as_str().unwrap();
            assert_eq!(
                bindings.get(rid).copied(),
                Some(if post["marker"] == "PRIMARY" { 0 } else { 1 }),
                "{diagnostic}"
            );
        }
    }
    if arm.delayed() {
        let at = |event: &str, marker: Option<&str>| {
            events
                .iter()
                .position(|row| {
                    row["event"] == event && marker.is_none_or(|marker| row["marker"] == marker)
                })
                .unwrap()
        };
        assert!(
            at("post", Some("LATE")) < at("response", Some("PRIMARY")),
            "{diagnostic}"
        );
        assert!(
            at("primary_drain_observed", None) < at("get_started", Some("LATE")),
            "{diagnostic}"
        );
        assert!(
            at("get_completed", Some("LATE")) < at("response", Some("LATE")),
            "{diagnostic}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn distributed_graph_keeps_serving_delayed_inflight_fetch_retain_and_fold() {
    run_arm(Arm::Retain).await;
    run_arm(Arm::Fold).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn distributed_graph_media_provider_failure_releases_waiters() {
    run_arm(Arm::Failure).await;
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn distributed_graph_media_cancellation_releases_waiters() {
    run_arm(Arm::Cancel).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_content_lifecycle_zero_owned_local_and_unwired_neighbors() {
    run_arm(Arm::ZeroOwned).await;
    run_arm(Arm::Local).await;
    run_arm(Arm::Unwired).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn distributed_graph_content_listener_failure_precedes_dispatch() {
    run_arm(Arm::BindFailure).await;
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn centralized_graph_content_drain_excuses_an_evicted_nonprimary() {
    run_arm(Arm::Eviction).await;
}
