// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(unix)]

//! Imported Codex session sets ship over the authenticated distributed TLS artifact plane.
//!
//! The multi-worker-group run uses the real `aiperf` controller and worker groups, while
//! the in-process mock server receives every reconstructed imported request. The raw
//! record set must match a one-worker-group run over the same exact source set.

use crate::common;
use std::fs::{self, File};
use std::net::{SocketAddr, TcpListener};
#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

use aiperf_core::protocol::controller::ArtifactTlsIdentity;
use aiperf_core::protocol::controller::PrivateBootstrapMaterial;
use aiperf_core::protocol::controller::join::projection::LocalSecretSlots;
use aiperf_core::protocol::controller::join::{RunToken, TrustMode};
use aiperf_engine::distributed::run_bootstrap::{
    CONTROLLER_PRIVATE_BOOTSTRAP_FILE_ENV, PRIVATE_BOOTSTRAP_FILE_ENV,
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use common::*;
use serde_json::{Value, json};

const SESSIONS: u32 = 3;
const WORKER_GROUPS: u32 = 3;
const CONCURRENCY: u32 = 3;
// The worker's registration window (opened at the answered `_hello`) and the
// controller's all-registered wait both ride this value. The controller's
// startup is the connect phase's budget
// (AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS, default 300s), not this window's.
const CROSS_HOST_REGISTER_TIMEOUT_SECS: &str = "10";
const PRIVATE_SOURCE_SENTINEL: &str = "PRIVATE_SOURCE_SENTINEL";

fn write_codex_session_set(root: &Path) -> PathBuf {
    let sessions = root.join("sessions");
    fs::create_dir_all(&sessions).expect("create imported-session directory");
    for session in 0..SESSIONS {
        let session_id = format!("distributed-import-{session}");
        let body = [
            json!({"type": "session_meta", "payload": {"id": session_id}}),
            json!({"type": "response_item", "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": format!("imported distributed prompt {session}")}],
            }}),
            json!({"type": "response_item", "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": format!("recorded reply {session}")}],
            }}),
        ]
        .into_iter()
        .map(|record| record.to_string())
        .collect::<Vec<_>>()
        .join("\n")
            + "\n";
        fs::write(sessions.join(format!("session-{session}.jsonl")), body)
            .expect("write imported Codex session");
    }
    fs::write(root.join("credentials.txt"), PRIVATE_SOURCE_SENTINEL)
        .expect("write ignored credentials decoy");
    fs::write(
        root.join("ignored-source.jsonl"),
        format!("{{\"private\":\"{PRIVATE_SOURCE_SENTINEL}\"}}\n"),
    )
    .expect("write ignored JSONL decoy");
    sessions
}

fn config(url: &str, source: &Path, replay_root: &Path, worker_groups: u32) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: {DEFAULT_MODEL}\n\
        \x20 endpoint:\n\
        \x20   url: {url}\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   path: {}\n\
        \x20   format: agent_recording\n\
        \x20   graph:\n\
        \x20     source_format: codex\n\
        \x20     replay_root: {}\n\
        \x20 profiling:\n\
        \x20   type: concurrency\n\
        \x20   sessions: {SESSIONS}\n\
        \x20   concurrency: {CONCURRENCY}\n\
        \x20 artifacts:\n\
        \x20   records:\n\
        \x20     - jsonl\n\
        \x20   raw: true\n\
         runtime:\n\
        \x20 worker_groups: {worker_groups}\n",
        source.display(),
        replay_root.display(),
    )
}

// Exercise real synthetic preparation without making the no-source-server
// admission fixture rebuild a large HF tokenizer/corpus in all three processes.
// That setup precedes execution live coverage and can exhaust this fixture's
// watchdog even though registration, preflight and START have all succeeded.
fn ordinary_synthetic_config(url: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: {DEFAULT_MODEL}\n  tokenizer:\n    name: builtin\n    revision: main\n    trust_remote_code: false\n    apply_chat_template: false\n  endpoint:\n    url: {url}\n    type: chat\n    streaming: true\n  dataset:\n    type: synthetic\n    entries: {SESSIONS}\n    prompts:\n      isl: 8\n      osl: 4\n  phases:\n    type: concurrency\n    requests: {SESSIONS}\n    concurrency: 1\n  artifacts:\n    records:\n      - jsonl\n    raw: true\n  runtime:\n    worker_groups: 2\n"
    )
}

fn auto_atif_config(url: &str, source: &Path, replay_root: &Path, include_graph: bool) -> String {
    let graph = if include_graph {
        format!(
            "\x20   graph:\n\
             \x20     source_format: auto\n\
             \x20     replay_root: {}\n\
             \x20     execute_tools: false\n",
            replay_root.display()
        )
    } else {
        String::new()
    };
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: {DEFAULT_MODEL}\n\
        \x20 endpoint:\n\
        \x20   url: {url}\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   path: {}\n\
        \x20   format: agent_recording\n\
        \x20   sampling: sequential\n\
        {graph}\
        \x20 profiling:\n\
        \x20   type: concurrency\n\
        \x20   sessions: 2\n\
        \x20   concurrency: 1\n\
        \x20 artifacts:\n\
        \x20   records:\n\
        \x20     - jsonl\n\
        \x20   raw: true\n\
         runtime:\n\
        \x20 worker_groups: 2\n",
        source.display(),
    )
}

fn run_imported_sessions(
    harness: &AIPerfHarness,
    source: &Path,
    replay_root: &Path,
    worker_groups: u32,
    force_http: bool,
) -> RunResult {
    let temporary = tempfile::tempdir().expect("config temporary directory");
    let path = temporary.path().join("imported-sessions.yaml");
    fs::write(
        &path,
        config(&harness.mock.url, source, replay_root, worker_groups),
    )
    .expect("write imported-session config");
    let mut env = vec![(
        "AIPERF_LOG",
        "warn,aiperf=info,aiperf_distributed_artifact=debug",
    )];
    if force_http {
        env.push(("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1"));
    }
    harness.run_env(&format!("--config {} --ui simple", path.display()), &env)
}

fn raw_projection(record: &Value) -> String {
    json!({
        "payload": record["payload"],
        "error": record["error"],
        "status": record["status"],
    })
    .to_string()
}

fn raw_response_text(record: &Value) -> String {
    record["responses"]
        .as_array()
        .expect("raw record responses must be an array")
        .iter()
        .flat_map(|response| {
            response["packets"]
                .as_array()
                .expect("raw response packets must be an array")
        })
        .filter(|packet| packet["name"] == "data")
        .filter_map(|packet| packet["value"].as_str())
        .filter_map(|chunk| serde_json::from_str::<Value>(chunk).ok())
        .filter_map(|chunk| {
            chunk
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .collect()
}

fn sorted_raw_records(result: &RunResult) -> Vec<String> {
    let mut records: Vec<_> = result
        .artifacts
        .raw_records()
        .iter()
        .map(raw_projection)
        .collect();
    records.sort();
    records
}

fn assert_auto_atif_raw_records(result: &RunResult, expected_tools: &Value) {
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 4, "raw records={records:#?}");
    for instance in 0..2 {
        let marker = format!("::instance-{instance}:");
        let mut instance_records: Vec<_> = records
            .iter()
            .filter(|record| {
                record["metadata"]["x_correlation_id"]
                    .as_str()
                    .is_some_and(|correlation| correlation.contains(&marker))
            })
            .collect();
        instance_records.sort_by_key(|record| {
            record["metadata"]["x_correlation_id"]
                .as_str()
                .expect("instance correlation")
                .to_owned()
        });
        assert_eq!(
            instance_records.len(),
            2,
            "instance {instance} must execute its own two-call history: {records:#?}"
        );
        assert!(
            instance_records[0]["metadata"]["x_correlation_id"]
                .as_str()
                .is_some_and(|correlation| correlation.ends_with(":llm_0"))
        );
        assert!(
            instance_records[1]["metadata"]["x_correlation_id"]
                .as_str()
                .is_some_and(|correlation| correlation.ends_with(":llm_1"))
        );
        assert_eq!(
            instance_records[0]["payload"]["messages"],
            json!([
                {"role": "system", "content": "Follow the task."},
                {"role": "user", "content": "Read a value."},
            ])
        );
        assert_eq!(
            instance_records[1]["payload"]["messages"],
            json!([
                {"role": "system", "content": "Follow the task."},
                {"role": "user", "content": "Read a value."},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "call_lookup_1", "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"key\":\"answer\"}"}
                }]},
                {"role": "tool", "tool_call_id": "call_lookup_1", "content": "42"},
                {"role": "assistant", "content": "Environment note"},
                {"role": "user", "content": "Use that value."},
            ])
        );
        for record in instance_records {
            assert_eq!(record["status"], 200, "raw record={record}");
            assert!(record["error"].is_null(), "raw record={record}");
            assert_eq!(
                &record["payload"]["tools"], expected_tools,
                "distributed Auto ATIF instance {instance} changed the complete tool schema"
            );
            assert!(!raw_response_text(record).is_empty());
        }
    }
}

fn dataset_serve_observables(result: &RunResult) -> Vec<String> {
    let log = result
        .artifacts
        .find_file("**/aiperf.log")
        .expect("logs/aiperf.log should exist");
    fs::read_to_string(log)
        .unwrap_or_default()
        .lines()
        .filter(|line| line.contains("served dataset source over TLS/authenticated transfer"))
        .map(str::to_owned)
        .collect()
}

fn regular_artifact_texts(root: &Path) -> Vec<String> {
    let mut pending = vec![root.to_path_buf()];
    let mut texts = Vec::new();
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory).expect("read artifact directory") {
            let entry = entry.expect("read artifact entry");
            let path = entry.path();
            let kind = entry.file_type().expect("inspect artifact entry");
            if kind.is_dir() {
                pending.push(path);
            } else if kind.is_file() {
                texts.push(
                    String::from_utf8_lossy(&fs::read(&path).expect("read regular artifact"))
                        .into_owned(),
                );
            }
        }
    }
    texts
}

fn regular_artifact_bytes(root: &Path) -> Vec<Vec<u8>> {
    let mut pending = vec![root.to_path_buf()];
    let mut bytes = Vec::new();
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory).expect("read artifact directory") {
            let entry = entry.expect("read artifact entry");
            let path = entry.path();
            if entry.file_type().expect("inspect artifact entry").is_dir() {
                pending.push(path);
            } else if path.is_file() {
                bytes.push(fs::read(path).expect("read artifact bytes"));
            }
        }
    }
    bytes
}

const FIXTURE_RUN_ID: [u8; 16] = [0xA6; 16];
const FIXTURE_TOKEN_HEX: &str = "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1";
const FIXTURE_WRONG_TOKEN_HEX: &str = "5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c";

/// One TLS identity per test process, so scanners know the private key bytes
/// the fixture handed the controller.
fn fixture_artifact_identity() -> &'static ArtifactTlsIdentity {
    static IDENTITY: OnceLock<ArtifactTlsIdentity> = OnceLock::new();
    IDENTITY.get_or_init(|| ArtifactTlsIdentity::generate().expect("generate artifact identity"))
}

fn decode_fixture_hex(value: &str) -> Vec<u8> {
    value
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).expect("hex"), 16).expect("hex"))
        .collect()
}

/// Every private byte string the fixture provisions: both run PSKs and the
/// controller-only artifact TLS key. The run id and certificate are public pins.
fn fixture_private_needles() -> Vec<Vec<u8>> {
    vec![
        decode_fixture_hex(FIXTURE_TOKEN_HEX),
        decode_fixture_hex(FIXTURE_WRONG_TOKEN_HEX),
        fixture_controller_material()
            .artifact_private_key()
            .to_vec(),
    ]
}

fn assert_bytes_free_of_private_needles(label: &str, haystacks: &[Vec<u8>]) {
    for needle in fixture_private_needles() {
        let base64 = STANDARD.encode(&needle);
        let hex = needle
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert!(
            haystacks
                .iter()
                .all(|bytes| !bytes.windows(needle.len()).any(|window| window == needle)),
            "raw fixture private material leaked into {label}"
        );
        assert!(
            haystacks.iter().all(|bytes| {
                let text = String::from_utf8_lossy(bytes);
                !text.contains(&base64) && !text.contains(&hex)
            }),
            "encoded fixture private material leaked into {label}"
        );
    }
}

fn assert_private_material_absent(result: &RunResult) {
    let mut outputs = regular_artifact_bytes(&result.artifacts.dir);
    outputs.push(result.stdout.clone().into_bytes());
    outputs.push(result.stderr.clone().into_bytes());
    assert_bytes_free_of_private_needles("controller output or artifacts", &outputs);
}

fn assert_fixture_private_material_absent(root: &Path) {
    let mut outputs = Vec::new();
    for entry in fs::read_dir(root).expect("read fixture root") {
        let path = entry.expect("read fixture entry").path();
        if matches!(
            path.extension().and_then(|value| value.to_str()),
            Some("stdout" | "stderr")
        ) {
            outputs.push(fs::read(path).expect("read fixture child output"));
        }
    }
    let artifact_root = root.join("artifacts");
    if artifact_root.is_dir() {
        outputs.extend(regular_artifact_bytes(&artifact_root));
    }
    assert_bytes_free_of_private_needles("child output or artifact", &outputs);
}

fn fixture_dataset_transfer_count(root: &Path) -> usize {
    // Bootstrap mirrors pre-handoff logs to stderr; stdout counts each real
    // transfer once without double-counting that echo.
    ["controller.stdout"]
        .into_iter()
        .map(|name| {
            let output = fs::read(root.join(name)).unwrap_or_default();
            String::from_utf8_lossy(&output)
                .lines()
                .filter(|line| {
                    line.contains("served dataset source over TLS/authenticated transfer")
                })
                .count()
        })
        .sum()
}

fn has_execution_output(root: &Path) -> bool {
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        if !directory.is_dir() {
            continue;
        }
        for entry in fs::read_dir(directory).expect("read execution namespace") {
            let entry = entry.expect("read execution entry");
            let path = entry.path();
            if entry.file_type().expect("inspect execution entry").is_dir() {
                pending.push(path);
                continue;
            }
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name == "aiperf-v2.json"
                || name == "profile_export.jsonl"
                || name == "profile_export_raw.jsonl"
            {
                return true;
            }
        }
    }
    false
}

fn mock_chat_request_arrivals(state: &aiperf_mock_server::AppState) -> u64 {
    state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_BY_MODEL
        .with_label_values(&[DEFAULT_MODEL, "/v1/chat/completions"])
        .get()
}

fn has_worker_group_local_native_report(root: &Path) -> bool {
    let mut directories = vec![root.to_path_buf()];
    while let Some(directory) = directories.pop() {
        for entry in fs::read_dir(directory).expect("read worker-group-local namespace") {
            let entry = entry.expect("read worker-group-local entry");
            if entry
                .file_type()
                .expect("inspect worker-group-local entry")
                .is_dir()
            {
                directories.push(entry.path());
            } else if entry.file_name() == "aiperf-v2.json" {
                return true;
            }
        }
    }
    false
}

fn prepared_graph_leaf_widths(root: &Path) -> Vec<u64> {
    let mut directories = vec![root.to_path_buf()];
    let mut widths = Vec::new();
    while let Some(directory) = directories.pop() {
        for entry in fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                directories.push(entry.path());
            } else if kind.is_file() && entry.file_name() == "aiperf-v2.json" {
                let raw: Value = serde_json::from_slice(&fs::read(entry.path()).unwrap()).unwrap();
                if raw["run"].get("graph").is_some() {
                    let width = raw["run"]["executed_workers"].as_u64().unwrap();
                    assert_eq!(raw["run"]["graph"]["worker_count"], width);
                    widths.push(width);
                }
            }
        }
    }
    widths.sort_unstable();
    widths
}

const CONTROLLER_LISTENER_FD: i32 = 3;
const ARTIFACT_LISTENER_FD: i32 = 4;
const SCRATCH_HOLD_FD: i32 = 5;

static DISTRIBUTED_PROCESS_FIXTURE_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

#[cfg(unix)]
fn cloexec_pipe() -> std::io::Result<[i32; 2]> {
    let mut fds = [0; 2];
    #[cfg(target_os = "linux")]
    let result = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    #[cfg(not(target_os = "linux"))]
    let result = unsafe { libc::pipe(fds.as_mut_ptr()) };
    if result == -1 {
        return Err(std::io::Error::last_os_error());
    }

    #[cfg(not(target_os = "linux"))]
    for fd in fds {
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } == -1 {
            let error = std::io::Error::last_os_error();
            for owned_fd in fds {
                unsafe {
                    libc::close(owned_fd);
                }
            }
            return Err(error);
        }
    }

    Ok(fds)
}

pub(super) async fn distributed_process_fixture_lock() -> tokio::sync::MutexGuard<'static, ()> {
    DISTRIBUTED_PROCESS_FIXTURE_LOCK
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await
}

trait ProcessOps {
    fn id(&self) -> u32;
    fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>>;
    fn kill(&mut self) -> std::io::Result<()>;
    fn wait(&mut self) -> std::io::Result<std::process::ExitStatus>;
}

impl ProcessOps for Child {
    fn id(&self) -> u32 {
        Child::id(self)
    }

    fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        Child::try_wait(self)
    }

    fn kill(&mut self) -> std::io::Result<()> {
        Child::kill(self)
    }

    fn wait(&mut self) -> std::io::Result<std::process::ExitStatus> {
        Child::wait(self)
    }
}

struct DeploymentChild {
    child: Option<Box<dyn ProcessOps>>,
    output_paths: Option<(PathBuf, PathBuf)>,
}

struct DeploymentChildren {
    children: Vec<DeploymentChild>,
}
impl DeploymentChildren {
    fn new() -> Self {
        Self {
            children: Vec::new(),
        }
    }
    fn push(&mut self, child: Child) {
        self.children.push(DeploymentChild {
            child: Some(Box::new(child)),
            output_paths: None,
        });
    }
    fn push_with_output_files(&mut self, child: Child, stdout: PathBuf, stderr: PathBuf) {
        self.children.push(DeploymentChild {
            child: Some(Box::new(child)),
            output_paths: Some((stdout, stderr)),
        });
    }
    fn live_child_count(&self) -> usize {
        self.children
            .iter()
            .filter(|child| child.child.is_some())
            .count()
    }

    async fn wait_until(&mut self, deadline: Instant) -> Result<Vec<(usize, Output)>, String> {
        let mut outputs = Vec::with_capacity(self.children.len());
        while self.live_child_count() != 0 {
            for index in 0..self.children.len() {
                let exited = match self.children[index].child.as_mut() {
                    Some(child) => child
                        .try_wait()
                        .map_err(|error| error.to_string())?
                        .is_some(),
                    None => false,
                };
                if exited {
                    let status = self.children[index]
                        .child
                        .as_mut()
                        .expect("exited child remains owned")
                        .wait()
                        .map_err(|error| error.to_string())?;
                    let output = self.collect_output(index, status)?;
                    self.children[index].child.take();
                    outputs.push((index, output));
                }
            }
            if self.live_child_count() == 0 {
                break;
            }
            if Instant::now() >= deadline {
                let diagnostics = self.all_child_diagnostics();
                let cleanup = self.kill_and_reap().err();
                return Err(format!(
                    "deployment child deadline elapsed:\n{diagnostics}{}",
                    cleanup.map_or_else(String::new, |error| format!("\ncleanup: {error}"))
                ));
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Ok(outputs)
    }

    async fn wait_indices_until(
        &mut self,
        indices: &[usize],
        deadline: Instant,
    ) -> Result<Vec<(usize, Output)>, String> {
        let mut outputs = Vec::with_capacity(indices.len());
        while outputs.len() != indices.len() {
            for &index in indices {
                if outputs.iter().any(|(finished, _)| *finished == index) {
                    continue;
                }
                let exited = match self.children[index].child.as_mut() {
                    Some(child) => child
                        .try_wait()
                        .map_err(|error| error.to_string())?
                        .is_some(),
                    None => false,
                };
                if exited {
                    let status = self.children[index]
                        .child
                        .as_mut()
                        .expect("exited child remains owned")
                        .wait()
                        .map_err(|error| error.to_string())?;
                    let output = self.collect_output(index, status)?;
                    self.children[index].child.take();
                    outputs.push((index, output));
                }
            }
            if outputs.len() == indices.len() {
                break;
            }
            if Instant::now() >= deadline {
                let diagnostics = self.all_child_diagnostics();
                let cleanup = self.kill_and_reap().err();
                return Err(format!(
                    "deployment child deadline elapsed:\n{diagnostics}{}",
                    cleanup.map_or_else(String::new, |error| format!("\ncleanup: {error}"))
                ));
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Ok(outputs)
    }

    fn kill_and_reap(&mut self) -> Result<(), String> {
        let mut errors = Vec::new();
        for (index, entry) in self.children.iter_mut().enumerate() {
            let Some(child) = entry.child.as_mut() else {
                continue;
            };
            if let Err(error) = child.kill()
                && error.kind() != std::io::ErrorKind::InvalidInput
            {
                errors.push(format!("kill child {index}: {error}"));
            }
            match child.wait() {
                Ok(_) => {
                    entry.child.take();
                }
                Err(error) => errors.push(format!("wait child {index}: {error}")),
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("; "))
        }
    }

    fn collect_output(
        &self,
        index: usize,
        status: std::process::ExitStatus,
    ) -> Result<Output, String> {
        let Some((stdout, stderr)) = self.children[index].output_paths.as_ref() else {
            return Ok(Output {
                status,
                stdout: Vec::new(),
                stderr: Vec::new(),
            });
        };
        Ok(Output {
            status,
            stdout: fs::read(stdout).map_err(|error| error.to_string())?,
            stderr: fs::read(stderr).map_err(|error| error.to_string())?,
        })
    }

    fn all_child_diagnostics(&mut self) -> String {
        let mut diagnostics = Vec::with_capacity(self.children.len());
        for (index, entry) in self.children.iter_mut().enumerate() {
            let state = match entry.child.as_mut() {
                Some(child) => match child.try_wait() {
                    Ok(Some(status)) => format!("exited with {status}"),
                    Ok(None) => format!("live pid {}", child.id()),
                    Err(error) => format!("try_wait failed: {error}"),
                },
                None => "already reaped".to_owned(),
            };
            let (stdout, stderr) = entry
                .output_paths
                .as_ref()
                .map(|(stdout, stderr)| {
                    (
                        String::from_utf8_lossy(&fs::read(stdout).unwrap_or_default()).into_owned(),
                        String::from_utf8_lossy(&fs::read(stderr).unwrap_or_default()).into_owned(),
                    )
                })
                .unwrap_or_default();
            diagnostics.push(format!(
                "child {index} {state}:\nstdout:\n{stdout}\nstderr:\n{stderr}"
            ));
        }
        diagnostics.join("\n")
    }
}
impl Drop for DeploymentChildren {
    fn drop(&mut self) {
        let _ = self.kill_and_reap();
    }
}

#[tokio::test]
#[cfg(unix)]
async fn deployment_children_deadline_kills_and_reaps() {
    // This control owns no listener. A drop-and-rebind assertion cannot prove
    // child cleanup and races unrelated tests allocating ephemeral ports.
    let mut children = DeploymentChildren::new();
    children.push(
        Command::new("/bin/sh")
            // Parent-controlled lifetime: scheduler delay must never let the
            // child exit naturally before the 25ms deadline and reap path run.
            .args(["-c", "exec sleep 3600"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn deliberately non-terminating child"),
    );
    let deadline = Instant::now() + Duration::from_millis(25);
    assert!(
        children.wait_until(deadline).await.is_err(),
        "the outer deadline must interrupt child waiting"
    );
    assert_eq!(
        children.live_child_count(),
        0,
        "deadline must reap every child"
    );
}

#[cfg(unix)]
#[test]
fn cleanup_failure_retains_child_bookkeeping() {
    struct FailingWaitProcess {
        kills: Arc<AtomicUsize>,
        waits: Arc<AtomicUsize>,
    }

    impl ProcessOps for FailingWaitProcess {
        fn id(&self) -> u32 {
            0
        }

        fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
            Ok(None)
        }

        fn kill(&mut self) -> std::io::Result<()> {
            self.kills.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn wait(&mut self) -> std::io::Result<std::process::ExitStatus> {
            self.waits.fetch_add(1, Ordering::SeqCst);
            Err(std::io::Error::other("injected wait failure"))
        }
    }

    let kills = Arc::new(AtomicUsize::new(0));
    let waits = Arc::new(AtomicUsize::new(0));
    let mut children = DeploymentChildren::new();
    children.children.push(DeploymentChild {
        child: Some(Box::new(FailingWaitProcess {
            kills: Arc::clone(&kills),
            waits: Arc::clone(&waits),
        })),
        output_paths: None,
    });
    assert!(
        children.kill_and_reap().is_err(),
        "cleanup must report a child it could not reap"
    );
    assert_eq!(
        children.live_child_count(),
        1,
        "failed cleanup must retain child bookkeeping"
    );
    assert_eq!(kills.load(Ordering::SeqCst), 1);
    assert_eq!(waits.load(Ordering::SeqCst), 1);
}
fn write_private(path: &Path, bytes: &[u8]) {
    fs::write(path, bytes).expect("write private binary material");
    #[cfg(unix)]
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
        .expect("restrict private binary material");
}
/// The controller's private handoff for the fixture run: the only holder of
/// the artifact TLS key outside the identity itself.
fn fixture_controller_material() -> PrivateBootstrapMaterial {
    PrivateBootstrapMaterial::new(
        FIXTURE_RUN_ID,
        TrustMode::Token,
        RunToken::parse(FIXTURE_TOKEN_HEX).expect("fixture token"),
        LocalSecretSlots::default(),
    )
    .expect("controller material")
    .with_artifact_identity(fixture_artifact_identity())
    .expect("artifact identity")
}

fn provision_binary_security(
    root: &Path,
    has_wrong_worker_psk: bool,
    worker_group_count: u8,
) -> (PathBuf, Vec<PathBuf>) {
    let identity = fixture_artifact_identity();
    let controller = fixture_controller_material();
    // Workers keep the public pin and never receive the controller TLS key. A
    // worker holding a different PSK for the same run id must fail admission.
    let worker = if has_wrong_worker_psk {
        PrivateBootstrapMaterial::new(
            FIXTURE_RUN_ID,
            TrustMode::Token,
            RunToken::parse(FIXTURE_WRONG_TOKEN_HEX).expect("fixture wrong token"),
            LocalSecretSlots::default(),
        )
        .expect("wrong worker material")
        .with_artifact_identity(identity)
        .expect("worker artifact pin")
        .for_worker(LocalSecretSlots::default())
        .expect("worker artifact pin without the controller key")
    } else {
        controller
            .for_worker(LocalSecretSlots::default())
            .expect("worker material")
    };
    let controller_path = root.join("controller.bootstrap");
    write_private(
        &controller_path,
        &controller
            .encode_private()
            .expect("encode controller material"),
    );
    let worker_bytes = worker.encode_private().expect("encode worker material");
    let role_paths = (0..worker_group_count)
        .map(|id| {
            let path = root.join(format!("worker-group-{id}.bootstrap"));
            write_private(&path, &worker_bytes);
            path
        })
        .collect();
    (controller_path, role_paths)
}
pub(super) struct CrossHostDistributedFixture {
    pub(super) harness: AIPerfHarness,
    pub(super) worker_group_count: u8,
    pub(super) temporary: tempfile::TempDir,
    controller_listener: Option<TcpListener>,
    artifact_listener: Option<TcpListener>,
    scratch_gate_reader: Option<File>,
    scratch_gate_writer: Option<File>,
    controller_addr: SocketAddr,
    artifact_addr: SocketAddr,
    configure_controller_artifact_addr: bool,
    worker_artifact_addr: bool,
    use_prebound_artifact_listener: bool,
    controller_cwd: PathBuf,
    worker_group_cwds: Vec<PathBuf>,
    start_marker: PathBuf,
    children: DeploymentChildren,
}
impl CrossHostDistributedFixture {
    pub(super) async fn new() -> Self {
        Self::new_with_loopback("127.0.0.1:0").await
    }

    async fn new_with_loopback(bind: &str) -> Self {
        let harness = AIPerfHarness::new().await;
        let temporary = tempfile::tempdir().expect("fixture root");
        let controller_listener = TcpListener::bind(bind).expect("bind controller listener");
        let artifact_listener = TcpListener::bind(bind).expect("bind artifact listener");
        let controller_addr = controller_listener
            .local_addr()
            .expect("controller address");
        let artifact_addr = artifact_listener.local_addr().expect("artifact address");
        let controller_cwd = temporary.path().join("controller-cwd");
        let start_marker = temporary.path().join("controller-start.events");
        fs::create_dir_all(controller_cwd.join("tmp")).expect("create controller cwd");
        let worker_group_cwds = (0..2)
            .map(|id| {
                let cwd = temporary.path().join(format!("worker-group-{id}-cwd"));
                fs::create_dir_all(cwd.join("tmp")).expect("create worker group cwd");
                cwd
            })
            .collect();
        let fds = cloexec_pipe().expect("create scratch hold pipe");
        // SAFETY: `cloexec_pipe` returned two live descriptors; this fixture owns
        // each endpoint until it transfers the reader and closes the writer.
        let scratch_gate_reader = Some(unsafe { File::from_raw_fd(fds[0]) });
        let scratch_gate_writer = Some(unsafe { File::from_raw_fd(fds[1]) });
        Self {
            harness,
            worker_group_count: 2,
            temporary,
            controller_listener: Some(controller_listener),
            artifact_listener: Some(artifact_listener),
            scratch_gate_reader,
            scratch_gate_writer,
            controller_addr,
            artifact_addr,
            configure_controller_artifact_addr: true,
            worker_artifact_addr: true,
            use_prebound_artifact_listener: true,
            controller_cwd,
            worker_group_cwds,
            start_marker,
            children: DeploymentChildren::new(),
        }
    }
    fn spawn_controller(&mut self) {
        self.spawn_controller_with_roles(false);
    }
    fn spawn_controller_with_roles(&mut self, has_wrong_worker_psk: bool) {
        self.spawn_controller_with_roles_and_env(has_wrong_worker_psk, &[]);
    }
    fn spawn_controller_with_roles_and_env(
        &mut self,
        has_wrong_worker_psk: bool,
        extra_env: &[(&str, &str)],
    ) {
        let source = write_codex_session_set(self.temporary.path());
        let config = config(&self.harness.mock.url, &source, self.temporary.path(), 2);
        self.spawn_controller_with_config(has_wrong_worker_psk, extra_env, &config);
    }
    // Tokenizer loading is unrelated to registration, listener security, and cleanup;
    // use an existing local snapshot to keep it out of these fixture deadlines.
    fn spawn_startup_controller_with_env(&mut self, extra_env: &[(&str, &str)]) {
        let source = write_codex_session_set(self.temporary.path());
        let mut config: Value = serde_yaml::from_str(&config(
            &self.harness.mock.url,
            &source,
            self.temporary.path(),
            2,
        ))
        .expect("parse startup fixture config");
        config["benchmark"]["tokenizer"] = json!({
            "name": Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures/random_range_tokenizer_zero_special"),
            "revision": "main",
            "trust_remote_code": false,
            "apply_chat_template": false,
        });
        self.spawn_controller_with_config(
            false,
            extra_env,
            &serde_yaml::to_string(&config).expect("encode startup fixture config"),
        );
    }

    pub(super) fn spawn_controller_with_config(
        &mut self,
        has_wrong_worker_psk: bool,
        extra_env: &[(&str, &str)],
        config: &str,
    ) {
        let config_path = self.temporary.path().join("deployment.yaml");
        fs::write(&config_path, config).expect("write deployment config");
        let (controller_file, role_files) = provision_binary_security(
            self.temporary.path(),
            has_wrong_worker_psk,
            self.worker_group_count,
        );
        fs::write(
            self.temporary.path().join("roles"),
            role_files
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("record roles");
        let mut command = Command::new(exec_binary());
        let (stdout, stderr) = child_output_paths(self.temporary.path(), "controller");
        command
            .args(["profile", "--config"])
            .arg(config_path)
            .args(["--artifact-dir"])
            .arg(self.temporary.path().join("artifacts"))
            .env("AIPERF_DISTRIBUTED_LAUNCHER", "k8s")
            .env(
                "AIPERF_DISTRIBUTED_CONTROLLER_ADDR",
                format!("tcp://{}", self.controller_addr),
            )
            .env(CONTROLLER_PRIVATE_BOOTSTRAP_FILE_ENV, controller_file)
            .env("AIPERF_CONTROLLER_LISTENER_FD", "3")
            .env(
                "AIPERF_CONTROLLER_SCRATCH_HOLD_FD",
                SCRATCH_HOLD_FD.to_string(),
            )
            .env(
                "AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS",
                CROSS_HOST_REGISTER_TIMEOUT_SECS,
            )
            .env("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1")
            .env("AIPERF_E2E_CONTROLLER_START_MARKER", &self.start_marker)
            .env("AIPERF_LOG", "aiperf=trace")
            .env("TMPDIR", "tmp")
            .current_dir(&self.controller_cwd)
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1");
        if self.use_prebound_artifact_listener {
            command.env("AIPERF_CONTROLLER_ARTIFACT_LISTENER_FD", "4");
        }
        if self.configure_controller_artifact_addr {
            command.env(
                "AIPERF_DISTRIBUTED_ARTIFACT_ADDR",
                self.artifact_addr.to_string(),
            );
        }
        for (key, value) in extra_env {
            command.env(key, value);
        }
        command
            .stdout(Stdio::from(
                File::create(&stdout).expect("create controller stdout"),
            ))
            .stderr(Stdio::from(
                File::create(&stderr).expect("create controller stderr"),
            ));
        let mut descriptors = vec![
            (
                self.controller_listener.as_ref().unwrap().as_raw_fd(),
                CONTROLLER_LISTENER_FD,
            ),
            (
                self.scratch_gate_reader.as_ref().unwrap().as_raw_fd(),
                SCRATCH_HOLD_FD,
            ),
        ];
        if self.use_prebound_artifact_listener {
            descriptors.insert(
                1,
                (
                    self.artifact_listener.as_ref().unwrap().as_raw_fd(),
                    ARTIFACT_LISTENER_FD,
                ),
            );
        }
        let inherited_descriptors = prepare_inherited_descriptor_remap(&mut command, &descriptors)
            .expect("prepare inherited controller descriptors");
        self.children.push_with_output_files(
            command.spawn().expect("spawn controller"),
            stdout,
            stderr,
        );
        drop(inherited_descriptors);
        self.controller_listener.take();
        self.artifact_listener.take();
        self.scratch_gate_reader.take();
    }
    fn spawn_worker_groups(&mut self) {
        for (id, role) in fs::read_to_string(self.temporary.path().join("roles"))
            .expect("read roles")
            .lines()
            .enumerate()
        {
            let mut command = Command::new(exec_binary());
            let (stdout, stderr) =
                child_output_paths(self.temporary.path(), &format!("worker-group-{id}"));
            command
                .arg("worker-group")
                .env("AIPERF_DISTRIBUTED_LAUNCHER", "k8s")
                .env(
                    "AIPERF_DISTRIBUTED_CONTROLLER_ADDR",
                    format!("tcp://{}", self.controller_addr),
                )
                .env("AIPERF_WORKER_GROUP_ID", id.to_string())
                .env(
                    "AIPERF_WORKER_GROUP_COUNT",
                    self.worker_group_count.to_string(),
                )
                .env(PRIVATE_BOOTSTRAP_FILE_ENV, role)
                .env(
                    "AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS",
                    CROSS_HOST_REGISTER_TIMEOUT_SECS,
                )
                .env("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1")
                .env("AIPERF_LOG", "aiperf=trace")
                .env("TMPDIR", "tmp")
                .current_dir(&self.worker_group_cwds[id])
                .env("HF_HUB_OFFLINE", "1")
                .env("TRANSFORMERS_OFFLINE", "1")
                .stdout(Stdio::from(
                    File::create(&stdout).expect("create worker group stdout"),
                ))
                .stderr(Stdio::from(
                    File::create(&stderr).expect("create worker group stderr"),
                ));
            if self.worker_artifact_addr {
                command.env(
                    "AIPERF_DISTRIBUTED_ARTIFACT_ADDR",
                    self.artifact_addr.to_string(),
                );
            }
            self.children.push_with_output_files(
                command.spawn().expect("spawn worker group"),
                stdout,
                stderr,
            );
        }
    }
    fn spawn_one_worker_group(&mut self, id: usize, role: &Path) {
        self.spawn_one_worker_group_with_env(id, role, &[]);
    }
    pub(super) fn spawn_one_worker_group_with_env(
        &mut self,
        id: usize,
        role: &Path,
        extra_env: &[(&str, &str)],
    ) {
        let mut command = Command::new(exec_binary());
        let (stdout, stderr) = child_output_paths(
            self.temporary.path(),
            &format!(
                "negative-worker-group-{id}-{}",
                self.children.live_child_count()
            ),
        );
        command
            .arg("worker-group")
            .env("AIPERF_DISTRIBUTED_LAUNCHER", "k8s")
            .env(
                "AIPERF_DISTRIBUTED_CONTROLLER_ADDR",
                format!("tcp://{}", self.controller_addr),
            )
            .env("AIPERF_WORKER_GROUP_ID", id.to_string())
            .env(
                "AIPERF_WORKER_GROUP_COUNT",
                self.worker_group_count.to_string(),
            )
            .env(PRIVATE_BOOTSTRAP_FILE_ENV, role)
            .env(
                "AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS",
                CROSS_HOST_REGISTER_TIMEOUT_SECS,
            )
            .env("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1")
            .env("AIPERF_LOG", "aiperf=trace")
            .env("TMPDIR", "tmp")
            .current_dir(&self.worker_group_cwds[id])
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1");
        if self.worker_artifact_addr {
            command.env(
                "AIPERF_DISTRIBUTED_ARTIFACT_ADDR",
                self.artifact_addr.to_string(),
            );
        }
        for (key, value) in extra_env {
            command.env(key, value);
        }
        command
            .stdout(Stdio::from(
                File::create(&stdout).expect("create worker group stdout"),
            ))
            .stderr(Stdio::from(
                File::create(&stderr).expect("create worker group stderr"),
            ));
        self.children.push_with_output_files(
            command.spawn().expect("spawn worker group"),
            stdout,
            stderr,
        );
    }

    async fn wait_for_failure(
        &mut self,
        indices: &[usize],
        deadline: Instant,
    ) -> Vec<(usize, Output)> {
        let outputs = self
            .children
            .wait_indices_until(indices, deadline)
            .await
            .expect("negative worker groups finished before deadline");
        assert!(
            outputs.iter().all(|(_, output)| !output.status.success()),
            "every rejected deployment worker group must terminate unsuccessfully"
        );
        outputs
    }

    async fn release_gate_and_wait_for_controller_failure(&mut self, deadline: Instant) -> Output {
        self.scratch_gate_writer.take();
        let output = self
            .children
            .wait_indices_until(&[0], deadline)
            .await
            .expect("controller negative completion before deadline")
            .pop()
            .expect("controller output")
            .1;
        assert!(
            !output.status.success(),
            "controller unexpectedly accepted negative deployment"
        );
        output
    }

    fn assert_no_controller_connection(&self) {
        let listener = self
            .controller_listener
            .as_ref()
            .expect("fixture still owns listener");
        listener
            .set_nonblocking(true)
            .expect("make probe listener nonblocking");
        let result = listener.accept();
        listener
            .set_nonblocking(false)
            .expect("restore probe listener blocking mode");
        assert!(
            matches!(result, Err(error) if error.kind() == std::io::ErrorKind::WouldBlock),
            "missing role material must fail before the worker group dials Velo"
        );
    }

    fn assert_no_dispatched_records(&self) {
        assert!(
            ArtifactReader {
                dir: self.temporary.path().join("artifacts"),
            }
            .find_file("**/*profile_export_raw.jsonl")
            .is_none(),
            "rejected admission must not materialize profile records"
        );
    }

    async fn wait_for_dataset_transfers(&self, expected: usize, deadline: Instant) {
        while Instant::now() < deadline {
            if fixture_dataset_transfer_count(self.temporary.path()) >= expected {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let (stdout_path, stderr_path) = child_output_paths(self.temporary.path(), "controller");
        let stdout = fs::read_to_string(&stdout_path).unwrap_or_default();
        let stderr = fs::read_to_string(&stderr_path).unwrap_or_default();
        let stdout_tail =
            String::from_utf8_lossy(&stdout.as_bytes()[stdout.len().saturating_sub(6000)..]);
        let stderr_tail =
            String::from_utf8_lossy(&stderr.as_bytes()[stderr.len().saturating_sub(6000)..]);
        panic!(
            "expected {expected} dataset transfers before duplicate registration, observed {}\ncontroller stdout tail:\n{}\ncontroller stderr tail:\n{}",
            fixture_dataset_transfer_count(self.temporary.path()),
            stdout_tail,
            stderr_tail
        );
    }

    /// Poll the controller's captured output for a marker line. The profile
    /// parent's tracing goes to stdout (the bootstrap layer echoes to stderr
    /// only until the oracle's logging handoff), so a post-startup marker can
    /// land in either stream; check both.
    async fn wait_for_controller_output(&self, needle: &str, deadline: Instant) {
        let (stdout_path, stderr_path) = child_output_paths(self.temporary.path(), "controller");
        while Instant::now() < deadline {
            let found = [&stdout_path, &stderr_path].iter().any(|path| {
                fs::read_to_string(path)
                    .map(|contents| contents.contains(needle))
                    .unwrap_or(false)
            });
            if found {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let stdout = fs::read_to_string(&stdout_path).unwrap_or_default();
        let stderr = fs::read_to_string(&stderr_path).unwrap_or_default();
        panic!(
            "expected controller output to contain {needle:?} before the deadline; \
             controller stdout tail:\n{}\ncontroller stderr tail:\n{}",
            &stdout[stdout.len().saturating_sub(4000)..],
            &stderr[stderr.len().saturating_sub(4000)..]
        );
    }

    fn assert_admission_side_effects(&self, expected_dataset_transfers: usize) {
        self.assert_no_dispatched_records();
        assert_eq!(
            mock_chat_request_arrivals(&self.harness.mock.state),
            0,
            "rejected admission must not dispatch an inference request"
        );
        assert!(
            !self.start_marker.exists(),
            "rejected admission must not trigger controller START state"
        );
        for namespace in std::iter::once(&self.controller_cwd).chain(self.worker_group_cwds.iter())
        {
            assert!(
                !has_execution_output(namespace),
                "rejected admission wrote raw/native output in {}",
                namespace.display()
            );
        }
        let dataset_transfers = fixture_dataset_transfer_count(self.temporary.path());
        assert_eq!(
            dataset_transfers, expected_dataset_transfers,
            "only the winning registration may subscribe to the dataset transfer"
        );
    }

    pub(super) async fn wait_for_success(&mut self, require_graph_leaf_facts: bool) -> RunResult {
        self.wait_for_success_within(require_graph_leaf_facts, Duration::from_secs(15))
            .await
    }

    /// [`Self::wait_for_success`] with a caller-chosen (load-scaled) budget,
    /// for workloads whose replay timing alone outlasts the default.
    pub(super) async fn wait_for_success_within(
        &mut self,
        require_graph_leaf_facts: bool,
        budget: Duration,
    ) -> RunResult {
        let deadline = Instant::now() + crate::common::scaled_deadline(budget);
        let worker_groups = self
            .children
            .wait_indices_until(
                &(1..=usize::from(self.worker_group_count)).collect::<Vec<_>>(),
                deadline,
            )
            .await
            .expect("worker groups finished before deadline");
        let worker_group_failures: Vec<_> = worker_groups
            .into_iter()
            .filter_map(|(index, output)| {
                (!output.status.success()).then(|| {
                    format!(
                        "worker group {index} failed:\nstdout:\n{}\nstderr:\n{}",
                        String::from_utf8_lossy(&output.stdout),
                        String::from_utf8_lossy(&output.stderr)
                    )
                })
            })
            .collect();
        let (controller_stdout_path, controller_stderr_path) =
            child_output_paths(self.temporary.path(), "controller");
        let controller_stdout = fs::read_to_string(controller_stdout_path).unwrap_or_default();
        let controller_stderr = fs::read_to_string(controller_stderr_path).unwrap_or_default();
        let stdout_tail = String::from_utf8_lossy(
            &controller_stdout.as_bytes()[controller_stdout.len().saturating_sub(6000)..],
        );
        let stderr_tail = String::from_utf8_lossy(
            &controller_stderr.as_bytes()[controller_stderr.len().saturating_sub(6000)..],
        );
        assert!(
            worker_group_failures.is_empty(),
            "{}\ncontroller stdout tail:\n{}\ncontroller stderr tail:\n{}",
            worker_group_failures.join("\n"),
            stdout_tail,
            stderr_tail
        );
        assert!(
            has_worker_group_local_native_report(&self.controller_cwd),
            "worker group reports must remain present while the inherited scratch gate is open"
        );
        let leaf_widths = prepared_graph_leaf_widths(&self.controller_cwd);
        self.scratch_gate_writer.take();
        let output = self
            .children
            .wait_indices_until(&[0], deadline)
            .await
            .expect("controller finished after scratch gate release")
            .pop()
            .expect("controller output")
            .1;
        assert!(
            output.status.success(),
            "controller failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            fs::read_to_string(&self.start_marker)
                .expect("read controller START marker")
                .lines()
                .filter(|line| *line == "START")
                .count(),
            1,
            "successful deployment must trigger controller START exactly once"
        );
        if require_graph_leaf_facts || !leaf_widths.is_empty() {
            assert_eq!(
                leaf_widths.len(),
                usize::from(self.worker_group_count),
                "every expected graph worker group must supply its own prepared-width report"
            );
            let raw: Value = serde_json::from_slice(
                &fs::read(self.temporary.path().join("artifacts/aiperf-v2.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(
                raw["run"]["graph"]["worker_count"],
                leaf_widths.iter().sum::<u64>()
            );
            assert_eq!(
                raw["run"]["executed_workers"],
                leaf_widths.iter().sum::<u64>()
            );
        }
        RunResult {
            exit_code: output.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            stdout_bytes: Some(output.stdout),
            stderr_bytes: Some(output.stderr),
            artifacts: ArtifactReader {
                dir: self.temporary.path().join("artifacts"),
            },
        }
    }
}
fn child_output_paths(root: &Path, name: &str) -> (PathBuf, PathBuf) {
    (
        root.join(format!("{name}.stdout")),
        root.join(format!("{name}.stderr")),
    )
}
impl Drop for CrossHostDistributedFixture {
    fn drop(&mut self) {
        self.scratch_gate_writer.take();
        let _ = self.children.kill_and_reap();
    }
}
#[cfg(unix)]
fn prepare_inherited_descriptor_remap(
    command: &mut Command,
    descriptors: &[(i32, i32)],
) -> std::io::Result<Vec<OwnedFd>> {
    let safe_min = descriptors
        .iter()
        .flat_map(|(source, target)| [*source, *target])
        .max()
        .unwrap_or(SCRATCH_HOLD_FD)
        .checked_add(1)
        .ok_or_else(|| std::io::Error::other("inherited descriptor range overflow"))?;
    let mut temporary = Vec::with_capacity(descriptors.len());
    for &(source, target) in descriptors {
        let duplicate = unsafe { libc::fcntl(source, libc::F_DUPFD_CLOEXEC, safe_min) };
        if duplicate < 0 {
            return Err(std::io::Error::last_os_error());
        }
        temporary.push((unsafe { OwnedFd::from_raw_fd(duplicate) }, target));
    }
    let child_descriptors: Vec<_> = temporary
        .iter()
        .map(|(source, target)| (source.as_raw_fd(), *target))
        .collect();
    unsafe {
        command.pre_exec(move || {
            for &(source, target) in &child_descriptors {
                if libc::dup2(source, target) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::fcntl(target, libc::F_SETFD, 0) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            for &(source, _) in &child_descriptors {
                if libc::close(source) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    Ok(temporary.into_iter().map(|(source, _)| source).collect())
}

#[cfg(unix)]
#[test]
fn inherited_descriptor_remap_handles_source_target_collisions() {
    fn pipe_with_byte(byte: u8) -> OwnedFd {
        let fds = cloexec_pipe().expect("create descriptor fixture pipe");
        assert_eq!(
            unsafe { libc::write(fds[1], &byte as *const u8 as *const libc::c_void, 1) },
            1,
            "seed descriptor fixture pipe"
        );
        assert_eq!(
            unsafe { libc::close(fds[1]) },
            0,
            "close descriptor fixture writer"
        );
        unsafe { OwnedFd::from_raw_fd(fds[0]) }
    }

    let first = pipe_with_byte(b'A');
    let second = pipe_with_byte(b'B');
    let first_fd = first.as_raw_fd();
    let second_fd = second.as_raw_fd();
    let mut command = Command::new("/bin/sh");
    command.args([
        "-c",
        &format!("test \"$(cat /dev/fd/{first_fd} /dev/fd/{second_fd})\" = BA"),
    ]);
    let inherited = prepare_inherited_descriptor_remap(
        &mut command,
        &[(first_fd, second_fd), (second_fd, first_fd)],
    )
    .expect("prepare collision-safe remap");
    let output = command.output().expect("spawn collision child");
    drop(inherited);
    assert!(
        output.status.success(),
        "collision-safe descriptor remap must preserve both sources: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
/// One group still enters the real controller when the deployment launcher is
/// selected. This is a same-host process simulation, not genuine multi-host proof.
#[cfg_attr(
    target_os = "macos",
    ignore = "deployment listener/scratch custody fixture requires Linux"
)]
#[tokio::test]
async fn one_group_graph_controller_reports_prepared_width_for_both_terminal_arms() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    // Allocation custody does not depend on a model-sized vocabulary. Use the
    // small local fixture rather than spending the unchanged child deadline on
    // unrelated model-tokenizer preparation before the credit-lifecycle probe.
    let tokenizer =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/random_range_tokenizer_zero_special");
    assert!(tokenizer.join("tokenizer.json").is_file());
    for (folded, groups) in [(false, 1_u8), (true, 1), (false, 2), (true, 2)] {
        let mut fixture = CrossHostDistributedFixture::new().await;
        fixture.worker_group_count = groups;
        // The worker-local floor preserves two prepared lanes even when an
        // autonomous phase's concurrency is sliced across the groups.
        let config = json!({
            "schemaVersion": "2.0", "randomSeed": 7,
            "benchmark": {
                "model": DEFAULT_MODEL,
                "tokenizer": {"name": tokenizer},
                "endpoint": {"type": "chat", "url": fixture.harness.mock.url, "streaming": true, "use_server_token_count": true},
                "dataset": {"type": "file", "format": "dag_jsonl", "records": [
                    {"session_id": "root-a", "turns": [{"messages": [{"role": "user", "content": "first"}], "max_tokens": 1}]},
                    {"session_id": "root-b", "turns": [{"messages": [{"role": "user", "content": "second"}], "max_tokens": 1}]},
                    {"session_id": "unused-c", "turns": [{"messages": [{"role": "user", "content": "third"}], "max_tokens": 1}]},
                    {"session_id": "unused-d", "turns": [{"messages": [{"role": "user", "content": "fourth"}], "max_tokens": 1}]}
                ]},
                "phases": {"type": "concurrency", "sessions": 2, "concurrency": 2},
                "artifacts": {"records": ["jsonl"], "raw": true}
            },
            "runtime": {"workers": u32::from(groups) * 2, "workers_min": 2, "worker_groups": groups, "ui": "none"}
        }).to_string();
        fixture.spawn_controller_with_config(
            false,
            &[("AIPERF_RUNTIME_EXACT_FOLD", if folded { "1" } else { "0" })],
            &config,
        );
        let roles = fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
        for (id, role) in roles.lines().enumerate() {
            fixture.spawn_one_worker_group_with_env(
                id,
                Path::new(role),
                &[("AIPERF_RUNTIME_EXACT_FOLD", if folded { "1" } else { "0" })],
            );
        }
        let result = fixture.wait_for_success(true).await;
        assert!(
            result
                .artifacts
                .find_file("**/distributed-heartbeat.json")
                .is_some()
        );
        let raw = result.artifacts.native_json();
        assert_eq!(raw["run"]["graph"]["input_format"], "dag_jsonl");
        assert_eq!(raw["run"]["graph"]["root_count"], 4);
        assert_eq!(raw["run"]["graph"]["node_count"], 4);
        assert_eq!(raw["run"]["graph"]["phase_count"], 1);
        assert_eq!(raw["run"]["graph"]["worker_count"], u64::from(groups) * 2);
        assert_eq!(raw["run"]["executed_workers"], u64::from(groups) * 2);
        assert!(raw["run"].get("graph_facts_omission").is_none());
        assert_eq!(result.artifacts.raw_records().len(), 2);
        assert_private_material_absent(&result);
    }
}

#[tokio::test]
async fn test_cross_host_distributed_security_uses_dynamic_listeners_and_cleans_up() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    if cfg!(target_os = "macos") {
        return;
    }
    {
        let mut fixture = CrossHostDistributedFixture::new().await;
        assert_ne!(fixture.controller_addr.port(), 9500);
        assert_ne!(fixture.artifact_addr.port(), 9600);
        fixture.spawn_startup_controller_with_env(&[]);
        fixture.spawn_worker_groups();
        let result = fixture.wait_for_success(false).await;
        assert_eq!(result.artifacts.raw_records().len(), SESSIONS as usize);
        assert!(!dataset_serve_observables(&result).is_empty());
        assert_private_material_absent(&result);
        assert_fixture_private_material_absent(fixture.temporary.path());
        assert!(
            !has_worker_group_local_native_report(&fixture.controller_cwd),
            "controller scratch must be released after the gate writer closes"
        );
        assert_eq!(fixture.children.live_child_count(), 0);
        assert!(TcpListener::bind(fixture.controller_addr).is_ok());
        assert!(TcpListener::bind(fixture.artifact_addr).is_ok());
    }
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn cross_host_http_generation_keeps_shared_worker_sources() {
    shared_worker_source_shipping("http").await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn cross_host_velo_generation_keeps_shared_worker_sources() {
    shared_worker_source_shipping("velo").await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn cross_host_pull_generation_keeps_shared_worker_sources() {
    shared_worker_source_shipping("rendezvous-pull").await;
}

// The inherited listener/scratch gate is a Linux production-role proof. Unlike
// forced LOCAL shipping, these actors advertise remote launch semantics while
// retaining the admitted absolute source paths on the controller-visible FS.
#[cfg(target_os = "linux")]
async fn shared_worker_source_shipping(mode: &str) {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    let config = ordinary_synthetic_config(&fixture.harness.mock.url);
    fixture.spawn_controller_with_config(false, &[("AIPERF_ARTIFACT_TRANSPORT", mode)], &config);
    let roles = fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
    for (id, role) in roles.lines().enumerate() {
        fixture.spawn_one_worker_group_with_env(
            id,
            Path::new(role),
            &[("AIPERF_ARTIFACT_TRANSPORT", mode)],
        );
    }
    // wait_for_success checks native source reports still exist after worker
    // exit but before releasing the controller's scratch-cleanup gate.
    let result = fixture.wait_for_success(false).await;
    let log = fs::read_to_string(result.artifacts.find_file("**/aiperf.log").unwrap()).unwrap();
    let observable = match mode {
        "http" => "received artifact upload over HTTP",
        "velo" => "received artifact stream over velo",
        "rendezvous-pull" => "received artifact pull over velo",
        _ => panic!("unsupported fixture transport {mode}"),
    };
    for id in 0..fixture.worker_group_count {
        assert!(
            log.lines()
                .any(|line| line.contains(observable)
                    && line.contains(&format!("worker_group_id={id}"))),
            "{mode}: group {id} must use its selected artifact plane"
        );
    }
    for other in [
        "received artifact upload over HTTP",
        "received artifact stream over velo",
        "received artifact pull over velo",
    ] {
        if other != observable {
            assert!(
                !log.contains(other),
                "{mode}: unexpected artifact fallback: {other}"
            );
        }
    }
    assert!(
        !log.contains("artifact DONE could not publish its generation"),
        "{mode}: publication must not hide a conflict"
    );
    assert_eq!(
        result.artifacts.raw_records().len(),
        SESSIONS as usize,
        "{mode}"
    );
    assert_eq!(
        mock_chat_request_arrivals(&fixture.harness.mock.state),
        u64::from(SESSIONS),
        "{mode}"
    );
    assert!(
        result
            .artifacts
            .dir
            .join(".aiperf_results_ready.json")
            .is_file(),
        "{mode}"
    );
    assert_private_material_absent(&result);
    assert_fixture_private_material_absent(fixture.temporary.path());
    assert!(
        !has_worker_group_local_native_report(&fixture.controller_cwd),
        "{mode}: scratch must be removed after gate release"
    );
    assert_eq!(fixture.children.live_child_count(), 0, "{mode}");
    assert!(TcpListener::bind(fixture.controller_addr).is_ok(), "{mode}");
    assert!(TcpListener::bind(fixture.artifact_addr).is_ok(), "{mode}");
}

#[tokio::test]
async fn cross_host_controller_checkpoint_grows_before_ready() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    if cfg!(target_os = "macos") {
        return;
    }
    let mut fixture = CrossHostDistributedFixture::new().await;
    let config = json!({
        "schemaVersion": "2.0", "randomSeed": 7,
        "benchmark": {
            "model": DEFAULT_MODEL,
            "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "endpoint": {"type": "chat", "url": fixture.harness.mock.url},
            "dataset": {"type": "synthetic", "entries": 100, "prompts": {"isl": 8, "osl": 1}},
            "phases": {"type": "concurrency", "requests": 100000, "duration": 5.0, "concurrency": 2}
        },
        "runtime": {"workers": 2, "worker_groups": 2, "ui": "none"}
    })
    .to_string();
    fixture.spawn_controller_with_config(
        false,
        &[("AIPERF_RECORD_CHECKPOINT_INTERVAL", "0.01")],
        &config,
    );
    let checkpoint = fixture
        .temporary
        .path()
        .join("artifacts/checkpoints/profile_export_partial.json");
    let ready = fixture
        .temporary
        .path()
        .join("artifacts/.aiperf_results_ready.json");
    fixture.spawn_worker_groups();
    let deadline = Instant::now() + crate::common::scaled_deadline(Duration::from_secs(15));
    let mut first_total = None;
    let mut grown_total = None;
    while Instant::now() < deadline && grown_total.is_none() {
        // Atomic replacement makes every completed read a valid generation.
        if let Ok(bytes) = fs::read(&checkpoint)
            && let Ok(snapshot) = serde_json::from_slice::<Value>(&bytes)
            && let Some(total) = snapshot["total_records"].as_u64()
        {
            assert!(
                !ready.exists(),
                "checkpoint growth must be observable before readiness"
            );
            match first_total {
                None => first_total = Some(total),
                Some(first) if total > first => grown_total = Some(total),
                _ => {}
            }
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let first_total = first_total.expect("initial native checkpoint before readiness");
    let grown_total = grown_total.expect("a larger native checkpoint before readiness");
    assert!(grown_total > first_total);
    let result = fixture.wait_for_success(false).await;
    let final_snapshot: Value =
        serde_json::from_slice(&fs::read(&checkpoint).expect("checkpoint remains after readiness"))
            .expect("final native checkpoint JSON");
    assert!(final_snapshot["partial"] == true);
    assert_eq!(final_snapshot["phases"][0]["phase"], "profiling");
    assert!(
        final_snapshot["total_records"]
            .as_u64()
            .is_some_and(|total| total >= grown_total)
    );
    assert!(
        result
            .artifacts
            .dir
            .join(".aiperf_results_ready.json")
            .is_file()
    );
}

#[tokio::test]
async fn cross_host_controller_checkpoint_interval_zero_disables_production() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    if cfg!(target_os = "macos") {
        return;
    }
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture
        .spawn_controller_with_roles_and_env(false, &[("AIPERF_RECORD_CHECKPOINT_INTERVAL", "0")]);
    fixture.spawn_worker_groups();
    fixture.wait_for_success(false).await;
    assert!(
        !fixture
            .temporary
            .path()
            .join("artifacts/checkpoints/profile_export_partial.json")
            .exists()
    );
}

#[tokio::test]
async fn ipv6_loopback_worker_only_source_authority_merges_local_raw_records() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new_with_loopback("[::1]:0").await;
    fixture.configure_controller_artifact_addr = false;
    fixture.worker_artifact_addr = false;
    fixture.use_prebound_artifact_listener = false;
    let registration_env = [
        ("AIPERF_DISTRIBUTED_HTTP_ARTIFACT_SHIPPING", "0"),
        ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "0"),
    ];
    fixture.spawn_startup_controller_with_env(&registration_env);
    let roles =
        fs::read_to_string(fixture.temporary.path().join("roles")).expect("read provisioned roles");
    for (id, role) in roles.lines().enumerate() {
        fixture.spawn_one_worker_group_with_env(id, Path::new(role), &registration_env);
    }

    let result = fixture.wait_for_success(false).await;
    assert_eq!(result.artifacts.raw_records().len(), SESSIONS as usize);
    assert!(!dataset_serve_observables(&result).is_empty());
    assert_eq!(fixture.children.live_child_count(), 0);
}

#[tokio::test]
async fn ipv4_loopback_derived_source_authority_merges_local_raw_records() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.configure_controller_artifact_addr = false;
    fixture.worker_artifact_addr = false;
    fixture.use_prebound_artifact_listener = false;
    let registration_env = [
        ("AIPERF_DISTRIBUTED_HTTP_ARTIFACT_SHIPPING", "0"),
        ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "0"),
    ];
    fixture.spawn_startup_controller_with_env(&registration_env);
    let roles =
        fs::read_to_string(fixture.temporary.path().join("roles")).expect("read provisioned roles");
    for (id, role) in roles.lines().enumerate() {
        fixture.spawn_one_worker_group_with_env(id, Path::new(role), &registration_env);
    }

    let result = fixture.wait_for_success(false).await;
    assert_eq!(result.artifacts.raw_records().len(), SESSIONS as usize);
    assert!(!dataset_serve_observables(&result).is_empty());
    assert_eq!(fixture.children.live_child_count(), 0);
}

/// Preserve the worker's own terminal diagnostic when SIGTERM interrupts a
/// real no-child deployment. This is a local diagnosis control, not proof that
/// Kubernetes replacement recovers or that an interrupted artifact is complete.
#[tokio::test]
async fn remote_worker_sigterm_retains_process_terminal_diagnostic() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.worker_group_count = 1;
    let mut config: Value =
        serde_yaml::from_str(&ordinary_synthetic_config(&fixture.harness.mock.url)).unwrap();
    config["benchmark"]["phases"] =
        json!({"type": "concurrency", "duration": 120.0, "concurrency": 3});
    config["benchmark"]["runtime"] = json!({"worker_groups": 1, "ui": "none"});
    fixture.spawn_controller_with_config(false, &[], &config.to_string());
    let roles = fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
    fixture.spawn_one_worker_group_with_env(
        0,
        Path::new(roles.lines().next().unwrap()),
        &[("AIPERF_E2E_FAULTS", "1")],
    );

    let deadline = Instant::now() + common::scaled_deadline(Duration::from_secs(30));
    while mock_chat_request_arrivals(&fixture.harness.mock.state) < 100 {
        assert!(
            Instant::now() < deadline,
            "worker did not reach live profiling: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let worker_pid = fixture.children.children[1].child.as_ref().unwrap().id();
    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(worker_pid as i32),
        nix::sys::signal::Signal::SIGTERM,
    )
    .expect("SIGTERM the externally owned worker");
    let worker = fixture
        .children
        .wait_indices_until(&[1], deadline)
        .await
        .expect("worker exits after SIGTERM")
        .pop()
        .unwrap()
        .1;
    let stderr = String::from_utf8_lossy(&worker.stderr);
    let diagnostic = aiperf_core::model::exchange::redact::redact_diagnostic(format!(
        "worker status={}\nstdout:\n{}\nstderr:\n{}",
        worker.status,
        String::from_utf8_lossy(&worker.stdout[worker.stdout.len().saturating_sub(32_768)..]),
        String::from_utf8_lossy(&worker.stderr[worker.stderr.len().saturating_sub(32_768)..]),
    ));
    println!("{diagnostic}");
    assert_eq!(worker.status.code(), Some(143), "{diagnostic}");
    assert!(
        stderr.contains("trusted-test worker terminal diagnostic before exit callback"),
        "SIGTERM must retain the engine's terminal diagnostic: {diagnostic}"
    );
    assert!(!stderr.contains("panicked at"), "{diagnostic}");
    fixture
        .children
        .kill_and_reap()
        .expect("reap diagnostic roles");
    assert_eq!(fixture.children.live_child_count(), 0);
}

/// An unaccepted candidate may be replaced, but its advisory checkpoint is not
/// a second measured contribution. This intentionally does not promise lossless
/// recovery of the predecessor's settled-but-unshipped measurements.
#[tokio::test]
async fn remote_sigterm_successor_replaces_only_the_unaccepted_candidate() {
    use std::os::unix::fs::MetadataExt;

    let _fixture_lock = distributed_process_fixture_lock().await;
    let (mut fixture, role, hold) = recovery_fixture_with_active_worker().await;
    let canonical = fixture
        .temporary
        .path()
        .join("artifacts/profile_export.jsonl");
    let checkpoint = fixture
        .temporary
        .path()
        .join("artifacts/checkpoints/profile_export.jsonl");
    let prefix_inode = fs::metadata(&canonical).unwrap().ino();
    signal_deployment_worker(&fixture, 1, nix::sys::signal::Signal::SIGTERM);
    let deadline = Instant::now() + common::scaled_deadline(Duration::from_secs(180));
    let predecessor = fixture
        .children
        .wait_indices_until(&[1], deadline)
        .await
        .unwrap()
        .pop()
        .unwrap()
        .1;
    assert_eq!(predecessor.status.code(), Some(143));
    let prefix = recovery_checkpoint_prefix(&checkpoint);
    // Read the unaccepted candidate's own complete local raw output, not an
    // assumed complete checkpoint projection. Its signal may stop checkpoint
    // transport before any rows land on the controller.
    let predecessor_artifacts = ArtifactReader {
        dir: fixture.controller_cwd.clone(),
    };
    let predecessor_source = predecessor_artifacts
        .find_file("**/profile_export_raw.jsonl")
        .unwrap();
    let predecessor_records = predecessor_artifacts.raw_records();
    assert!(!predecessor_records.is_empty());
    let predecessor_ids: std::collections::BTreeSet<String> = predecessor_records
        .iter()
        .map(|record| {
            record["metadata"]["x_request_id"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    // The predecessor is reaped before disabling its one-shot response hold.
    // Successor traffic cannot be captured by that already-acknowledged barrier.
    hold.release.send_replace(true);
    fixture.spawn_one_worker_group_with_env(0, Path::new(&role), &[("AIPERF_E2E_FAULTS", "1")]);
    fixture.scratch_gate_writer.take();
    for index in [0, 2] {
        let output = fixture
            .children
            .wait_indices_until(&[index], deadline)
            .await
            .expect("replacement and controller finish without a lost finalization obligation")
            .pop()
            .unwrap()
            .1;
        assert!(
            output.status.success(),
            "recovery role {index} failed: {}",
            recovery_output_diagnostic(&output)
        );
    }
    let artifacts = ArtifactReader {
        dir: fixture.temporary.path().join("artifacts"),
    };
    let records = artifacts.raw_records();
    assert!(!records.is_empty(), "successor must execute remaining work");
    let canonical_source = artifacts.find_file("**/profile_export_raw.jsonl").unwrap();
    for record in records
        .iter()
        .filter(|record| {
            predecessor_ids.contains(record["metadata"]["x_request_id"].as_str().unwrap())
        })
        .take(3)
    {
        let previous = predecessor_records
            .iter()
            .find(|previous| {
                previous["metadata"]["x_request_id"] == record["metadata"]["x_request_id"]
            })
            .unwrap();
        eprintln!(
            "recovery population collision predecessor_source={} canonical_source={} predecessor_rows={} canonical_rows={} canonical_metrics={} predecessor_record={} canonical_record={}",
            predecessor_source.display(),
            canonical_source.display(),
            predecessor_records.len(),
            records.len(),
            artifacts.native_json()["metrics"]["request_count"]["series"][0]["stats"]["total"],
            previous,
            record
        );
    }
    assert!(
        records.iter().all(|record| {
            !predecessor_ids.contains(record["metadata"]["x_request_id"].as_str().unwrap())
        }),
        "advisory predecessor rows must not be unioned into the successor population"
    );
    assert_eq!(
        artifacts.native_json()["metrics"]["request_count"]["series"][0]["stats"]["total"].as_f64(),
        Some(records.len() as f64),
        "canonical metrics and raw artifacts select the same sole contribution"
    );
    let retained_prefix = recovery_checkpoint_prefix(&checkpoint);
    assert!(retained_prefix.starts_with(&prefix));
    assert!(records.iter().all(|record| {
        !retained_prefix.contains(record["metadata"]["x_request_id"].as_str().unwrap())
    }));
    if let Ok(metadata) = fs::metadata(&checkpoint) {
        assert_eq!(metadata.ino(), prefix_inode);
    } else {
        assert!(
            prefix.is_empty(),
            "a nonempty recovery prefix must remain available"
        );
    }
    assert_ne!(fs::metadata(&canonical).unwrap().ino(), prefix_inode);
    assert!(artifacts.dir.join(".aiperf_results_ready.json").is_file());
    let controller_log =
        fs::read_to_string(fixture.temporary.path().join("controller.stdout")).unwrap();
    assert!(
        controller_log.contains("reclaimed=3"),
        "the three response-held predecessor credits must be reclaimed"
    );
    assert!(controller_log.contains("issuer closed with a no-more-work certificate"));
    assert!(controller_log.contains("distributed capture assembled"));
    assert!(controller_log.contains("accepted terminal store partition"));
    assert!(controller_log.contains("worker group finalized worker_group_id=0 exit_code=0"));
    assert!(
        mock_chat_request_arrivals(&fixture.harness.mock.state) > 3,
        "successor must make actual HTTP requests after the barrier"
    );
    let recovery = artifacts.read_json_file("distributed-recovery.json");
    assert_eq!(recovery["outcome"], "recovered_degraded");
    assert_eq!(recovery["lossless_restart"], false);
    assert_eq!(recovery["population"], "single_accepted_terminal");
    assert_eq!(recovery["worker_groups"][0]["mode"], "candidate_replaced");
    let exported = artifacts.json();
    assert_eq!(exported["is_complete"], false);
    assert!(
        exported["incomplete_reason"]
            .as_str()
            .unwrap()
            .contains("unaccepted predecessor measurements")
    );
    assert_eq!(
        artifacts.read_json_file("distributed-run.json")["outcome"],
        "partial"
    );
    assert_eq!(fixture.children.live_child_count(), 0);
}

/// An interrupted worker without an admitted successor is still a failure,
/// including when a later operator cancellation would otherwise hide it.
#[tokio::test]
async fn remote_sigterm_without_successor_retains_failure_and_checkpoint_alias() {
    use std::os::unix::fs::MetadataExt;

    let _fixture_lock = distributed_process_fixture_lock().await;
    let (mut fixture, _role, _hold) = recovery_fixture_with_active_worker().await;
    let artifacts = fixture.temporary.path().join("artifacts");
    let checkpoint = artifacts.join("checkpoints/profile_export.jsonl");
    let inode = fs::metadata(artifacts.join("profile_export.jsonl"))
        .unwrap()
        .ino();
    signal_deployment_worker(&fixture, 1, nix::sys::signal::Signal::SIGTERM);
    let deadline = Instant::now() + common::scaled_deadline(Duration::from_secs(30));
    let predecessor = fixture
        .children
        .wait_indices_until(&[1], deadline)
        .await
        .unwrap()
        .pop()
        .unwrap()
        .1;
    assert_eq!(predecessor.status.code(), Some(143));
    let prefix = recovery_checkpoint_prefix(&checkpoint);
    // A completed failure may already have exited; otherwise end the live run
    // through its ordinary cancellation boundary, not a changed timeout.
    if fixture.children.children[0]
        .child
        .as_mut()
        .unwrap()
        .try_wait()
        .unwrap()
        .is_none()
    {
        signal_deployment_worker(&fixture, 0, nix::sys::signal::Signal::SIGINT);
    }
    let controller = fixture
        .release_gate_and_wait_for_controller_failure(deadline)
        .await;
    assert_eq!(
        controller.status.code(),
        Some(1),
        "an unresolved interrupted predecessor cannot become Cancelled: {}",
        recovery_output_diagnostic(&controller)
    );
    assert!(!artifacts.join(".aiperf_results_ready.json").exists());
    assert!(recovery_checkpoint_prefix(&checkpoint).starts_with(&prefix));
    if let Ok(metadata) = fs::metadata(&checkpoint) {
        assert_eq!(metadata.ino(), inode);
    } else {
        assert!(prefix.is_empty());
    }
    assert_eq!(
        fs::metadata(artifacts.join("profile_export.jsonl"))
            .unwrap()
            .ino(),
        inode,
        "failed recovery keeps the live checkpoint alias rather than publishing canonical output"
    );
    assert_eq!(fixture.children.live_child_count(), 0);
}

/// Once a complete contribution is accepted, a successor is only a process-
/// finalization replacement. It must not execute, upload or create another
/// measured population while satisfying that remaining lifecycle obligation.
#[tokio::test]
async fn remote_sealed_successor_finalizes_without_changing_predecessor_population() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.worker_group_count = 1;
    let gate = fixture.temporary.path().join("sealed-recovery-gates");
    fs::create_dir(&gate).unwrap();
    struct ReleaseGates(PathBuf);
    impl Drop for ReleaseGates {
        fn drop(&mut self) {
            let _ = fs::write(self.0.join("release"), b"release");
            let _ = fs::write(self.0.join("controller-release"), b"release");
        }
    }
    let _release = ReleaseGates(gate.clone());
    let gate_text = gate.to_str().unwrap();
    let env = [
        ("AIPERF_E2E_FAULTS", "1"),
        ("AIPERF_E2E_WORKER_TERMINAL_GATE", gate_text),
        // The existing timeout mode only holds this post-collection gate; it
        // does not change the run's timing policy or inject an outcome failure.
        ("AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME", "timeout"),
    ];
    let mut config: Value =
        serde_yaml::from_str(&ordinary_synthetic_config(&fixture.harness.mock.url)).unwrap();
    config["benchmark"]["runtime"] = json!({"worker_groups": 1, "ui": "none"});
    fixture.spawn_controller_with_config(false, &env, &config.to_string());
    let roles = fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
    let role = Path::new(roles.lines().next().unwrap());
    fixture.spawn_one_worker_group_with_env(0, role, &env);
    let deadline = Instant::now() + common::scaled_deadline(Duration::from_secs(30));
    while !gate.join("controller-ready").is_file() || !gate.join("ready-0").is_file() {
        assert!(
            Instant::now() < deadline,
            "complete predecessor contribution was not accepted: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let accepted_source = ArtifactReader {
        dir: fixture.controller_cwd.clone(),
    };
    let accepted_path = accepted_source
        .find_file("**/profile_export_raw.jsonl")
        .unwrap();
    let accepted_bytes = fs::read(&accepted_path).unwrap();
    let accepted = accepted_source.raw_records();
    assert_eq!(accepted.len(), SESSIONS as usize);
    assert_eq!(
        mock_chat_request_arrivals(&fixture.harness.mock.state),
        u64::from(SESSIONS)
    );
    let before_sources = recovery_benchmark_sources(&fixture);
    signal_deployment_worker(&fixture, 1, nix::sys::signal::Signal::SIGKILL);
    fixture
        .children
        .wait_indices_until(&[1], deadline)
        .await
        .expect("predecessor was reaped after its accepted terminal");
    fixture.spawn_one_worker_group_with_env(0, role, &env);
    // Planned quorum redemption is not an ordinary native finalization frame.
    // In particular, no predecessor exit0/writer-closed evidence may be forged.
    while !["controller.stdout", "controller.stderr"]
        .iter()
        .any(|name| {
            fs::read_to_string(fixture.temporary.path().join(name))
                .is_ok_and(|logs| logs.contains("finalization-only recovery redemption committed"))
        })
    {
        assert_eq!(
            mock_chat_request_arrivals(&fixture.harness.mock.state),
            u64::from(SESSIONS),
            "a sealed successor must dispatch no measured requests"
        );
        assert!(
            Instant::now() < deadline,
            "successor did not fulfill finalization-only admission: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        !gate.join("finalized-0").exists(),
        "redemption must not manufacture a raw native finalization"
    );
    assert_eq!(
        recovery_benchmark_sources(&fixture),
        before_sources,
        "finalization-only startup must not create or rewrite benchmark results"
    );
    fs::write(gate.join("release"), b"release").unwrap();
    fs::write(gate.join("controller-release"), b"release").unwrap();
    fixture.scratch_gate_writer.take();
    let outputs = fixture
        .children
        .wait_indices_until(&[0, 2], deadline)
        .await
        .unwrap();
    for (index, output) in outputs {
        assert!(
            output.status.success(),
            "sealed recovery role {index}: {}",
            recovery_output_diagnostic(&output)
        );
    }
    assert!(
        !gate.join("finalized-0").exists(),
        "no ordinary successor exit may masquerade as predecessor closure"
    );
    let artifacts = ArtifactReader {
        dir: fixture.temporary.path().join("artifacts"),
    };
    assert_eq!(artifacts.raw_records(), accepted);
    assert_eq!(
        fs::read(&accepted_path).unwrap(),
        accepted_bytes,
        "unproven predecessor source scratch must remain retained"
    );
    assert_eq!(artifacts.json()["is_complete"], true);
    assert_eq!(
        artifacts.read_json_file("distributed-run.json")["outcome"],
        "completed"
    );
    let recovery = artifacts.read_json_file("distributed-recovery.json");
    assert_eq!(recovery["outcome"], "recovered_degraded");
    assert_eq!(recovery["lossless_restart"], false);
    assert_eq!(recovery["population"], "single_accepted_terminal");
    assert_eq!(recovery["worker_groups"].as_array().unwrap().len(), 1);
    let recovered = &recovery["worker_groups"][0];
    assert_eq!(recovered["worker_group_id"], 0);
    assert_eq!(recovered["mode"], "finalization_only");
    assert!(recovered["predecessor_native_exit_code"].is_null());
    assert_eq!(recovered["predecessor_writer_closed"], false);
    assert_eq!(
        recovered["predecessor_private_export_completion"],
        "unknown"
    );
    assert_eq!(recovered["source_scratch_retained"], true);
    assert_eq!(
        recovery["run_metadata"]["distributed_predecessor_private_export_completion"],
        "unknown"
    );
    assert_eq!(
        artifacts.native_json()["metrics"]["request_count"]["series"][0]["stats"]["total"].as_f64(),
        Some(f64::from(SESSIONS))
    );
    assert_eq!(
        mock_chat_request_arrivals(&fixture.harness.mock.state),
        u64::from(SESSIONS)
    );
    assert!(artifacts.dir.join(".aiperf_results_ready.json").is_file());
    assert_eq!(fixture.children.live_child_count(), 0);
}

/// A final metadata publication error is a cleanup verdict, never permission to
/// delete predecessor sources whose private writer/export completion is unknown.
#[tokio::test]
async fn sealed_recovery_metadata_publication_failure_retains_predecessor_sources() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.worker_group_count = 1;
    let gate = fixture
        .temporary
        .path()
        .join("sealed-recovery-publication-failure");
    fs::create_dir(&gate).unwrap();
    struct ReleaseGates(PathBuf);
    impl Drop for ReleaseGates {
        fn drop(&mut self) {
            let _ = fs::write(self.0.join("release"), b"release");
            let _ = fs::write(self.0.join("controller-release"), b"release");
        }
    }
    let _release = ReleaseGates(gate.clone());
    let gate_text = gate.to_str().unwrap();
    let env = [
        ("AIPERF_E2E_FAULTS", "1"),
        ("AIPERF_E2E_WORKER_TERMINAL_GATE", gate_text),
        ("AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME", "timeout"),
        ("AIPERF_TEST_FAIL_PRIMARY_EXPORTER", "1"),
    ];
    let mut config: Value =
        serde_yaml::from_str(&ordinary_synthetic_config(&fixture.harness.mock.url)).unwrap();
    config["benchmark"]["runtime"] = json!({"worker_groups": 1, "ui": "none"});
    fixture.spawn_controller_with_config(false, &env, &config.to_string());
    let roles = fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
    let role = Path::new(roles.lines().next().unwrap());
    fixture.spawn_one_worker_group_with_env(0, role, &env);
    let deadline = Instant::now() + common::scaled_deadline(Duration::from_secs(30));
    while !gate.join("controller-ready").is_file() || !gate.join("ready-0").is_file() {
        assert!(
            Instant::now() < deadline,
            "complete predecessor contribution was not accepted: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let accepted_source = ArtifactReader {
        dir: fixture.controller_cwd.clone(),
    };
    let accepted_path = accepted_source
        .find_file("**/profile_export_raw.jsonl")
        .unwrap();
    let accepted_bytes = fs::read(&accepted_path).unwrap();
    let artifacts = fixture.temporary.path().join("artifacts");
    let occupied = artifacts.join("distributed-recovery.json");
    fs::write(&occupied, b"occupied-to-refuse-no-replace-publication").unwrap();

    signal_deployment_worker(&fixture, 1, nix::sys::signal::Signal::SIGKILL);
    fixture
        .children
        .wait_indices_until(&[1], deadline)
        .await
        .expect("predecessor was reaped after its accepted terminal");
    fixture.spawn_one_worker_group_with_env(0, role, &env);
    while !["controller.stdout", "controller.stderr"]
        .iter()
        .any(|name| {
            fs::read_to_string(fixture.temporary.path().join(name))
                .is_ok_and(|logs| logs.contains("finalization-only recovery redemption committed"))
        })
    {
        assert!(
            Instant::now() < deadline,
            "successor did not redeem finalization-only admission: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    fs::write(gate.join("release"), b"release").unwrap();
    fs::write(gate.join("controller-release"), b"release").unwrap();
    fixture.scratch_gate_writer.take();
    let outputs = fixture
        .children
        .wait_indices_until(&[0, 2], deadline)
        .await
        .unwrap();
    for (index, output) in outputs {
        if index == 0 {
            assert!(
                !output.status.success(),
                "write-once metadata collision must fail the controller"
            );
        } else {
            assert!(
                output.status.success(),
                "final-only successor itself completed: {}",
                recovery_output_diagnostic(&output)
            );
        }
    }
    assert_eq!(
        fs::read(&accepted_path).unwrap(),
        accepted_bytes,
        "metadata failure must not delete retained predecessor sources"
    );
    assert_eq!(
        fs::read(&occupied).unwrap(),
        b"occupied-to-refuse-no-replace-publication"
    );
    assert!(!artifacts.join(".aiperf_results_ready.json").exists());
    assert_eq!(fixture.children.live_child_count(), 0);
}

/// A successor may arrive only after collection and report/export have finished.
/// Its final-only redemption must still publish truthful settled metadata before
/// readiness without manufacturing native finalization or OTLP closure.
#[tokio::test]
async fn remote_late_sealed_successor_publishes_settled_recovery_before_readiness() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.worker_group_count = 1;
    let gate = fixture.temporary.path().join("late-sealed-recovery-gates");
    fs::create_dir(&gate).unwrap();
    struct ReleaseGates(PathBuf);
    impl Drop for ReleaseGates {
        fn drop(&mut self) {
            let _ = fs::write(self.0.join("release"), b"release");
            let _ = fs::write(self.0.join("controller-release"), b"release");
        }
    }
    let _release = ReleaseGates(gate.clone());
    let gate_text = gate.to_str().unwrap();
    let env = [
        ("AIPERF_E2E_FAULTS", "1"),
        ("AIPERF_E2E_WORKER_TERMINAL_GATE", gate_text),
        ("AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME", "timeout"),
    ];
    let collector_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let collector_addr = collector_listener.local_addr().unwrap();
    let collector = tokio::spawn(async move {
        axum::serve(
            collector_listener,
            axum::Router::new().route(
                "/v1/metrics",
                axum::routing::post(|| async { axum::http::StatusCode::OK }),
            ),
        )
        .await
        .unwrap();
    });
    let mut config: Value =
        serde_yaml::from_str(&ordinary_synthetic_config(&fixture.harness.mock.url)).unwrap();
    config["benchmark"]["runtime"] = json!({"worker_groups": 1, "ui": "none"});
    config["benchmark"]["otel"] = json!({
        "metricsUrl": format!("http://{collector_addr}/v1/metrics"),
        "maxBatchRecords": 1,
    });
    fixture.spawn_controller_with_config(false, &env, &config.to_string());
    let roles = fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
    let role = Path::new(roles.lines().next().unwrap());
    fixture.spawn_one_worker_group_with_env(0, role, &env);
    // The native OTLP drain alone may take 35s after export; this is a
    // watchdog for the complete late journey, not a throughput assertion.
    let deadline = Instant::now() + common::scaled_deadline(Duration::from_secs(90));
    while !gate.join("controller-ready").is_file() || !gate.join("ready-0").is_file() {
        assert!(
            Instant::now() < deadline,
            "complete predecessor contribution was not accepted: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let accepted_source = ArtifactReader {
        dir: fixture.controller_cwd.clone(),
    };
    let accepted_path = accepted_source
        .find_file("**/profile_export_raw.jsonl")
        .unwrap();
    let accepted_bytes = fs::read(&accepted_path).unwrap();
    let accepted = accepted_source.raw_records();
    assert_eq!(accepted.len(), SESSIONS as usize);
    let before_sources = recovery_benchmark_sources(&fixture);
    let artifacts = ArtifactReader {
        dir: fixture.temporary.path().join("artifacts"),
    };
    assert!(!artifacts.dir.join("distributed-recovery.json").exists());

    // Let the controller finish collection/report/export while the predecessor
    // remains held before its native finalization. Recovery does not exist yet.
    fs::write(gate.join("controller-release"), b"release").unwrap();
    while !["controller.stdout", "controller.stderr"]
        .iter()
        .any(|name| {
            fs::read_to_string(fixture.temporary.path().join(name))
                .is_ok_and(|logs| logs.contains("waiting for worker group finalization"))
        })
    {
        assert!(
            Instant::now() < deadline,
            "controller did not reach native finalization wait: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(!artifacts.dir.join(".aiperf_results_ready.json").exists());
    assert!(!artifacts.dir.join("distributed-recovery.json").exists());
    assert!(!gate.join("finalized-0").exists());
    assert!(!gate.join("otlp-drained-0").exists());

    signal_deployment_worker(&fixture, 1, nix::sys::signal::Signal::SIGKILL);
    fixture
        .children
        .wait_indices_until(&[1], deadline)
        .await
        .expect("predecessor was reaped during finalization wait");
    fixture.spawn_one_worker_group_with_env(0, role, &env);
    while !["controller.stdout", "controller.stderr"]
        .iter()
        .any(|name| {
            fs::read_to_string(fixture.temporary.path().join(name))
                .is_ok_and(|logs| logs.contains("finalization-only recovery redemption committed"))
        })
    {
        assert_eq!(
            mock_chat_request_arrivals(&fixture.harness.mock.state),
            u64::from(SESSIONS),
            "a late sealed successor must dispatch no measured requests"
        );
        assert!(
            Instant::now() < deadline,
            "late successor did not redeem finalization-only admission: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(!gate.join("finalized-0").exists());
    assert!(!gate.join("otlp-drained-0").exists());
    assert_eq!(recovery_benchmark_sources(&fixture), before_sources);

    // The settled finalization state must now produce metadata even though the
    // earlier collection-time publication had no recovery to report.
    while !artifacts.dir.join("distributed-recovery.json").is_file() {
        assert!(
            Instant::now() < deadline,
            "late redemption did not republish recovery metadata"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let recovery = artifacts.read_json_file("distributed-recovery.json");
    let recovered = &recovery["worker_groups"][0];
    assert_eq!(recovery["outcome"], "recovered_degraded");
    assert_eq!(recovery["lossless_restart"], false);
    assert_eq!(recovery["population"], "single_accepted_terminal");
    assert_eq!(recovered["mode"], "finalization_only");
    assert!(recovered["predecessor_native_exit_code"].is_null());
    assert_eq!(recovered["predecessor_writer_closed"], false);
    assert_eq!(
        recovered["predecessor_private_export_completion"],
        "unknown"
    );
    assert_eq!(recovered["source_scratch_retained"], true);

    fixture.scratch_gate_writer.take();
    let outputs = fixture
        .children
        .wait_indices_until(&[0, 2], deadline)
        .await
        .unwrap();
    collector.abort();
    for (index, output) in outputs {
        assert!(
            output.status.success(),
            "late sealed recovery role {index}: {}",
            recovery_output_diagnostic(&output)
        );
    }
    assert_eq!(artifacts.raw_records(), accepted);
    assert_eq!(fs::read(&accepted_path).unwrap(), accepted_bytes);
    assert_eq!(artifacts.json()["is_complete"], true);
    assert_eq!(
        artifacts.read_json_file("distributed-run.json")["outcome"],
        "completed"
    );
    assert_eq!(
        mock_chat_request_arrivals(&fixture.harness.mock.state),
        u64::from(SESSIONS)
    );
    assert!(!gate.join("finalized-0").exists());
    assert!(!gate.join("otlp-drained-0").exists());
    assert!(artifacts.dir.join(".aiperf_results_ready.json").is_file());
    assert_eq!(fixture.children.live_child_count(), 0);
}

/// An interruption reported after collection must be re-read after the
/// finalization barrier. A later final-only redemption satisfies quorum only;
/// it cannot turn that interrupted predecessor into a successful recovery.
#[tokio::test]
async fn remote_late_sigterm_before_redemption_fails_without_readiness() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.worker_group_count = 1;
    let gate = fixture.temporary.path().join("late-sigterm-recovery-gates");
    fs::create_dir(&gate).unwrap();
    struct ReleaseGates(PathBuf);
    impl Drop for ReleaseGates {
        fn drop(&mut self) {
            let _ = fs::write(self.0.join("release"), b"release");
            let _ = fs::write(self.0.join("controller-release"), b"release");
        }
    }
    let _release = ReleaseGates(gate.clone());
    let gate_text = gate.to_str().unwrap();
    let env = [
        ("AIPERF_E2E_FAULTS", "1"),
        ("AIPERF_E2E_WORKER_TERMINAL_GATE", gate_text),
        ("AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME", "timeout"),
    ];
    let mut config: Value =
        serde_yaml::from_str(&ordinary_synthetic_config(&fixture.harness.mock.url)).unwrap();
    config["benchmark"]["runtime"] = json!({"worker_groups": 1, "ui": "none"});
    fixture.spawn_controller_with_config(false, &env, &config.to_string());
    let roles = fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
    let role = Path::new(roles.lines().next().unwrap());
    fixture.spawn_one_worker_group_with_env(0, role, &env);
    let deadline = Instant::now() + common::scaled_deadline(Duration::from_secs(60));
    while !gate.join("controller-ready").is_file() || !gate.join("ready-0").is_file() {
        assert!(
            Instant::now() < deadline,
            "complete predecessor contribution was not accepted: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let accepted_source = ArtifactReader {
        dir: fixture.controller_cwd.clone(),
    };
    let accepted_path = accepted_source
        .find_file("**/profile_export_raw.jsonl")
        .unwrap();
    let accepted_bytes = fs::read(&accepted_path).unwrap();
    let accepted = accepted_source.raw_records();
    let artifacts = ArtifactReader {
        dir: fixture.temporary.path().join("artifacts"),
    };

    fs::write(gate.join("controller-release"), b"release").unwrap();
    while !["controller.stdout", "controller.stderr"]
        .iter()
        .any(|name| {
            fs::read_to_string(fixture.temporary.path().join(name)).is_ok_and(|logs| {
                logs.contains("controller finalization interruption snapshot captured")
            })
        })
    {
        assert!(
            Instant::now() < deadline,
            "controller did not capture its finalization entry snapshot: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(!artifacts.dir.join(".aiperf_results_ready.json").exists());

    // The marker follows the entry snapshot, and no signal was sent before it,
    // so that snapshot is empty. Observe signal delivery through the worker's
    // cancellation marker before releasing its terminal gate.
    signal_deployment_worker(&fixture, 1, nix::sys::signal::Signal::SIGTERM);
    while !gate.join("cancelled-0").is_file() {
        assert!(
            Instant::now() < deadline,
            "worker did not observe SIGTERM at its terminal gate: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    fs::write(gate.join("release"), b"release").unwrap();
    let predecessor = fixture
        .children
        .wait_indices_until(&[1], deadline)
        .await
        .expect("SIGTERM predecessor was reaped during finalization wait")
        .pop()
        .unwrap()
        .1;
    assert_eq!(
        predecessor.status.code(),
        Some(143),
        "{}",
        recovery_output_diagnostic(&predecessor)
    );
    // Releasing the terminal gate lets the predecessor publish its legitimate
    // report. Snapshot only after that writer exits, so this comparison isolates
    // the final-only successor rather than rejecting the predecessor's own write.
    let before_sources = recovery_benchmark_sources(&fixture);
    fixture.spawn_one_worker_group_with_env(0, role, &env);
    while !["controller.stdout", "controller.stderr"]
        .iter()
        .any(|name| {
            fs::read_to_string(fixture.temporary.path().join(name))
                .is_ok_and(|logs| logs.contains("finalization-only recovery redemption committed"))
        })
    {
        assert!(
            Instant::now() < deadline,
            "late successor did not redeem finalization-only admission: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(recovery_benchmark_sources(&fixture), before_sources);

    fixture.scratch_gate_writer.take();
    let outputs = fixture
        .children
        .wait_indices_until(&[0, 2], deadline)
        .await
        .unwrap();
    for (index, output) in outputs {
        if index == 0 {
            assert!(
                !output.status.success(),
                "late unresolved SIGTERM must fail the controller: {}",
                recovery_output_diagnostic(&output)
            );
        } else {
            assert!(
                output.status.success(),
                "finalization-only successor must exit without executing: {}",
                recovery_output_diagnostic(&output)
            );
        }
    }
    assert_eq!(artifacts.raw_records(), accepted);
    assert_eq!(fs::read(&accepted_path).unwrap(), accepted_bytes);
    assert!(!artifacts.dir.join(".aiperf_results_ready.json").exists());
    let recovery = artifacts.read_json_file("distributed-recovery.json");
    let recovered = &recovery["worker_groups"][0];
    assert_eq!(recovered["mode"], "finalization_only");
    assert_eq!(recovered["predecessor_native_exit_code"], 143);
    assert_eq!(recovered["predecessor_writer_closed"], true);
    assert_eq!(recovered["source_scratch_retained"], true);
    assert_eq!(fixture.children.live_child_count(), 0);
}

/// Once cancelled collection selects its partial population, a fresh process
/// cannot obtain executable replacement admission and revoke the predecessor's
/// artifact generation while the controller is merging that population.
#[tokio::test]
async fn cancelled_collection_refuses_late_executable_replacement() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.worker_group_count = 1;
    let gate = fixture.temporary.path().join("cancelled-collection-gates");
    fs::create_dir(&gate).unwrap();
    struct ReleaseGates(PathBuf);
    impl Drop for ReleaseGates {
        fn drop(&mut self) {
            let _ = fs::write(self.0.join("release"), b"release");
            let _ = fs::write(self.0.join("controller-release"), b"release");
        }
    }
    let _release = ReleaseGates(gate.clone());
    let gate_text = gate.to_str().unwrap();
    let env = [
        ("AIPERF_E2E_FAULTS", "1"),
        ("AIPERF_E2E_WORKER_TERMINAL_GATE", gate_text),
        ("AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME", "timeout"),
    ];
    let mut config: Value =
        serde_yaml::from_str(&ordinary_synthetic_config(&fixture.harness.mock.url)).unwrap();
    config["benchmark"]["phases"] =
        json!({"type": "concurrency", "duration": 120.0, "concurrency": 3});
    config["benchmark"]["runtime"] = json!({"worker_groups": 1, "ui": "none"});
    fixture.spawn_controller_with_config(false, &env, &config.to_string());
    let roles = fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
    let role = Path::new(roles.lines().next().unwrap());
    fixture.spawn_one_worker_group_with_env(0, role, &env);
    let deadline = Instant::now() + common::scaled_deadline(Duration::from_secs(60));
    while mock_chat_request_arrivals(&fixture.harness.mock.state) < 4 {
        assert!(
            Instant::now() < deadline,
            "worker did not reach live profiling: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    signal_deployment_worker(&fixture, 0, nix::sys::signal::Signal::SIGINT);

    // This trusted gate opens after collection and before merge/commit. The
    // cancelled collection has no issuer certificate or accepted seal.
    while !gate.join("controller-ready").is_file() {
        assert!(
            Instant::now() < deadline,
            "cancelled collection did not reach its pre-merge gate: {}",
            fixture.children.all_child_diagnostics()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let before_sources = recovery_benchmark_sources(&fixture);
    let requests_before_replacement = mock_chat_request_arrivals(&fixture.harness.mock.state);
    fixture.spawn_one_worker_group_with_env(0, role, &env);
    let replacement = fixture
        .children
        .wait_indices_until(&[2], deadline)
        .await
        .expect("late executable replacement was refused")
        .pop()
        .unwrap()
        .1;
    assert!(
        !replacement.status.success(),
        "cancelled collection must refuse fresh executable admission: {}",
        recovery_output_diagnostic(&replacement)
    );
    assert_eq!(recovery_benchmark_sources(&fixture), before_sources);
    assert_eq!(
        mock_chat_request_arrivals(&fixture.harness.mock.state),
        requests_before_replacement,
        "a refused post-collection claimant must not dispatch new work"
    );

    fs::write(gate.join("release"), b"release").unwrap();
    fs::write(gate.join("controller-release"), b"release").unwrap();
    fixture.scratch_gate_writer.take();
    let outputs = fixture
        .children
        .wait_indices_until(&[0, 1], deadline)
        .await
        .unwrap();
    for (index, output) in outputs {
        if index == 0 {
            assert!(
                output.status.success(),
                "cancelled partial population must finish normally: {}",
                recovery_output_diagnostic(&output)
            );
        } else {
            assert_eq!(
                output.status.code(),
                Some(130),
                "predecessor retains ordinary cancellation: {}",
                recovery_output_diagnostic(&output)
            );
        }
    }
    let artifacts = ArtifactReader {
        dir: fixture.temporary.path().join("artifacts"),
    };
    assert!(artifacts.was_cancelled());
    assert!(!artifacts.raw_records().is_empty());
    assert!(artifacts.dir.join(".aiperf_results_ready.json").is_file());
    assert!(!artifacts.dir.join("distributed-recovery.json").exists());
    assert_eq!(fixture.children.live_child_count(), 0);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RecoveryHttpState {
    arrivals: usize,
    completed_responses: usize,
    held_responses: usize,
}

struct RecoveryHttpHold {
    state: tokio::sync::watch::Receiver<RecoveryHttpState>,
    release: tokio::sync::watch::Sender<bool>,
}

fn recovery_mock_with_credit_hold() -> (common::MockServer, RecoveryHttpHold) {
    use axum::{body::Body, extract::Request, middleware::Next, response::IntoResponse};
    let (state, observed) = tokio::sync::watch::channel(RecoveryHttpState::default());
    let (release, released) = tokio::sync::watch::channel(false);
    let config = aiperf_mock_server::MockServerConfig {
        fast: true,
        workers: 8,
        no_tokenizer: true,
        ..Default::default()
    };
    let mock = common::MockServer::start_with_router(config, move |router, _| {
        router.layer(axum::middleware::from_fn(
            move |request: Request, next: Next| {
                let state = state.clone();
                let mut released = released.clone();
                async move {
                    if request.method() != axum::http::Method::POST
                        || !request.uri().path().ends_with("/chat/completions")
                    {
                        return next.run(request).await;
                    }
                    let mut ordinal = 0;
                    state.send_modify(|state| {
                        ordinal = state.arrivals;
                        state.arrivals += 1;
                    });
                    // This one-shot ordinal range belongs only to the predecessor.
                    // All successor traffic bypasses it even before explicit disable.
                    if (3..6).contains(&ordinal) {
                        state.send_modify(|state| state.held_responses += 1);
                        while !*released.borrow_and_update() {
                            if released.changed().await.is_err() {
                                break;
                            }
                        }
                        // The test reaps the predecessor before release. Do not
                        // turn abandoned requests into extra mock inference work.
                        return axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response();
                    }
                    let response = next.run(request).await;
                    if ordinal < 3 {
                        assert!(response.status().is_success());
                        let (parts, body) = response.into_parts();
                        // These fixed four-token fixture responses are tiny. Preserve
                        // every SSE byte and acknowledge actual response completion.
                        let bytes = axum::body::to_bytes(body, 64 * 1024).await.unwrap();
                        state.send_modify(|state| state.completed_responses += 1);
                        axum::response::Response::from_parts(parts, Body::from(bytes))
                    } else {
                        response
                    }
                }
            },
        ))
    });
    (
        mock,
        RecoveryHttpHold {
            state: observed,
            release,
        },
    )
}

async fn recovery_fixture_with_active_worker()
-> (CrossHostDistributedFixture, String, RecoveryHttpHold) {
    let mut fixture = CrossHostDistributedFixture::new().await;
    let (mock, mut hold) = recovery_mock_with_credit_hold();
    fixture.harness.mock = mock;
    fixture.worker_group_count = 1;
    let mut config: Value =
        serde_yaml::from_str(&ordinary_synthetic_config(&fixture.harness.mock.url)).unwrap();
    config["benchmark"]["phases"] =
        json!({"type": "concurrency", "requests": 12, "concurrency": 3});
    config["benchmark"]["runtime"] = json!({"worker_groups": 1, "ui": "none"});
    fixture.spawn_controller_with_config(
        false,
        &[("AIPERF_TEST_RECORD_CHECKPOINT", "1")],
        &config.to_string(),
    );
    let roles = fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
    let role = roles.lines().next().unwrap().to_owned();
    fixture.spawn_one_worker_group_with_env(0, Path::new(&role), &[("AIPERF_E2E_FAULTS", "1")]);
    let deadline = tokio::time::Instant::now() + common::scaled_deadline(Duration::from_secs(30));
    while hold.state.borrow_and_update().held_responses < 3 {
        tokio::time::timeout_at(deadline, hold.state.changed())
            .await
            .unwrap_or_else(|_| {
                panic!(
                    "predecessor did not reach acknowledged credit hold: {}",
                    fixture.children.all_child_diagnostics()
                )
            })
            .expect("mock credit-hold observer closed");
    }
    // State proof, not a rate/timing assertion: the real issuer has width 3.
    // Three completed replies followed by three response-held HTTP requests
    // require three settled predecessor credits and leave exactly three held.
    // Six of twelve credits remain unissued; without draining those held credits
    // there can be no no-more-work certificate or accepted terminal capture seal.
    // Keep this state until SIGTERM/reap, never race a fast mock against a counter.
    assert_eq!(
        *hold.state.borrow(),
        RecoveryHttpState {
            arrivals: 6,
            completed_responses: 3,
            held_responses: 3
        }
    );
    assert_eq!(mock_chat_request_arrivals(&fixture.harness.mock.state), 3);
    let controller_log =
        fs::read_to_string(fixture.temporary.path().join("controller.stdout")).unwrap();
    assert!(!controller_log.contains("issuer closed with a no-more-work certificate"));
    assert!(!controller_log.contains("accepted terminal store partition"));
    (fixture, role, hold)
}

fn recovery_checkpoint_prefix(path: &Path) -> String {
    // Signal shutdown may stop the advisory checkpoint before any rows land.
    // A retired empty checkpoint is not proof that measured work never ran.
    match fs::read_to_string(path) {
        Ok(prefix) => prefix,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => panic!("read recovery checkpoint: {error}"),
    }
}

fn signal_deployment_worker(
    fixture: &CrossHostDistributedFixture,
    index: usize,
    signal: nix::sys::signal::Signal,
) {
    let pid = fixture.children.children[index]
        .child
        .as_ref()
        .unwrap()
        .id();
    nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid as i32), signal).unwrap();
}

fn recovery_benchmark_sources(
    fixture: &CrossHostDistributedFixture,
) -> std::collections::BTreeMap<PathBuf, [u8; 32]> {
    fn visit(dir: &Path, files: &mut std::collections::BTreeMap<PathBuf, [u8; 32]>) {
        for entry in fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                visit(&entry.path(), files);
            } else if kind.is_file()
                && matches!(
                    entry.file_name().to_str(),
                    Some(
                        "profile_export.jsonl"
                            | "profile_export_raw.jsonl"
                            | "profile_export.csv"
                            | "profile_export.parquet"
                            | "inputs.json"
                            | "outputs.json"
                            | "aiperf-v2.json"
                    )
                )
            {
                files.insert(
                    entry.path(),
                    *blake3::hash(&fs::read(entry.path()).unwrap()).as_bytes(),
                );
            }
        }
    }
    let mut files = std::collections::BTreeMap::new();
    visit(&fixture.controller_cwd, &mut files);
    for root in &fixture.worker_group_cwds {
        visit(root, &mut files);
    }
    files
}

fn recovery_output_diagnostic(output: &Output) -> String {
    aiperf_core::model::exchange::redact::redact_diagnostic(format!(
        "status={} stdout={} stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stdout[output.stdout.len().saturating_sub(16_384)..]),
        String::from_utf8_lossy(&output.stderr[output.stderr.len().saturating_sub(16_384)..]),
    ))
}

/// Real controller/worker roles on loopback, with no controller-owned child
/// handles. This is a remote-finalization control, not native Kubernetes proof.
#[tokio::test]
async fn remote_artifact_done_failure_fails_promptly_and_retains_checkpoint() {
    remote_done_failure("http").await;
}

#[tokio::test]
async fn remote_velo_done_failure_fails_promptly_and_retains_checkpoint() {
    remote_done_failure("velo").await;
}

#[tokio::test]
async fn remote_pull_done_failure_fails_promptly_and_retains_checkpoint() {
    remote_done_failure("rendezvous-pull").await;
}

async fn remote_done_failure(mode: &str) {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    let config = ordinary_synthetic_config(&fixture.harness.mock.url);
    fixture.spawn_controller_with_config(
        false,
        &[
            ("AIPERF_TEST_FAIL_ARTIFACT_DONE", "1"),
            ("AIPERF_TEST_RECORD_CHECKPOINT", "1"),
            ("AIPERF_ARTIFACT_TRANSPORT", mode),
        ],
        &config,
    );
    let roles = fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
    for (id, role) in roles.lines().enumerate() {
        fixture.spawn_one_worker_group_with_env(
            id,
            Path::new(role),
            &[("AIPERF_ARTIFACT_TRANSPORT", mode)],
        );
    }
    let deadline = Instant::now() + common::scaled_deadline(Duration::from_secs(20));
    let workers = fixture.wait_for_failure(&[1, 2], deadline).await;
    for (index, output) in workers {
        let logs = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            logs.contains(if mode == "http" {
                "done marker returned HTTP 500"
            } else {
                "trusted-test artifact done failure"
            }),
            "{mode} worker {index}: {logs}"
        );
        assert!(
            !logs.contains("server_metrics_collection_stopped"),
            "{logs}"
        );
    }
    let artifacts = fixture.temporary.path().join("artifacts");
    assert!(!artifacts.join(".aiperf_results_ready.json").exists());
    let output = fixture
        .release_gate_and_wait_for_controller_failure(deadline)
        .await;
    let logs = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        output.status.code(),
        Some(1),
        "artifact failure must not become cancellation: {logs}"
    );
    assert!(
        logs.contains("finalized with unsuccessful exit code"),
        "{logs}"
    );
    assert_eq!(
        mock_chat_request_arrivals(&fixture.harness.mock.state),
        u64::from(SESSIONS)
    );
    assert!(
        !logs.contains("collection timed out") && !logs.contains("artifact upload timeout"),
        "{logs}"
    );
    assert!(
        !logs.contains("server_metrics_collection_stopped"),
        "{logs}"
    );
    // Inspect recovery only after the controller has joined its asynchronous
    // checkpoint writer; worker process exit alone is not a writer flush fence.
    let checkpoint = artifacts.join("checkpoints/profile_export.jsonl");
    let rows = fs::read_to_string(&checkpoint).expect("failed upload retains live checkpoint");
    let identities = rows
        .lines()
        .map(|line| {
            let row: Value = serde_json::from_str(line).expect("complete checkpoint row");
            row["metadata"]["x_request_id"]
                .as_str()
                .expect("checkpoint identity")
                .to_owned()
        })
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(identities.len(), SESSIONS as usize, "{rows}");
    assert_eq!(
        rows.lines().count(),
        identities.len(),
        "no duplicate checkpoint records"
    );
    assert!(!artifacts.join(".aiperf_results_ready.json").exists());
    assert_eq!(fixture.children.live_child_count(), 0);
}

#[tokio::test]
async fn ordinary_loopback_without_source_server_ignores_derived_bearer() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.configure_controller_artifact_addr = false;
    fixture.worker_artifact_addr = false;
    fixture.use_prebound_artifact_listener = false;
    let registration_env = [
        ("AIPERF_DISTRIBUTED_HTTP_ARTIFACT_SHIPPING", "0"),
        ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "0"),
    ];
    let config = ordinary_synthetic_config(&fixture.harness.mock.url);
    fixture.spawn_controller_with_config(false, &registration_env, &config);
    let roles =
        fs::read_to_string(fixture.temporary.path().join("roles")).expect("read provisioned roles");
    for (id, role) in roles.lines().enumerate() {
        fixture.spawn_one_worker_group_with_env(id, Path::new(role), &registration_env);
    }

    let result = fixture.wait_for_success(false).await;
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), SESSIONS as usize);
    assert_eq!(
        mock_chat_request_arrivals(&fixture.harness.mock.state),
        u64::from(SESSIONS),
        "every expected request must reach the real mock endpoint"
    );
    for record in records {
        assert_eq!(record["status"], 200);
        assert!(
            record["payload"]["messages"][0]["content"]
                .as_str()
                .is_some_and(|content| !content.is_empty()),
            "synthetic preparation must produce a nonempty request prompt"
        );
    }
    assert!(
        dataset_serve_observables(&result).is_empty(),
        "an ordinary no-source-server run negotiates no artifact channel"
    );
    assert_eq!(fixture.children.live_child_count(), 0);
}

#[tokio::test]
async fn test_cross_host_random_pool_media_named_pools_reach_raw_requests() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    let records = json!({
        "image": [{"text": "image-named text pool"}],
        "audio": [{"text": "audio-named text pool"}],
        "video": [{"text": "video-named text pool"}]
    });
    let config = json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "model": DEFAULT_MODEL,
            "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "endpoint": {"type": "chat", "url": fixture.harness.mock.url},
            "dataset": {"type": "file", "format": "random_pool", "records": records, "entries": 3},
            "phases": {"type": "concurrency", "requests": SESSIONS, "concurrency": CONCURRENCY},
            "artifacts": {"records": ["jsonl"], "raw": true}
        },
        "runtime": {"worker_groups": 2}
    });
    fixture.spawn_controller_with_config(false, &[], &config.to_string());
    fixture.spawn_worker_groups();
    let result = fixture.wait_for_success(false).await;
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), SESSIONS as usize);
    for record in records {
        println!("cross-host pool raw record: {record}");
        assert_eq!(
            record["payload"]["messages"][0]["content"],
            json!([
                {"type": "text", "text": "image-named text pool"},
                {"type": "text", "text": "audio-named text pool"},
                {"type": "text", "text": "video-named text pool"}
            ])
        );
        assert_eq!(record["status"], 200);
    }
    assert_eq!(fixture.children.live_child_count(), 0);
}

#[tokio::test]
async fn test_cross_host_random_pool_empty_media_reaches_text_only_raw_requests() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    let config = json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "model": DEFAULT_MODEL,
            "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "endpoint": {"type": "chat", "url": fixture.harness.mock.url},
            "dataset": {"type": "file", "format": "random_pool", "records": {
                "image": [{"text": "outer empty", "images": [], "audios": [], "videos": []}],
                "ordinary": [{"text": "named empty",
                    "images": [{"name": "gallery", "contents": []}],
                    "audios": [{"name": "speech", "contents": []}],
                    "videos": [{"name": "clip", "contents": []}]}]
            }, "entries": 3},
            "phases": {"type": "concurrency", "requests": SESSIONS, "concurrency": CONCURRENCY},
            "artifacts": {"records": ["jsonl"], "raw": true}
        },
        "runtime": {"worker_groups": 2}
    });
    fixture.spawn_controller_with_config(false, &[], &config.to_string());
    fixture.spawn_worker_groups();
    let result = fixture.wait_for_success(false).await;
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), SESSIONS as usize);
    for record in records {
        println!("cross-host empty media raw record: {record}");
        assert_eq!(
            record["payload"]["messages"][0]["content"],
            json!([
                {"type": "text", "text": "outer empty"},
                {"type": "text", "text": "named empty"}
            ])
        );
        assert_eq!(record["status"], 200);
    }
    assert_eq!(fixture.children.live_child_count(), 0);
}

#[tokio::test]
async fn test_cross_host_random_pool_unshipped_media_is_refused_before_workers() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    let media = fixture.temporary.path().join("controller-only.jpg");
    fs::write(
        &media,
        include_bytes!(
            "../../../workloads/assets/dataset_synthesis/source_images/0bfd8fdf-457f-43c8-9253-a2346d37d26a_1024.jpg"
        ),
    )
    .expect("write valid controller-local media");
    let config = json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "model": DEFAULT_MODEL,
            "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "endpoint": {"type": "chat", "url": fixture.harness.mock.url},
            "dataset": {"type": "file", "format": "random_pool", "records": {
                "ordinary": [{"text": "safe"}, {"image": media}]
            }},
            "phases": {"type": "concurrency", "requests": SESSIONS, "concurrency": CONCURRENCY}
        },
        "runtime": {"worker_groups": 2}
    });
    fixture.spawn_controller_with_config(false, &[], &config.to_string());
    let output = fixture
        .release_gate_and_wait_for_controller_failure(
            Instant::now() + crate::common::scaled_deadline(Duration::from_secs(20)),
        )
        .await;
    let diagnostics = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    println!("cross-host pool refusal: {diagnostics}");
    assert!(
        diagnostics.contains("controller-materialized"),
        "{diagnostics}"
    );
    assert!(
        diagnostics.contains("worker corpus agreement"),
        "{diagnostics}"
    );
    fixture.assert_admission_side_effects(0);
    assert_eq!(fixture.children.live_child_count(), 0);
}

#[tokio::test]
async fn test_cross_host_wrong_worker_psk_rejects_before_dataset_dispatch() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.spawn_controller_with_roles(true);
    let role = fs::read_to_string(fixture.temporary.path().join("roles"))
        .expect("read role")
        .lines()
        .next()
        .expect("first role")
        .to_owned();
    fixture.spawn_one_worker_group(0, Path::new(&role));
    // Bound the complete failure path: 5s startup + 10s registration + 10s
    // cancellation-route readiness + 2s teardown + 3s slack = 30s. Cancellation
    // still covers the planned roster before START, so registration expiry
    // does not mean the controller has finished waiting for control routes.
    let deadline = Instant::now() + crate::common::scaled_deadline(Duration::from_secs(30));
    let failures = fixture.wait_for_failure(&[1], deadline).await;
    // The controller authenticates the metadata hello with the run PSK before
    // issuing an offer. The worker independently authenticates any offer proof
    // (`BootstrapClient::accept`) before preparing admission. A wrong PSK cannot
    // cross either boundary; metadata exchange failures retry only until the
    // existing registration deadline, without trusting a remote rejection.
    let diagnostics = failures
        .iter()
        .map(|(index, output)| {
            assert_bytes_free_of_private_needles(
                "wrong-PSK worker diagnostic",
                std::slice::from_ref(&output.stderr),
            );
            let stderr = aiperf_core::model::exchange::redact::redact_diagnostic(
                String::from_utf8_lossy(&output.stderr),
            );
            // Redact before bounding so truncation cannot expose part of a secret.
            let mut start = stderr.len().saturating_sub(4096);
            while !stderr.is_char_boundary(start) {
                start += 1;
            }
            format!(
                "worker {index}: status={} stderr tail:\n{}",
                output.status,
                &stderr[start..]
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        failures.iter().any(|(_, output)| {
            let stderr = String::from_utf8_lossy(&output.stderr);
            stderr.contains("joining the controller's prepared run")
                && (stderr.contains("distributed admission deadline elapsed")
                    || stderr.contains(
                        "worker group transport readiness timed out for handler aiperf.join.metadata",
                    ))
        }),
        "a worker with the wrong run PSK must fail its production join without admission\n{diagnostics}"
    );
    for (_, output) in &failures {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let census = stderr
            .lines()
            .find(|line| line.contains("distributed startup census"))
            .expect("rejected worker emits its startup census");
        // A terminal diagnostic alone is not proof of the authentication fence:
        // the wrong PSK must never complete metadata, submit admission, or restore
        // the independently provisioned endpoint credentials.
        for expected in [
            "metadata_ns: None",
            "admission_attempts: 0",
            "restore_ns: None",
        ] {
            assert!(
                census.contains(expected),
                "wrong-PSK worker crossed the metadata fence ({expected})\n{diagnostics}"
            );
        }
    }
    fixture
        .release_gate_and_wait_for_controller_failure(deadline)
        .await;
    fixture.assert_admission_side_effects(0);
    assert_fixture_private_material_absent(fixture.temporary.path());
    assert!(TcpListener::bind(fixture.controller_addr).is_ok());
    assert!(TcpListener::bind(fixture.artifact_addr).is_ok());
}

#[tokio::test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "requires the debug-only controller pre-velo pause hook"
)]
async fn test_cross_host_slow_controller_startup_still_registers_the_worker() {
    // The inversion of the pin: the registration window now
    // opens at the answered _hello, so a 12s pre-velo startup delay (longer
    // than the worker's 10s registration window) is carried by the connect
    // phase (300s default) and the worker REGISTERS instead of dying with
    // "controller connection deadline elapsed". The worker carries a valid
    // key; registration is proven by the dataset transfer (only a
    // registered group subscribes), and the controller's captured logs prove the
    // controller was alive-but-slow (the pre-velo gate marker) and later
    // bailed on its own registration bound (group 1 is never spawned).
    // Budget: 5s worst startup around the 12s delay + 5s controller
    // registration bound (overridden for runtime) + 2s teardown + slack.
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.spawn_startup_controller_with_env(&[
        ("AIPERF_TEST_DISTRIBUTED_PRE_VELO_PAUSE_MS", "12000"),
        ("AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS", "5"),
    ]);
    let role = fs::read_to_string(fixture.temporary.path().join("roles"))
        .expect("read role")
        .lines()
        .next()
        .expect("first role")
        .to_owned();
    fixture.spawn_one_worker_group(0, Path::new(&role));
    let deadline = Instant::now() + crate::common::scaled_deadline(Duration::from_secs(26));
    // The registration evidence gate: transfers land only for a registered
    // worker. On failure the message embeds the worker's stderr — a bare
    // transfer count gives no diagnosis.
    let transfer_root = fixture.temporary.path().to_path_buf();
    let count_root = transfer_root.clone();
    let wait_transfers = async move {
        while fixture_dataset_transfer_count(&transfer_root) < SESSIONS as usize {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::select! {
        () = wait_transfers => {}
        failures = fixture.wait_for_failure(&[1], deadline) => {
            let stderr = failures
                .iter()
                .map(|(_, output)| String::from_utf8_lossy(&output.stderr).into_owned())
                .collect::<Vec<_>>()
                .join("\n");
            panic!("the slow-startup worker must register before any failure (its transfers never landed); worker stderr:\n{stderr}");
        }
        () = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => {
            let stderr = fs::read_to_string(count_root.join("negative-worker-group-0-1.stderr"))
                .unwrap_or_else(|error| format!("<worker stderr unreadable: {error}>"));
            panic!(
                "the slow-startup worker must register inside the deadline (transfers at {} of {}); worker stderr:\n{stderr}",
                fixture_dataset_transfer_count(&count_root),
                SESSIONS,
            );
        }
    }
    let failures = fixture.wait_for_failure(&[1], deadline).await;
    let worker_stderr = failures
        .iter()
        .map(|(_, output)| String::from_utf8_lossy(&output.stderr).into_owned())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !worker_stderr.contains("deadline elapsed"),
        "the registration window must survive the slow startup; worker stderr:\n{worker_stderr}"
    );
    assert!(
        !worker_stderr.contains("AdmissionRejected"),
        "the worker carries a valid key: no rejection may appear; worker stderr:\n{worker_stderr}"
    );
    let controller = fixture
        .release_gate_and_wait_for_controller_failure(deadline)
        .await;
    let controller_logs = format!(
        "{}\n{}",
        String::from_utf8_lossy(&controller.stdout),
        String::from_utf8_lossy(&controller.stderr)
    );
    assert!(
        controller_logs.contains("trusted test distributed pre-velo gate entered"),
        "the controller must prove the delay gate fired; controller log tail:\n{}",
        &controller_logs[controller_logs.len().saturating_sub(2000)..]
    );
    assert!(
        controller_logs.contains("did not all register within the registration timeout"),
        "the controller bails on its own bound for the never-spawned group; controller log tail:\n{}",
        &controller_logs[controller_logs.len().saturating_sub(2000)..]
    );
    assert_fixture_private_material_absent(fixture.temporary.path());
    assert!(TcpListener::bind(fixture.controller_addr).is_ok());
    assert!(TcpListener::bind(fixture.artifact_addr).is_ok());
}

#[tokio::test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "requires the debug-only controller pre-velo pause hook"
)]
async fn test_cross_host_slow_controller_startup_exhausts_only_the_connect_phase() {
    // The connect-phase bound is the dead-or-starting controller detector:
    // with the connect env set to 10s and a 12s pre-velo delay,
    // the worker's hung `_hello` (the pre-bound listener accepts the dial;
    // zero retries) exhausts the connect bound BEFORE the controller's velo
    // bind answers, failing with "controller connection deadline elapsed" —
    // the SAME string the launch-anchored window produced, now honestly the
    // connect phase. The controller's
    // captured logs distinguish slow from dead: the pre-velo gate marker proves
    // the controller was alive and delayed, and its own registration bail
    // follows. The worker carries a valid key, so only the connect phase
    // can fail it. Budget: 5s worst startup around the 12s delay + 5s
    // controller registration bound + 2s teardown + slack.
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.spawn_startup_controller_with_env(&[
        ("AIPERF_TEST_DISTRIBUTED_PRE_VELO_PAUSE_MS", "12000"),
        ("AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS", "5"),
    ]);
    let role = fs::read_to_string(fixture.temporary.path().join("roles"))
        .expect("read role")
        .lines()
        .next()
        .expect("first role")
        .to_owned();
    fixture.spawn_one_worker_group_with_env(
        0,
        Path::new(&role),
        &[("AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS", "10")],
    );
    let deadline = Instant::now() + crate::common::scaled_deadline(Duration::from_secs(26));
    let failures = fixture.wait_for_failure(&[1], deadline).await;
    let worker_stderr = failures
        .iter()
        .map(|(_, output)| String::from_utf8_lossy(&output.stderr).into_owned())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        worker_stderr.contains("controller connection deadline elapsed"),
        "the connect bound must expire before the delayed velo bind answers; worker stderr:\n{worker_stderr}"
    );
    assert!(
        !worker_stderr.contains("AdmissionRejected"),
        "the worker carries a valid key: no rejection may appear; worker stderr:\n{worker_stderr}"
    );
    let controller = fixture
        .release_gate_and_wait_for_controller_failure(deadline)
        .await;
    let controller_logs = format!(
        "{}\n{}",
        String::from_utf8_lossy(&controller.stdout),
        String::from_utf8_lossy(&controller.stderr)
    );
    assert!(
        controller_logs.contains("trusted test distributed pre-velo gate entered"),
        "a dead controller could not print the gate marker — this distinguishes slow from dead; controller log tail:\n{}",
        &controller_logs[controller_logs.len().saturating_sub(2000)..]
    );
    assert!(
        controller_logs.contains("did not all register within the registration timeout"),
        "the controller bails on its own bound after the delayed startup; controller log tail:\n{}",
        &controller_logs[controller_logs.len().saturating_sub(2000)..]
    );
    assert_fixture_private_material_absent(fixture.temporary.path());
    assert!(TcpListener::bind(fixture.controller_addr).is_ok());
    assert!(TcpListener::bind(fixture.artifact_addr).is_ok());
}

#[tokio::test]
async fn test_cross_host_missing_role_material_fails_before_velo_dial() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.spawn_one_worker_group(0, &fixture.temporary.path().join("missing.bootstrap"));
    let deadline = Instant::now() + crate::common::scaled_deadline(Duration::from_secs(15));
    let failures = fixture.wait_for_failure(&[0], deadline).await;
    assert!(
        failures.iter().any(|(_, output)| {
            let stderr = String::from_utf8_lossy(&output.stderr);
            stderr.contains("worker group bootstrap acquisition failed")
                && stderr.contains("invalid distributed join data")
        }),
        "missing private bootstrap material must fail in the production bootstrap"
    );
    fixture.assert_no_controller_connection();
    fixture.assert_admission_side_effects(0);
    assert_fixture_private_material_absent(fixture.temporary.path());
}

/// A second live process presenting the SAME member's bootstrap material is
/// indistinguishable from a restarted incarnation of that member: the member's
/// session identity is derived from the run token, run id and member id, so
/// the production registration ledger re-admits the later claim and fences the
/// predecessor rather than rejecting it. The accepted tradeoff is that two live
/// holders of the same identity are not both diagnosed at join. What must still hold end to
/// end: neither
/// process is told `AdmissionRejected`, the run never starts (the
/// never-joining sibling member keeps the controller inside its registration
/// bound until it bails), no inference is dispatched, each admitted
/// incarnation subscribes to the source set exactly once, and the displaced
/// incarnation FAILS at its fenced lane (the reclaim pushes the terminal
/// phaser event to the displaced instance on its own session) instead of
/// hanging on its parked start-wait.
#[tokio::test]
async fn test_cross_host_duplicate_registration_does_not_start_controller_state() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.spawn_controller();
    let role = fs::read_to_string(fixture.temporary.path().join("roles"))
        .expect("read role")
        .lines()
        .next()
        .expect("first role")
        .to_owned();
    let transfer_deadline =
        Instant::now() + crate::common::scaled_deadline(Duration::from_secs(30));
    fixture.spawn_one_worker_group(0, Path::new(&role));
    // Force the accepted registration to fetch its exact source set AND park on
    // the start barrier before the duplicate races it: the first admission has
    // committed and its phaser subscription has attached before the reclaim
    // replaces it, so the displaced incarnation's failure must come from the
    // fence signal on its parked lane, never from a late admission refusal.
    fixture
        .wait_for_dataset_transfers(SESSIONS as usize, transfer_deadline)
        .await;
    let subscriber_deadline =
        Instant::now() + crate::common::scaled_deadline(Duration::from_secs(30));
    fixture
        .wait_for_controller_output("phaser subscriber attached", subscriber_deadline)
        .await;
    fixture.spawn_one_worker_group(0, Path::new(&role));
    // The reclaim is admitted, so the duplicate does not die at admission: it
    // waits out the controller's registration bound (the sibling member never
    // joins) and fails when the unstarted run is cancelled. The displaced
    // first incarnation is fenced out of the admitted-session registry by the
    // reclaim, and the re-admission pushes the terminal phaser event to the
    // displaced instance on its own session: its parked start-wait fails closed
    // at the displacement instead of the process holding its slot until its
    // recovery budget expires. Neither failure is an AdmissionRejected.
    //
    // The fence is observable controller-side (the re-admission logs the
    // signal it sends to the displaced instance). Gate on that marker, then
    // the displaced incarnation must exit within a few seconds of it: the
    // delivered terminal hint is MAC-attested, so its verification pull is a
    // single bounded trial and the refused verification breaks the wait within
    // the waiter-tick budget (~3s: six 500ms ticks). The tight bound is
    // deliberately UNSCALED — the quantity under test is the code-controlled
    // pull budget, not CI load: without the fast verification the wait burns
    // the full recovery backstop (six 10s pulls, ~60s), far beyond this bound
    // at any scale factor.
    let fence_deadline = Instant::now() + crate::common::scaled_deadline(Duration::from_secs(30));
    fixture
        .wait_for_controller_output("fenced predecessor terminal phaser signal", fence_deadline)
        .await;
    let displaced_exit_deadline = Instant::now() + Duration::from_secs(12);
    let first_failures = fixture
        .wait_for_failure(&[1], displaced_exit_deadline)
        .await;
    assert!(
        !String::from_utf8_lossy(&first_failures[0].1.stderr).contains("AdmissionRejected"),
        "the displaced incarnation fails on its fenced lane, not on a rejection; \
         first worker stderr:\n{}",
        String::from_utf8_lossy(&first_failures[0].1.stderr)
    );
    let failure_deadline = Instant::now() + crate::common::scaled_deadline(Duration::from_secs(60));
    let duplicate_failures = fixture.wait_for_failure(&[2], failure_deadline).await;
    assert!(
        !String::from_utf8_lossy(&duplicate_failures[0].1.stderr).contains("AdmissionRejected"),
        "a same-identity reclaim is admitted, never rejected; duplicate stderr:\n{}",
        String::from_utf8_lossy(&duplicate_failures[0].1.stderr)
    );
    let controller = fixture
        .release_gate_and_wait_for_controller_failure(failure_deadline)
        .await;
    let controller_logs = format!(
        "{}\n{}",
        String::from_utf8_lossy(&controller.stdout),
        String::from_utf8_lossy(&controller.stderr)
    );
    assert!(
        controller_logs.contains("did not all register within the registration timeout"),
        "the unstarted run must die on the controller's registration bound; \
         controller log tail:\n{}",
        &controller_logs[controller_logs.len().saturating_sub(2000)..]
    );
    fixture.assert_no_dispatched_records();
    assert_eq!(
        mock_chat_request_arrivals(&fixture.harness.mock.state),
        0,
        "the unstarted run must not dispatch an inference request"
    );
    assert!(
        !fixture.start_marker.exists(),
        "the unstarted run must not trigger controller START state"
    );
    for namespace in
        std::iter::once(&fixture.controller_cwd).chain(fixture.worker_group_cwds.iter())
    {
        assert!(
            !has_execution_output(namespace),
            "the unstarted run wrote raw/native output in {}",
            namespace.display()
        );
    }
    let dataset_transfers = fixture_dataset_transfer_count(fixture.temporary.path());
    assert_eq!(
        dataset_transfers,
        2 * SESSIONS as usize,
        "each admitted incarnation of the member fetches its exact source set once"
    );
    assert_fixture_private_material_absent(fixture.temporary.path());
    assert!(TcpListener::bind(fixture.controller_addr).is_ok());
    assert!(TcpListener::bind(fixture.artifact_addr).is_ok());
}

#[tokio::test]
async fn test_distributed_imported_session_exact_set_shipping_matches_single_worker_group_raw_records()
 {
    let _fixture_lock = distributed_process_fixture_lock().await;
    if cfg!(target_os = "macos") {
        return;
    }

    let temporary = tempfile::tempdir().expect("session fixture root");
    let source = write_codex_session_set(temporary.path());

    let baseline_harness = AIPerfHarness::new().await;
    let baseline = run_imported_sessions(&baseline_harness, &source, temporary.path(), 1, false);
    assert!(
        baseline.success(),
        "single-worker-group imported-session run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        baseline.exit_code,
        baseline.stdout,
        baseline.stderr
    );

    let distributed_harness = AIPerfHarness::new().await;
    let distributed = run_imported_sessions(
        &distributed_harness,
        &source,
        temporary.path(),
        WORKER_GROUPS,
        true,
    );
    assert!(
        distributed.success(),
        "{WORKER_GROUPS}-worker-group imported-session run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        distributed.exit_code,
        distributed.stdout,
        distributed.stderr
    );
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "multi-worker-group imported-session run must go through the distributed controller"
    );

    let observables = dataset_serve_observables(&distributed);
    assert_eq!(
        observables.len(),
        (SESSIONS * WORKER_GROUPS) as usize,
        "each worker group must fetch every exact-set source once: {observables:?}"
    );
    assert!(
        observables.iter().all(|line| {
            (line.contains("content_encoding=\"zstd\"") || line.contains("content_encoding=zstd"))
                && line.contains("TLS/authenticated")
        }),
        "imported-session sources must be served over authenticated TLS + zstd: {observables:?}"
    );
    assert!(
        observables.iter().all(|line| {
            line.contains("session-0.jsonl")
                || line.contains("session-1.jsonl")
                || line.contains("session-2.jsonl")
        }),
        "only selected session sources may cross the channel: {observables:?}"
    );
    assert!(
        !observables
            .iter()
            .any(|line| line.contains("credentials.txt") || line.contains("ignored-source.jsonl")),
        "decoy sources must never be served: {observables:?}"
    );
    for text in [distributed.stdout.as_str(), distributed.stderr.as_str()] {
        assert!(
            !text.contains(PRIVATE_SOURCE_SENTINEL),
            "private ignored source content leaked into a distributed artifact"
        );
    }
    assert!(
        regular_artifact_texts(&distributed.artifacts.dir)
            .iter()
            .all(|text| !text.contains(PRIVATE_SOURCE_SENTINEL)),
        "private ignored source content leaked into a distributed artifact"
    );
    assert!(
        dataset_serve_observables(&baseline).is_empty(),
        "single-process run must not expose an artifact server"
    );

    let baseline_raw = sorted_raw_records(&baseline);
    let distributed_raw = sorted_raw_records(&distributed);
    assert_eq!(baseline_raw.len(), SESSIONS as usize);
    for record in distributed.artifacts.raw_records() {
        assert_eq!(
            record["status"], 200,
            "raw imported-session response: {record}"
        );
        assert!(
            !raw_response_text(&record).is_empty(),
            "raw imported-session response has no generated content: {record}"
        );
    }
    assert_eq!(
        baseline_raw, distributed_raw,
        "raw imported request/response set diverged"
    );
}

#[tokio::test]
async fn test_cross_host_auto_atif_snapshot_authority_compact_and_pretty() {
    let _fixture_lock = distributed_process_fixture_lock().await;
    let document: Value = serde_json::from_slice(
        &fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../workloads/tests/input/fixtures/recorded_agent_session_import/atif/v1.8-tools.json",
        ))
        .expect("read Auto ATIF fixture"),
    )
    .expect("decode Auto ATIF fixture");
    let expected_tools = document["agent"]["tool_definitions"].clone();
    for (name, bytes, include_graph) in [
        ("compact.json", serde_json::to_vec(&document).unwrap(), true),
        (
            "pretty.json",
            serde_json::to_vec_pretty(&document).unwrap(),
            true,
        ),
        (
            "graph-omitted.json",
            serde_json::to_vec(&document).unwrap(),
            false,
        ),
    ] {
        let mut fixture = CrossHostDistributedFixture::new().await;
        let source = fixture.temporary.path().join(name);
        fs::write(&source, bytes).expect("write original Auto ATIF source");
        let config = auto_atif_config(
            &fixture.harness.mock.url,
            &source,
            fixture.temporary.path(),
            include_graph,
        );
        let uploads_off = [
            ("AIPERF_DISTRIBUTED_HTTP_ARTIFACT_SHIPPING", "0"),
            ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "0"),
        ];
        fixture.spawn_controller_with_config(false, &uploads_off, &config);
        let roles: Vec<_> = fs::read_to_string(fixture.temporary.path().join("roles"))
            .expect("read worker roles")
            .lines()
            .map(str::to_owned)
            .collect();
        fixture.spawn_one_worker_group_with_env(0, Path::new(&roles[0]), &uploads_off);
        let deadline = Instant::now() + crate::common::scaled_deadline(Duration::from_secs(30));
        fixture.wait_for_dataset_transfers(1, deadline).await;
        fixture
            .wait_for_controller_output("phaser subscriber attached", deadline)
            .await;

        // The controller has acquired and served the original to the first
        // parked worker. Make the authored path unusable before the second
        // worker fetches and before either worker executes: a replacement
        // covers re-reading different bytes, and removal covers re-opening.
        if name == "compact.json" {
            fs::write(&source, br#"{"kind":"replacement"}"#)
                .expect("replace authored ATIF after controller acquisition");
        } else {
            fs::remove_file(&source).expect("remove authored ATIF after controller acquisition");
        }
        fixture.spawn_one_worker_group_with_env(1, Path::new(&roles[1]), &uploads_off);
        let result = fixture.wait_for_success(false).await;

        assert!(result.success(), "distributed Auto ATIF {name} failed");
        assert_eq!(
            fixture_dataset_transfer_count(fixture.temporary.path()),
            2,
            "both workers must fetch the controller's original {name} snapshot"
        );
        assert_eq!(
            mock_chat_request_arrivals(&fixture.harness.mock.state),
            4,
            "two original ATIF instances must each execute exactly two model calls"
        );
        assert_auto_atif_raw_records(&result, &expected_tools);
    }
}
