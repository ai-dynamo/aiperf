// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Raw native CLI witnesses for selected-incarnation destructive authority.

use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    process::{Command, Output, Stdio},
    sync::{Arc, Mutex},
};

#[derive(Default)]
struct State {
    jobs: BTreeMap<String, Value>,
    sweep: Option<Value>,
    replace_after_inventory: Option<String>,
    replace_after_cancel: bool,
    requests: Vec<(String, Value)>,
    deleted: Vec<String>,
}

fn job(name: &str, uid: &str, phase: &str) -> Value {
    json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob",
        "metadata":{"name":name,"namespace":"bench","uid":uid,"resourceVersion":"10"},
        "spec":{},"status":{"phase":phase}})
}

// Standalone cancel uses a conditional merge patch; cleanup uses atomic JSON
// tests. Reject malformed or unfenced writes instead of poisoning the server's
// mutex, and apply JSON Patch against the real object (including its spec).
fn apply_cancel_patch(current: &Value, body: &Value) -> Result<Value, u16> {
    let mut patched = current.clone();
    if let Some(operations) = body.as_array() {
        if operations.len() != 3
            || operations[0]["op"] != "test"
            || operations[0]["path"] != "/metadata/uid"
            || operations[1]["op"] != "test"
            || operations[1]["path"] != "/metadata/resourceVersion"
            || operations[2] != json!({"op":"add","path":"/spec/cancel","value":true})
        {
            return Err(422);
        }
        let patch: json_patch::Patch = serde_json::from_value(body.clone()).map_err(|_| 422_u16)?;
        json_patch::patch(&mut patched, &patch).map_err(|_| 409_u16)?;
    } else {
        if body
            != &json!({"metadata":{"resourceVersion":current["metadata"]["resourceVersion"]},"spec":{"cancel":true}})
        {
            return Err(409);
        }
        patched["spec"]["cancel"] = json!(true);
    }
    patched["metadata"]["resourceVersion"] = json!("11");
    Ok(patched)
}

struct Cluster {
    state: Arc<Mutex<State>>,
    root: tempfile::TempDir,
    address: std::net::SocketAddr,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Cluster {
    fn new(state: State) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(state));
        let shared = Arc::clone(&state);
        let worker = std::thread::spawn(move || {
            for connection in listener.incoming() {
                let mut stream = connection.unwrap();
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                    .unwrap();
                let mut bytes = Vec::new();
                let end = loop {
                    let mut buffer = [0; 4096];
                    let count = stream.read(&mut buffer).unwrap();
                    assert_ne!(count, 0);
                    bytes.extend_from_slice(&buffer[..count]);
                    if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                        break end + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&bytes[..end]).into_owned();
                if headers.starts_with("STOP ") {
                    break;
                }
                let length = headers
                    .lines()
                    .find_map(|line| {
                        let (key, value) = line.split_once(':')?;
                        key.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                while bytes.len() < end + length {
                    let mut buffer = [0; 4096];
                    let count = stream.read(&mut buffer).unwrap();
                    assert_ne!(count, 0);
                    bytes.extend_from_slice(&buffer[..count]);
                }
                let request = headers.lines().next().unwrap().to_owned();
                let body = if length == 0 {
                    Value::Null
                } else {
                    serde_json::from_slice(&bytes[end..end + length]).unwrap()
                };
                let mut parts = request.split_whitespace();
                let method = parts.next().unwrap();
                let path = parts.next().unwrap().split('?').next().unwrap();
                let mut state = shared.lock().unwrap();
                state.requests.push((request.clone(), body.clone()));
                let mut code = 200;
                let response = if method == "GET" && path.ends_with("/aiperfjobs") {
                    let inventory = json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJobList","metadata":{"resourceVersion":"10"},"items":state.jobs.values().cloned().collect::<Vec<_>>()});
                    if let Some(name) = state.replace_after_inventory.take() {
                        state.jobs.get_mut(&name).unwrap()["metadata"]["uid"] =
                            json!("replacement");
                    }
                    inventory
                } else if method == "GET" && path.ends_with("/aiperfsweeps") {
                    json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfSweepList","metadata":{"resourceVersion":"10"},"items":state.sweep.iter().cloned().collect::<Vec<_>>()})
                } else if method == "GET" && path.ends_with("/jobsets") {
                    json!({"apiVersion":"jobset.x-k8s.io/v1alpha2","kind":"JobSetList","metadata":{},"items":[]})
                } else if path.contains("/aiperfjobs/") {
                    let name = path.rsplit('/').next().unwrap();
                    if let Some(current) = state.jobs.get(name).cloned() {
                        match method {
                            "GET" => current,
                            "PATCH" => match apply_cancel_patch(&current, &body) {
                                Ok(patched) => {
                                    state.jobs.insert(name.to_owned(), patched.clone());
                                    if state.replace_after_cancel {
                                        state.jobs.get_mut(name).unwrap()["metadata"]["uid"] =
                                            json!("replacement");
                                    }
                                    patched
                                }
                                Err(status) => {
                                    code = status;
                                    api_error(status)
                                }
                            },
                            "DELETE" => {
                                if body["preconditions"]["uid"] != current["metadata"]["uid"]
                                    || body["preconditions"]["resourceVersion"]
                                        != current["metadata"]["resourceVersion"]
                                {
                                    code = 409;
                                    api_error(409)
                                } else {
                                    state.jobs.remove(name);
                                    state.deleted.push(name.to_owned());
                                    json!({"apiVersion":"v1","kind":"Status","status":"Success"})
                                }
                            }
                            _ => {
                                code = 405;
                                api_error(405)
                            }
                        }
                    } else {
                        code = 404;
                        api_error(404)
                    }
                } else {
                    code = 404;
                    api_error(404)
                };
                let response = response.to_string();
                drop(state);
                write!(stream,"HTTP/1.1 {code} Response\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{response}",response.len()).unwrap();
            }
        });
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("config"),format!("apiVersion: v1\nkind: Config\nclusters:\n- name: fake\n  cluster:\n    server: http://{address}\ncontexts:\n- name: fake\n  context:\n    cluster: fake\n    user: fake\n    namespace: bench\ncurrent-context: fake\nusers:\n- name: fake\n  user: {{}}\n")).unwrap();
        Self {
            state,
            root,
            address,
            worker: Some(worker),
        }
    }
    fn request(&self, method: &str, body: &Value) -> (u16, Value) {
        let body = body.to_string();
        let mut stream = TcpStream::connect(self.address).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .unwrap();
        write!(stream, "{method} /apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs/run HTTP/1.1\r\nhost: {}\r\ncontent-type: application/json-patch+json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", self.address, body.len()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (headers, body) = response.split_once("\r\n\r\n").unwrap();
        let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, serde_json::from_str(body).unwrap())
    }
    fn configure(&self, command: &mut Command) {
        command
            .env("KUBECONFIG", self.root.path().join("config"))
            .env(
                "AIPERF_LAST_KUBE_BENCHMARK_PATH",
                self.root.path().join("last.json"),
            );
        for key in [
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "no_proxy",
            "KUBE_RS_DEBUG_OVERRIDE_URL",
        ] {
            command.env_remove(key);
        }
    }
    fn run(&self, args: &[&str]) -> Output {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        self.configure(&mut command);
        command.args(args).stdin(Stdio::null()).output().unwrap()
    }
}

impl Drop for Cluster {
    fn drop(&mut self) {
        // Preserve the original failure if the worker or test has panicked.
        // A dead listener must not cause a second panic during unwinding.
        if let Ok(mut stream) = TcpStream::connect(self.address) {
            let _ = stream.write_all(b"STOP / HTTP/1.1\r\n\r\n");
        }
        if let Some(worker) = self.worker.take() {
            let result = worker.join();
            if !std::thread::panicking() {
                assert!(result.is_ok(), "test cluster worker panicked");
            }
        }
    }
}
fn api_error(code: u16) -> Value {
    json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":"Conflict","code":code,"message":"identity precondition failed"})
}

fn assert_request_line(actual: &str, method: &str, path: &str, query: &[(&str, &str)]) {
    let parts: Vec<_> = actual.split_whitespace().collect();
    assert_eq!(parts.len(), 3, "{actual}");
    assert_eq!(parts[0], method, "{actual}");
    assert_eq!(parts[2], "HTTP/1.1", "{actual}");
    let uri: http::Uri = parts[1].parse().unwrap();
    assert!(
        uri.scheme().is_none() && uri.authority().is_none(),
        "{actual}"
    );
    assert_eq!(uri.path(), path, "{actual}");
    // kube-core 0.98's Request serializer emits `?&limit=...` for LIST and
    // a trailing `?` for default PATCH params. These empty query components
    // are dependency-owned, not different Kubernetes controls. Retain the raw
    // trace and compare every actual pair, including duplicates and extras.
    let actual_query: Vec<_> =
        url::form_urlencoded::parse(uri.query().unwrap_or_default().as_bytes())
            .map(|(key, value)| (key.into_owned(), value.into_owned()))
            .collect();
    let expected_query: Vec<_> = query
        .iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
    assert_eq!(actual_query, expected_query, "{actual}");
}

#[test]
fn cluster_rejects_unfenced_and_stale_mutations_without_losing_state() {
    let mut state = State::default();
    let original = job("run", "selected", "Running");
    state.jobs.insert("run".into(), original.clone());
    let cluster = Cluster::new(state);
    let valid = json!([
        {"op":"test","path":"/metadata/uid","value":"selected"},
        {"op":"test","path":"/metadata/resourceVersion","value":"10"},
        {"op":"add","path":"/spec/cancel","value":true}
    ]);
    for (index, wrong) in [(0, "replacement"), (1, "stale")] {
        let mut patch = valid.clone();
        patch[index]["value"] = json!(wrong);
        assert_eq!(cluster.request("PATCH", &patch).0, 409);
        assert_eq!(cluster.state.lock().unwrap().jobs["run"], original);
    }
    let unfenced = json!([{"op":"add","path":"/spec/cancel","value":true}]);
    assert_eq!(cluster.request("PATCH", &unfenced).0, 422);
    for preconditions in [
        json!({"uid":"selected"}),
        json!({"uid":"selected","resourceVersion":"stale"}),
        json!({"uid":"replacement","resourceVersion":"10"}),
    ] {
        assert_eq!(
            cluster
                .request("DELETE", &json!({"preconditions":preconditions}))
                .0,
            409
        );
        assert_eq!(cluster.state.lock().unwrap().jobs["run"], original);
    }
    assert_eq!(cluster.request("PATCH", &valid).0, 200);
    assert_eq!(
        cluster.state.lock().unwrap().jobs["run"]["spec"]["cancel"],
        true
    );
    assert_eq!(
        cluster
            .request(
                "DELETE",
                &json!({"preconditions":{"uid":"selected","resourceVersion":"11"}})
            )
            .0,
        200
    );
    assert_eq!(cluster.state.lock().unwrap().deleted, ["run"]);
}

#[test]
fn cluster_teardown_reports_worker_failure_without_double_panic() {
    for original_failure in [false, true] {
        let mut cluster = Cluster::new(State::default());
        TcpStream::connect(cluster.address)
            .unwrap()
            .write_all(b"STOP / HTTP/1.1\r\n\r\n")
            .unwrap();
        cluster.worker.take().unwrap().join().unwrap();
        cluster.worker = Some(std::thread::spawn(|| panic!("worker failure control")));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _cluster = cluster;
            if original_failure {
                panic!("original failure control");
            }
        }));
        let error = result.expect_err("worker failure must not pass silently");
        let message = error
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| error.downcast_ref::<String>().map(String::as_str))
            .unwrap();
        assert_eq!(
            message,
            if original_failure {
                "original failure control"
            } else {
                "test cluster worker panicked"
            }
        );
    }
}

#[test]
fn cancel_child_selector_without_explicit_target_is_usage_error() {
    let cluster = Cluster::new(State::default());
    let output = cluster.run(&["kube", "cancel", "--variation", "0"]);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("require an explicit job_id"));
    assert!(cluster.state.lock().unwrap().requests.is_empty());
}

#[test]
fn cancel_kind_discovery_carries_the_list_selected_uid() {
    let mut state = State::default();
    state
        .jobs
        .insert("run".into(), job("run", "selected", "Running"));
    state.replace_after_inventory = Some("run".into());
    let cluster = Cluster::new(state);
    let output = cluster.run(&["kube", "cancel", "--job-id", "run", "-n", "bench"]);
    assert!(!output.status.success(), "{output:?}");
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        error.contains("selected") && error.contains("replacement"),
        "{error}"
    );
    let state = cluster.state.lock().unwrap();
    assert_eq!(
        state.requests.len(),
        4,
        "LIST all three kinds, then GET the selected target"
    );
    assert_request_line(
        &state.requests[0].0,
        "GET",
        "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs",
        &[("limit", "1000")],
    );
    assert_eq!(
        state.requests[3].0,
        "GET /apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs/run HTTP/1.1"
    );
    assert!(!state.requests.iter().any(|r| r.0.starts_with("PATCH ")));
}

#[test]
fn cancel_variation_and_trial_carry_the_selected_child_uid() {
    for trial in [false, true] {
        let mut child = job("child", "selected-child", "Running");
        child["metadata"]["labels"] = json!({"aiperf.nvidia.com/sweep":"sweep","aiperf.nvidia.com/sweep-uid":"parent","aiperf.nvidia.com/variation-index":"3","aiperf.nvidia.com/trial-index":"0"});
        let mut state = State::default();
        state.jobs.insert("child".into(), child);
        state.replace_after_inventory = Some("child".into());
        state.sweep = Some(
            json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfSweep","metadata":{"name":"sweep","namespace":"bench","uid":"parent","resourceVersion":"1"}}),
        );
        let cluster = Cluster::new(state);
        let mut args = vec![
            "kube",
            "cancel",
            "--job-id",
            "sweep",
            "--variation",
            "3",
            "-n",
            "bench",
        ];
        if trial {
            args.extend(["--trial", "0"]);
        }
        let output = cluster.run(&args);
        assert!(!output.status.success(), "{output:?}");
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            error.contains("selected-child") && error.contains("replacement"),
            "{error}"
        );
        let state = cluster.state.lock().unwrap();
        assert_eq!(
            state.requests.len(),
            4,
            "selection must reach LIST and child GET"
        );
        assert_request_line(
            &state.requests[0].0,
            "GET",
            "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs",
            &[("limit", "1000")],
        );
        assert_eq!(
            state.requests[3].0,
            "GET /apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs/child HTTP/1.1"
        );
        assert!(!state.requests.iter().any(|r| r.0.starts_with("PATCH ")));
    }
}

#[test]
fn direct_name_and_saved_name_resolve_the_current_identity() {
    for saved in [false, true] {
        let mut state = State::default();
        state
            .jobs
            .insert("run".into(), job("run", "current", "Running"));
        let cluster = Cluster::new(state);
        std::fs::write(
            cluster.root.path().join("last.json"),
            json!({"job_id":"run","namespace":"bench","kind":"AIPerfJob"}).to_string(),
        )
        .unwrap();
        let args = if saved {
            vec!["kube", "cancel"]
        } else {
            vec![
                "kube", "cancel", "--job-id", "run", "--kind", "job", "-n", "bench",
            ]
        };
        let output = cluster.run(&args);
        assert!(output.status.success(), "{output:?}");
        let response: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(response["metadata"]["uid"], "current");
        let state = cluster.state.lock().unwrap();
        assert_eq!(
            state.requests.len(),
            3,
            "resolve GET, cancellation GET, then PATCH"
        );
        assert!(state.requests[0].0.starts_with("GET "));
        assert!(state.requests[1].0.starts_with("GET "));
        assert_request_line(
            &state.requests[2].0,
            "PATCH",
            "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs/run",
            &[],
        );
        assert_eq!(
            state.requests[2].1,
            json!({"metadata":{"resourceVersion":"10"},"spec":{"cancel":true}})
        );
    }
}

#[test]
fn cleanup_terminal_replacement_refuses_delete_and_reports_partial_progress() {
    let mut state = State::default();
    for name in ["a-done", "b-replaced", "c-later"] {
        state.jobs.insert(name.into(), job(name, name, "Completed"));
    }
    state.replace_after_inventory = Some("b-replaced".into());
    let cluster = Cluster::new(state);
    let record = json!({"job_id":"b-replaced","namespace":"bench","kind":"AIPerfJob"}).to_string();
    std::fs::write(cluster.root.path().join("last.json"), &record).unwrap();
    let output = cluster.run(&["kube", "cleanup", "--force", "-n", "bench"]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Deleted AIPerfJob a-done"), "{stdout}");
    assert!(stdout.contains("Deleted AIPerfJob c-later"), "{stdout}");
    assert!(
        stdout.contains("Skipped AIPerfJob b-replaced: Replaced"),
        "{stdout}"
    );
    assert!(stdout.contains("Removed 2 benchmark(s)"), "{stdout}");
    assert!(
        stdout.contains("Skipped 1 changed or unverifiable benchmark(s); failed 0"),
        "{stdout}"
    );
    assert!(!stdout.contains("Deleted AIPerfJob b-replaced"), "{stdout}");
    let state = cluster.state.lock().unwrap();
    assert_eq!(state.deleted, ["a-done", "c-later"]);
    assert_eq!(state.jobs["b-replaced"]["metadata"]["uid"], "replacement");
    assert!(state.requests.iter().all(|(request, _)| {
        !request.starts_with("DELETE ") || !request.contains("/b-replaced ")
    }));
    assert_eq!(
        std::fs::read_to_string(cluster.root.path().join("last.json")).unwrap(),
        record
    );
}

#[test]
fn cleanup_replacement_after_cancel_is_not_deleted() {
    let mut state = State {
        replace_after_cancel: true,
        ..Default::default()
    };
    state
        .jobs
        .insert("run".into(), job("run", "selected", "Running"));
    let cluster = Cluster::new(state);
    let output = cluster.run(&["kube", "cleanup", "--all", "--force", "-n", "bench"]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("Skipped AIPerfJob run: Replaced"),
        "{stdout}"
    );
    assert!(stdout.contains("Removed 0 benchmark(s)"), "{stdout}");
    let state = cluster.state.lock().unwrap();
    assert!(state.deleted.is_empty());
    assert!(!state.requests.iter().any(|r| r.0.starts_with("DELETE ")));
    let patch = &state
        .requests
        .iter()
        .find(|r| r.0.starts_with("PATCH "))
        .unwrap()
        .1;
    assert_eq!(
        patch,
        &json!([
            {"op":"test","path":"/metadata/uid","value":"selected"},
            {"op":"test","path":"/metadata/resourceVersion","value":"10"},
            {"op":"add","path":"/spec/cancel","value":true}
        ])
    );
    assert_eq!(state.jobs["run"]["metadata"]["uid"], "replacement");
}

#[test]
fn cleanup_delete_rebases_version_after_its_own_cancel() {
    let mut state = State::default();
    state
        .jobs
        .insert("run".into(), job("run", "selected", "Running"));
    let cluster = Cluster::new(state);
    let output = cluster.run(&["kube", "cleanup", "--all", "--force", "-n", "bench"]);
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("Removed 1 benchmark(s)"));
    let state = cluster.state.lock().unwrap();
    assert_eq!(state.deleted, ["run"]);
    assert_eq!(
        state
            .requests
            .iter()
            .find(|r| r.0.starts_with("DELETE "))
            .unwrap()
            .1["preconditions"],
        json!({"uid":"selected","resourceVersion":"11"})
    );
}

#[cfg(target_os = "linux")]
#[test]
fn cleanup_confirmation_does_not_authorize_the_post_inventory_replacement() {
    let mut state = State::default();
    state
        .jobs
        .insert("run".into(), job("run", "selected", "Completed"));
    state.replace_after_inventory = Some("run".into());
    let cluster = Cluster::new(state);
    let binary = crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"));
    let mut command = Command::new("/usr/bin/script");
    command
        .args([
            "-qec",
            &format!("'{binary}' kube cleanup -n bench"),
            "/dev/null",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cluster.configure(&mut command);
    let mut child = command.spawn().unwrap();
    child.stdin.take().unwrap().write_all(b"yes\n").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Remove 1 benchmark(s)"), "{output:?}");
    assert!(
        stdout.contains("Skipped AIPerfJob run: Replaced"),
        "{stdout}"
    );
    assert!(stdout.contains("Removed 0 benchmark(s)"), "{stdout}");
    let state = cluster.state.lock().unwrap();
    assert!(state.deleted.is_empty());
    assert!(!state.requests.iter().any(|r| r.0.starts_with("DELETE ")));
}
