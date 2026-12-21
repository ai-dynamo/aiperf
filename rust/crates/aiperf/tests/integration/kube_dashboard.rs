// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf kube dashboard` startup against a stub apiserver.
//!
//! The command announces an auto-detected non-default operator namespace and
//! then blocks forever in the port-forward accept loop, so the only way to
//! observe the announcement is to spawn the binary, read its stdout until the
//! listener is reported, and then kill it. `collect_until` is that
//! spawn-plus-timeout harness: it never waits unbounded, and a child that
//! exits early is reported through its captured stderr rather than hanging.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const OPERATOR_SERVICE: &str = "aiperf-operator";
const RESULTS_PORT: u16 = 8080;

/// The line `forward_dashboard` prints once the loopback listener is bound.
const AVAILABLE: &str = "Dashboard available at";

struct Stub {
    stop: Arc<AtomicBool>,
    requests: Arc<Mutex<Vec<String>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Stub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let result = worker.join();
            if !std::thread::panicking() {
                result.expect("stub apiserver worker");
            }
        }
    }
}

fn service_json(namespace: &str) -> String {
    serde_json::json!({
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": OPERATOR_SERVICE, "namespace": namespace},
        "spec": {
            "selector": {"app.kubernetes.io/name": "aiperf-operator"},
            "ports": [{"name": "results", "port": RESULTS_PORT, "targetPort": RESULTS_PORT}],
        },
    })
    .to_string()
}

fn service_list_json(namespace: &str) -> String {
    serde_json::json!({
        "apiVersion": "v1",
        "kind": "ServiceList",
        "metadata": {"resourceVersion": "1"},
        "items": [serde_json::from_str::<serde_json::Value>(&service_json(namespace)).unwrap()],
    })
    .to_string()
}

fn pod_list_json(namespace: &str) -> String {
    serde_json::json!({
        "apiVersion": "v1",
        "kind": "PodList",
        "metadata": {"resourceVersion": "1"},
        "items": [{
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": "aiperf-operator-0", "namespace": namespace},
            "spec": {"containers": [{
                "name": "results-server",
                "image": "operator:test",
                "ports": [{"name": "results", "containerPort": RESULTS_PORT}],
            }]},
            "status": {
                "phase": "Running",
                "conditions": [{"type": "Ready", "status": "True"}],
            },
        }],
    })
    .to_string()
}

/// A stub apiserver that resolves exactly one operator Service in `namespace`
/// and one ready pod backing it, so `forward_dashboard` reaches its listener.
fn stub_apiserver(namespace: &'static str) -> (String, Stub) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub apiserver");
    let address = listener.local_addr().expect("stub apiserver address");
    listener
        .set_nonblocking(true)
        .expect("nonblocking stub listener");
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop);
    let requests = Arc::new(Mutex::new(Vec::new()));
    let worker_requests = Arc::clone(&requests);
    let worker = std::thread::spawn(move || {
        while !worker_stop.load(Ordering::Relaxed) {
            let mut stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                }
                Err(error) => panic!("accept: {error}"),
            };
            // BSD/macOS can inherit nonblocking mode from the listener, which
            // would make the first `read` return `WouldBlock` and the stub
            // answer an empty request with a 404. The same hazard is handled
            // at `protocol_v2_duplex.rs:431-432`.
            stream
                .set_nonblocking(false)
                .expect("stub stream blocking mode");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("stub read timeout");
            let mut request = Vec::new();
            let mut buffer = [0_u8; 4096];
            while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                match stream.read(&mut buffer) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => request.extend_from_slice(&buffer[..read]),
                }
                if request.len() > 1 << 20 {
                    break;
                }
            }
            let text = String::from_utf8_lossy(&request);
            let target = text.split_whitespace().nth(1).unwrap_or("/").to_owned();
            let path = target
                .split('?')
                .next()
                .unwrap_or(target.as_str())
                .to_owned();
            worker_requests.lock().unwrap().push(target.clone());
            let body = if path == "/api/v1/services"
                || path == format!("/api/v1/namespaces/{namespace}/services")
            {
                service_list_json(namespace)
            } else if path == format!("/api/v1/namespaces/{namespace}/services/{OPERATOR_SERVICE}")
            {
                service_json(namespace)
            } else if path == format!("/api/v1/namespaces/{namespace}/pods") {
                pod_list_json(namespace)
            } else {
                let _ = write!(
                    stream,
                    "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                );
                continue;
            };
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    (
        format!("http://{address}"),
        Stub {
            stop,
            requests,
            worker: Some(worker),
        },
    )
}

/// A spawned dashboard child that is always killed, including on panic.
///
/// The fixture directories are held here rather than in `spawn_dashboard`:
/// `TempDir` deletes on drop, and the child is still running when that
/// function returns, so dropping them there would delete the kubeconfig out
/// from under a child that has not opened it yet.
struct Dashboard {
    child: Child,
    stderr: Arc<Mutex<String>>,
    stderr_worker: Option<std::thread::JoinHandle<()>>,
    _fixtures: Vec<tempfile::TempDir>,
}

impl Dashboard {
    /// Kill the child, reap it, and join the stderr reader, so the captured
    /// diagnostic is complete before the caller formats it.
    ///
    /// Joining is what makes the diagnostic trustworthy: the reader thread
    /// appends as lines arrive, but the last line can still be in flight when
    /// `collect_until` returns. Killing first closes the pipe, which ends the
    /// reader's loop, so the join cannot block on a live child.
    fn finish(&mut self) -> String {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(worker) = self.stderr_worker.take() {
            let _ = worker.join();
        }
        self.stderr.lock().unwrap().clone()
    }
}

impl Drop for Dashboard {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

fn spawn_dashboard(server: &str, extra: &[&str]) -> Dashboard {
    let directory = tempfile::tempdir().expect("create kubeconfig directory");
    let kubeconfig = directory.path().join("kubeconfig.yaml");
    std::fs::write(
        &kubeconfig,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: {server}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
        ),
    )
    .expect("write stub kubeconfig");
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(["kube", "dashboard", "--no-browser", "--port", "0"])
        .args(extra)
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env_remove("KUBERNETES_SERVICE_HOST")
        .env_remove("KUBERNETES_SERVICE_PORT")
        .env("PATH", empty_path.path())
        .env("KUBECONFIG", &kubeconfig)
        .env("NO_PROXY", "*")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Ambient `AIPERF_*` variables make the binary warn on stderr; the child
    // is hermetic so a warning can never be mistaken for the command's own
    // diagnostic.
    for (name, _) in std::env::vars() {
        if name.starts_with("AIPERF_") {
            command.env_remove(&name);
        }
    }
    for proxy in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        command.env_remove(proxy);
    }
    let mut child = command.spawn().expect("spawn native aiperf binary");
    let stderr = Arc::new(Mutex::new(String::new()));
    let sink = Arc::clone(&stderr);
    let mut pipe = child.stderr.take().expect("child stderr");
    // Append as lines arrive, not at EOF: the timeout case inspects the
    // diagnostic while the child is still alive, and `read_to_string` would
    // return nothing until the pipe closed.
    let stderr_worker = std::thread::spawn(move || {
        let mut reader = BufReader::new(&mut pipe);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => sink.lock().unwrap().push_str(&line),
            }
        }
    });
    Dashboard {
        child,
        stderr,
        stderr_worker: Some(stderr_worker),
        _fixtures: vec![directory, empty_path],
    }
}

/// Read stdout lines until `needle` appears or `deadline` elapses. Bounded by
/// construction: the child blocks in the accept loop forever, so an unbounded
/// read would hang the suite.
fn collect_until(dashboard: &mut Dashboard, needle: &str, deadline: Duration) -> Vec<String> {
    let stdout = dashboard.child.stdout.take().expect("child stdout");
    let (sender, receiver) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if sender.send(line).is_err() {
                break;
            }
        }
    });
    let mut lines = Vec::new();
    let start = Instant::now();
    while start.elapsed() < deadline {
        match receiver.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => {
                let done = line.contains(needle);
                lines.push(line);
                if done {
                    break;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    lines
}

#[test]
fn dashboard_announces_an_auto_detected_non_default_operator_namespace() {
    let (server, stub) = stub_apiserver("ops-team");
    let mut dashboard = spawn_dashboard(&server, &[]);
    let lines = collect_until(&mut dashboard, AVAILABLE, Duration::from_secs(60));
    let stderr = dashboard.finish();
    let stdout = lines.join("\n");
    assert!(
        stdout.contains("Dashboard available at"),
        "the dashboard never reported its listener; stdout={stdout:?} stderr={stderr:?} requests={:?}",
        stub.requests.lock().unwrap(),
    );
    let announcement = lines
        .iter()
        .position(|line| line.contains("Auto-detected operator namespace: ops-team"));
    let available = lines
        .iter()
        .position(|line| line.contains(AVAILABLE))
        .expect("listener line");
    let announcement = announcement.unwrap_or_else(|| {
        panic!("no namespace announcement before the port-forward loop; stdout={stdout:?}")
    });
    assert!(
        announcement < available,
        "the announcement must precede the blocking port-forward loop; stdout={stdout:?}"
    );
}

#[test]
fn dashboard_suppresses_the_announcement_for_an_explicit_operator_namespace() {
    let (server, _stub) = stub_apiserver("ops-team");
    let mut dashboard = spawn_dashboard(&server, &["--operator-namespace", "ops-team"]);
    let lines = collect_until(&mut dashboard, AVAILABLE, Duration::from_secs(60));
    let stderr = dashboard.finish();
    let stdout = lines.join("\n");
    assert!(
        stdout.contains(AVAILABLE),
        "the dashboard never reported its listener; stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        !stdout.contains("Auto-detected operator namespace"),
        "an explicit --operator-namespace must not be announced as auto-detected; stdout={stdout:?}"
    );
}

#[test]
fn dashboard_suppresses_the_announcement_for_the_default_operator_namespace() {
    // Mirrors `aiperf_kube::client::DEFAULT_OPERATOR_NAMESPACE`
    // (`aiperf_kube::client`), which this test binary does
    // not link against directly.
    let (server, _stub) = stub_apiserver("aiperf-system");
    let mut dashboard = spawn_dashboard(&server, &[]);
    let lines = collect_until(&mut dashboard, AVAILABLE, Duration::from_secs(60));
    let stderr = dashboard.finish();
    let stdout = lines.join("\n");
    assert!(
        stdout.contains(AVAILABLE),
        "the dashboard never reported its listener; stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        !stdout.contains("Auto-detected operator namespace"),
        "the chart's default namespace is not worth announcing; stdout={stdout:?}"
    );
}
