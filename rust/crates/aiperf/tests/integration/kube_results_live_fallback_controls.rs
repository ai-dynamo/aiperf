// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract controls for the results server's live-CR versus archive handling of
//! `AIPerfSweep` routes, measured against the current Python operator
//! (`operator/routers/sweeps.py` at da03753e8204471d88478e760821ea9bc168e235).
//!
//! The Python routes fall back to the archive only on a true Kubernetes 404 and
//! surface every other apiserver failure; its sweep config route merges the live
//! CR with the archive (`find_any_sweep`) and redacts the result. The native
//! routes read the live CR with `.ok()`, so any error (a 500, a timeout, an RBAC
//! denial) is indistinguishable from "reaped" and serves a stale archive or a
//! false 404, and the native config route is archive-only.
//!
//! Each control runs the real `aiperf --kube-results-server` role against a stub
//! apiserver reached through `KUBECONFIG`, over a fixture results root, and reads
//! only the HTTP answer. Credential canaries are inert fixture strings.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

const NAMESPACE: &str = "bench";
const SWEEP: &str = "sw";

/// How the stub apiserver answers `GET .../aiperfsweeps/sw`.
#[derive(Clone)]
enum SweepCr {
    /// A true Kubernetes 404.
    Missing,
    /// A 500 `Status`: a failure that says nothing about whether the CR exists.
    ServerError,
    /// The live CR.
    Present(Value),
}

fn status_body(code: u16, reason: &str) -> String {
    json!({"kind": "Status", "apiVersion": "v1", "status": "Failure", "reason": reason,
           "code": code})
    .to_string()
}

fn live_sweep(spec: Value) -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfSweep",
        "metadata": {"name": SWEEP, "namespace": NAMESPACE, "uid": "live-uid",
                     "resourceVersion": "1"},
        "spec": spec,
        "status": {"phase": "Running"},
    })
}

/// How the stub answers the other live reads.
#[derive(Clone, Copy, Default)]
struct StubFaults {
    /// `GET .../aiperfjobs/<name>`: a 500 `Status`.
    job_get_error: bool,
    /// `GET .../aiperfjobs/<name>`: the connection is closed with no response.
    job_get_hang_up: bool,
    /// `GET .../aiperfjobs?labelSelector=...` (the sweep's child list): a 500.
    child_list_error: bool,
}

/// Serve the sweep CR as `mode` says and empty lists for the child CRs and pods.
fn stub_apiserver(mode: SweepCr) -> String {
    stub_apiserver_with(mode, StubFaults::default())
}

fn stub_apiserver_with(mode: SweepCr, faults: StubFaults) -> String {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind stub apiserver");
    let address = listener.local_addr().expect("stub address");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut raw = Vec::new();
            let mut buffer = [0_u8; 4096];
            while !raw.windows(4).any(|window| window == b"\r\n\r\n") {
                match stream.read(&mut buffer) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => raw.extend_from_slice(&buffer[..read]),
                }
            }
            let head = String::from_utf8_lossy(&raw).into_owned();
            let mut request_line = head.lines().next().unwrap_or_default().split_whitespace();
            let (method, path) = (
                request_line.next().unwrap_or_default(),
                request_line.next().unwrap_or_default(),
            );
            let is_job_get = path.contains("/aiperfjobs/");
            if is_job_get && faults.job_get_hang_up {
                continue;
            }
            let (status, body) = if method != "GET" {
                ("404 Not Found", status_body(404, "NotFound"))
            } else if path.contains("/aiperfsweeps/") {
                match &mode {
                    SweepCr::Missing => ("404 Not Found", status_body(404, "NotFound")),
                    SweepCr::ServerError => (
                        "500 Internal Server Error",
                        status_body(500, "InternalError"),
                    ),
                    SweepCr::Present(object) => ("200 OK", object.to_string()),
                }
            } else if (is_job_get && faults.job_get_error)
                || (path.contains("/aiperfjobs") && faults.child_list_error)
            {
                (
                    "500 Internal Server Error",
                    status_body(500, "InternalError"),
                )
            } else if path.contains("/aiperfjobs") {
                (
                    "200 OK",
                    json!({"apiVersion": "aiperf.nvidia.com/v1alpha1",
                           "kind": "AIPerfJobList", "metadata": {"resourceVersion": "1"},
                           "items": []})
                    .to_string(),
                )
            } else if path.contains("/pods") {
                (
                    "200 OK",
                    json!({"apiVersion": "v1", "kind": "PodList",
                           "metadata": {"resourceVersion": "1"}, "items": []})
                    .to_string(),
                )
            } else {
                ("404 Not Found", status_body(404, "NotFound"))
            };
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    format!("http://{address}")
}

struct Server {
    child: Child,
    port: u16,
    _kubeconfig: tempfile::TempDir,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn http_get(port: u16, path: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect results server");
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .expect("set read timeout");
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
    )
    .expect("write request");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read response");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").expect("header/body split");
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .expect("numeric status");
    (status, body.to_owned())
}

impl Server {
    fn spawn(results: &Path, apiserver: &str) -> Self {
        let kubeconfig = tempfile::tempdir().expect("kubeconfig directory");
        let config = kubeconfig.path().join("kubeconfig.yaml");
        fs::write(
            &config,
            format!(
                "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: {apiserver}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
            ),
        )
        .expect("write kubeconfig");
        let port = TcpListener::bind(("127.0.0.1", 0))
            .expect("bind probe listener")
            .local_addr()
            .expect("probe address")
            .port();
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .arg("--kube-results-server")
            .env("AIPERF_PRIVATE_ROLE_PORT", port.to_string())
            .env("AIPERF_RESULTS_DIR", results)
            .env("KUBECONFIG", &config)
            .env("NO_PROXY", "*")
            // The stub is this test's loopback peer, never an ambient proxy.
            .env_remove("HTTP_PROXY")
            .env_remove("HTTPS_PROXY")
            .env_remove("ALL_PROXY")
            .env_remove("http_proxy")
            .env_remove("https_proxy")
            .env_remove("all_proxy")
            .env_remove("KUBERNETES_SERVICE_HOST")
            .env_remove("KUBERNETES_SERVICE_PORT")
            .env_remove("AIPERF_DASHBOARD_PORT")
            .env_remove("AIPERF_DASHBOARD_PROXY_ENABLED")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let child = command.spawn().expect("spawn results server");
        let server = Self {
            child,
            port,
            _kubeconfig: kubeconfig,
        };
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                let (status, body) = http_get(port, "/healthz");
                if status == 200 && body == r#"{"status":"ok"}"# {
                    return server;
                }
            }
            assert!(Instant::now() < deadline, "results server did not bind");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn get(&self, path: &str) -> (u16, String) {
        http_get(self.port, path)
    }
}

/// An archived harvest of the sweep from an earlier incarnation.
fn archived_incarnation(root: &Path, epoch: &str, spec: &Value) {
    let epoch_dir = root.join(NAMESPACE).join("sweeps").join(SWEEP).join(epoch);
    fs::create_dir_all(&epoch_dir).expect("create sweep epoch directory");
    fs::write(
        epoch_dir.join("aggregate.json"),
        json!({"phase": "Succeeded", "specSnapshot": spec}).to_string(),
    )
    .expect("write aggregate");
    fs::write(epoch_dir.join(".aiperf_results_ready.json"), "{}").expect("write ready marker");
    fs::write(
        root.join(NAMESPACE)
            .join("sweeps")
            .join(SWEEP)
            .join("latest.txt"),
        epoch,
    )
    .expect("write latest pointer");
}

/// Only a true 404 means "the CR is gone, answer from the archive". A 500 says
/// nothing about whether the CR exists, so detail, cells, children and the live
/// view must surface it (a 5xx) instead of a stale archive or a false 404.
#[test]
fn a_non_404_live_sweep_error_is_surfaced_not_masked_by_the_archive() {
    let root = tempfile::tempdir().expect("results root");
    let server = Server::spawn(root.path(), &stub_apiserver(SweepCr::ServerError));
    for suffix in ["", "/cells", "/children", "/live-view"] {
        let path = format!("/api/v1/sweeps/{NAMESPACE}/{SWEEP}{suffix}");
        let (status, body) = server.get(&path);
        assert!(
            (500..=599).contains(&status),
            "{path}: a 500 from the apiserver was answered {status} instead of being \
             surfaced: {body}"
        );
    }
}

/// Neighbour: a true 404 with nothing archived is still the oracle's 404, so a
/// fix cannot pass by turning every missing sweep into a 5xx.
#[test]
fn a_true_404_live_sweep_with_no_archive_stays_a_404() {
    let root = tempfile::tempdir().expect("results root");
    let server = Server::spawn(root.path(), &stub_apiserver(SweepCr::Missing));
    let (status, body) = server.get(&format!("/api/v1/sweeps/{NAMESPACE}/{SWEEP}"));
    assert_eq!(status, 404, "{body}");
}

#[test]
fn live_sweep_config_precedes_old_archive_and_redacts_the_whole_spec() {
    for has_archive in [false, true] {
        let root = tempfile::tempdir().unwrap();
        if has_archive {
            archived_incarnation(
                root.path(),
                "1777472200",
                &json!({
                    "benchmark": {"model": "old-model", "endpoint": {"urls": ["http://old.example"]}}
                }),
            );
        }
        let spec = json!({"benchmark": {
            "model": "live-model",
            "endpoint": {
                "apiKey": "live-api-key-canary",
                "urls": ["https://user:live-userinfo-canary@live.example/v1?token=live-query-canary"],
                "extra": {"temperature": 0.25, "metadata": {"auth_token": "live-nested-canary"}}
            },
            "serverMetrics": {"urls": ["https://user:live-scrape-canary@metrics.example/metrics"]},
            "otel": {"metricsUrl": "https://collector.example/v1?token=live-exporter-canary"}
        }});
        let server = Server::spawn(
            root.path(),
            &stub_apiserver(SweepCr::Present(live_sweep(spec))),
        );
        let path = format!("/api/v1/sweeps/{NAMESPACE}/{SWEEP}/config");
        let (status, raw) = server.get(&path);
        assert_eq!(status, 200, "{raw}");
        for canary in [
            "live-api-key-canary",
            "live-userinfo-canary",
            "live-query-canary",
            "live-nested-canary",
            "live-scrape-canary",
            "live-exporter-canary",
        ] {
            assert!(
                !raw.contains(canary),
                "raw spec JSON leaked synthetic {canary}"
            );
        }
        assert!(!raw.contains("old.example"));
        let body: Value = serde_json::from_str(&raw).expect("live config raw HTTP JSON");
        assert_eq!(body["kind"], "AIPerfSweep");
        assert_eq!(body["metadata"]["name"], SWEEP);
        assert_eq!(body["spec"]["benchmark"]["model"], "live-model");
        assert_eq!(
            body["spec"]["benchmark"]["endpoint"]["extra"]["temperature"],
            0.25
        );
        if has_archive {
            let (status, raw) = server.get(&format!("{path}?epoch=1777472200"));
            assert_eq!(status, 200, "{raw}");
            let body: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(body["spec"]["benchmark"]["model"], "old-model");
            assert!(!raw.contains("live.example"));
        }
    }
}

#[test]
fn sweep_config_uses_archive_only_for_true_absence_or_an_explicit_epoch() {
    let root = tempfile::tempdir().unwrap();
    archived_incarnation(
        root.path(),
        "1777472201",
        &json!({"benchmark": {
            "model": "archived-model",
            "endpoint": {"apiKey": "archive-key-canary", "urls": ["http://archived.example"]}
        }}),
    );
    let path = format!("/api/v1/sweeps/{NAMESPACE}/{SWEEP}/config");
    let failing = Server::spawn(root.path(), &stub_apiserver(SweepCr::ServerError));
    let (status, raw) = failing.get(&path);
    assert!((500..=599).contains(&status), "{raw}");
    assert!(!raw.contains("archived-model"));
    let (status, raw) = failing.get(&format!("{path}?epoch=1777472201"));
    assert_eq!(status, 200, "{raw}");
    assert!(!raw.contains("archive-key-canary"));
    assert_eq!(
        serde_json::from_str::<Value>(&raw).unwrap()["spec"]["benchmark"]["model"],
        "archived-model"
    );
    let missing = Server::spawn(root.path(), &stub_apiserver(SweepCr::Missing));
    let (status, raw) = missing.get(&path);
    assert_eq!(status, 200, "{raw}");
    assert!(!raw.contains("archive-key-canary"));
    assert_eq!(
        serde_json::from_str::<Value>(&raw).unwrap()["spec"]["benchmark"]["model"],
        "archived-model"
    );
    let empty = tempfile::tempdir().unwrap();
    let absent = Server::spawn(empty.path(), &stub_apiserver(SweepCr::Missing));
    assert_eq!(absent.get(&path).0, 404);
}

/// A live sweep that has no archive yet (still running) has a config: Python
/// merges the live CR spec with the archive. The native config route is
/// archive-only, so it answers 404.
#[test]
fn a_live_only_sweep_serves_its_config_from_the_live_cr() {
    let root = tempfile::tempdir().expect("results root");
    let spec = json!({"benchmark": {"model": "live-model",
                                    "endpoint": {"urls": ["http://live.example:8000"]}}});
    let server = Server::spawn(
        root.path(),
        &stub_apiserver(SweepCr::Present(live_sweep(spec))),
    );
    let (status, body) = server.get(&format!("/api/v1/sweeps/{NAMESPACE}/{SWEEP}/config"));
    assert_eq!(status, 200, "a running sweep has no archive yet: {body}");
    let document: Value = serde_json::from_str(&body).expect("config JSON");
    assert_eq!(
        document["spec"]["benchmark"]["model"], "live-model",
        "{body}"
    );
}

/// After a rerun the archive still holds the previous incarnation's snapshot
/// while the live CR carries the current spec. The config without an epoch must
/// describe the current sweep, not the prior one.
#[test]
fn the_config_prefers_the_live_cr_over_a_prior_incarnations_archive() {
    let root = tempfile::tempdir().expect("results root");
    archived_incarnation(
        root.path(),
        "1777472200",
        &json!({"benchmark": {"model": "old-model",
                              "endpoint": {"urls": ["http://old.example:8000"]}}}),
    );
    let live = json!({"benchmark": {"model": "new-model",
                                    "endpoint": {"urls": ["http://new.example:8000"]}}});
    let server = Server::spawn(
        root.path(),
        &stub_apiserver(SweepCr::Present(live_sweep(live))),
    );
    let (status, body) = server.get(&format!("/api/v1/sweeps/{NAMESPACE}/{SWEEP}/config"));
    assert_eq!(status, 200, "{body}");
    assert!(
        body.contains("new.example") && !body.contains("old.example"),
        "the config served the prior incarnation's archived spec: {body}"
    );
}

/// The live CR spec is tenant-authored and can carry credentials; whatever the
/// config route serves from it must be redacted.
#[test]
fn the_live_config_is_redacted() {
    let root = tempfile::tempdir().expect("results root");
    let spec = json!({"benchmark": {"model": "m", "endpoint": {
        "apiKey": "live-api-key-canary",
        "urls": ["https://user:live-userinfo-canary@api.example/v1?token=live-query-canary"],
    }}});
    let server = Server::spawn(
        root.path(),
        &stub_apiserver(SweepCr::Present(live_sweep(spec))),
    );
    let (status, body) = server.get(&format!("/api/v1/sweeps/{NAMESPACE}/{SWEEP}/config"));
    assert_eq!(status, 200, "{body}");
    for canary in [
        "live-api-key-canary",
        "live-userinfo-canary",
        "live-query-canary",
    ] {
        assert!(
            !body.contains(canary),
            "the live config leaked {canary}: {body}"
        );
    }
}

/// The job routes read the live AIPerfJob the same way: a 500 from the apiserver
/// is not "the job is gone", so detail, epochs and config must surface it rather
/// than fall back to the archive or a false 404.
#[test]
fn a_non_404_live_job_error_is_surfaced_not_masked_by_the_archive() {
    let root = tempfile::tempdir().expect("results root");
    let faults = StubFaults {
        job_get_error: true,
        ..StubFaults::default()
    };
    let server = Server::spawn(root.path(), &stub_apiserver_with(SweepCr::Missing, faults));
    for suffix in ["", "/epochs", "/config"] {
        let path = format!("/api/v1/jobs/{NAMESPACE}/jb{suffix}");
        let (status, body) = server.get(&path);
        assert!(
            (500..=599).contains(&status),
            "{path}: a 500 from the apiserver was answered {status}: {body}"
        );
    }
}

/// A failed child-AIPerfJob list is not an empty list. With the sweep CR live
/// and the child list failing, cells, children and detail must not publish live
/// views that look complete but contain no children.
#[test]
fn a_failed_child_list_does_not_publish_empty_live_cells() {
    let root = tempfile::tempdir().expect("results root");
    let faults = StubFaults {
        child_list_error: true,
        ..StubFaults::default()
    };
    let spec = json!({"benchmark": {"model": "m"}});
    let server = Server::spawn(
        root.path(),
        &stub_apiserver_with(SweepCr::Present(live_sweep(spec)), faults),
    );
    for suffix in ["", "/cells", "/children"] {
        let path = format!("/api/v1/sweeps/{NAMESPACE}/{SWEEP}{suffix}");
        let (status, body) = server.get(&path);
        assert!(
            (500..=599).contains(&status),
            "{path}: a failed child list produced {status} instead of an error: {body}"
        );
    }
}

/// An apiserver that gives no response at all is unavailable: 503. (An explicit
/// apiserver 500 may stay a 500; the oracle's incidental Starlette 500 for a
/// transport failure is not emulated.)
#[test]
fn a_live_read_with_no_apiserver_response_is_a_503() {
    let root = tempfile::tempdir().expect("results root");
    let faults = StubFaults {
        job_get_hang_up: true,
        ..StubFaults::default()
    };
    let server = Server::spawn(root.path(), &stub_apiserver_with(SweepCr::Missing, faults));
    let (status, body) = server.get(&format!("/api/v1/jobs/{NAMESPACE}/jb"));
    assert_eq!(status, 503, "{body}");
}
