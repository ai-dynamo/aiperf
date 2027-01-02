// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf kube debug` readiness and node-pressure labels through the real
//! binary against a stub API server. A Running pod whose `Ready` condition is
//! missing or `Unknown` is `readiness_unknown`, a node whose pressure
//! conditions are missing or `Unknown` is `unknown`; neither may be counted as
//! a genuine failure or presented as healthy. Terminal phases outrank
//! `Ready=False`, and text output keeps indeterminate pods visible. The raw
//! stdout of both output modes is inspected.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output};

const NOT_FOUND: &str = r#"{"kind":"Status","apiVersion":"v1","status":"Failure","message":"not found","reason":"NotFound","code":404}"#;

fn running_pod(name: &str, ready: Option<&str>) -> serde_json::Value {
    let mut status = serde_json::json!({"phase": "Running"});
    if let Some(ready) = ready {
        status["conditions"] = serde_json::json!([{"type": "Ready", "status": ready}]);
    }
    serde_json::json!({
        "metadata": {"name": name, "namespace": "bench"},
        "status": status
    })
}

fn terminal_pod(name: &str, phase: &str) -> serde_json::Value {
    serde_json::json!({
        "metadata": {
            "name": name,
            "namespace": "bench",
            "annotations": {"apiToken": "terminal-secret-do-not-emit"}
        },
        "spec": {"containers": [{"name": "worker"}]},
        "status": {
            "phase": phase,
            "conditions": [{
                "type": "Ready",
                "status": "False",
                "reason": "PodCompleted"
            }]
        }
    })
}

fn unknown_pod(name: &str) -> serde_json::Value {
    serde_json::json!({
        "metadata": {"name": name, "namespace": "bench"},
        "spec": {"containers": [{"name": "worker"}]},
        "status": {}
    })
}

fn node(name: &str, pressures: &[(&str, &str)]) -> serde_json::Value {
    let conditions: Vec<_> = pressures
        .iter()
        .map(|(kind, status)| serde_json::json!({"type": kind, "status": status}))
        .collect();
    serde_json::json!({
        "metadata": {"name": name},
        "status": {"conditions": conditions}
    })
}

/// Three Running pods that must not count as failures: Ready, Ready=Unknown
/// and no Ready condition at all.
fn non_failing_pods() -> Vec<serde_json::Value> {
    vec![
        running_pod("ready-0", Some("True")),
        running_pod("unknown-0", Some("Unknown")),
        running_pod("bare-0", None),
    ]
}

/// The non-failing pods plus one pod whose Ready condition is False.
fn pods_with_one_probe_failure() -> Vec<serde_json::Value> {
    let mut pods = non_failing_pods();
    pods.push(running_pod("probe-0", Some("False")));
    pods
}

/// Run `aiperf kube debug -n bench <args>` against a stub API server that
/// lists `pods`, three nodes (no pressure, Unknown pressure, concrete
/// pressure) and one Running AIPerfJob, and reports no events, sweeps or
/// direct JobSets.
fn run_debug(pods: Vec<serde_json::Value>, args: &[&str]) -> Output {
    let list = |kind: &str, items: Vec<serde_json::Value>| {
        serde_json::json!({"apiVersion": "v1", "kind": kind, "metadata": {}, "items": items})
            .to_string()
    };
    let jobs = list(
        "AIPerfJobList",
        vec![serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "metadata": {"name": "live-job", "namespace": "bench", "uid": "u1"},
            "status": {"phase": "Running"}
        })],
    );
    let sweeps = list("AIPerfSweepList", Vec::new());
    let jobsets = list("JobSetList", Vec::new());
    let events = list("EventList", Vec::new());
    let pods = list("PodList", pods);
    let nodes = list(
        "NodeList",
        vec![
            node(
                "calm-node",
                &[
                    ("MemoryPressure", "False"),
                    ("DiskPressure", "False"),
                    ("PIDPressure", "False"),
                ],
            ),
            node(
                "unknown-node",
                &[
                    ("MemoryPressure", "False"),
                    ("DiskPressure", "Unknown"),
                    ("PIDPressure", "False"),
                ],
            ),
            node(
                "pressured-node",
                &[("MemoryPressure", "Unknown"), ("DiskPressure", "True")],
            ),
        ],
    );
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub apiserver");
    let address = listener.local_addr().expect("stub apiserver address");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut buffer = [0_u8; 8192];
            let count = stream.read(&mut buffer).unwrap_or(0);
            let request = String::from_utf8_lossy(&buffer[..count]);
            let path = request.split_whitespace().nth(1).unwrap_or("");
            let route = path.split('?').next().unwrap_or("");
            let (status, body) = if route.ends_with("/log") {
                ("200 OK", "terminal-log")
            } else {
                match route.rsplit('/').next() {
                    Some("aiperfjobs") => ("200 OK", jobs.as_str()),
                    Some("aiperfsweeps") => ("200 OK", sweeps.as_str()),
                    Some("jobsets") => ("200 OK", jobsets.as_str()),
                    Some("pods") => ("200 OK", pods.as_str()),
                    Some("events") => ("200 OK", events.as_str()),
                    Some("nodes") => ("200 OK", nodes.as_str()),
                    _ => ("404 Not Found", NOT_FOUND),
                }
            };
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    let home = tempfile::tempdir().expect("create kubeconfig directory");
    let config = home.path().join("kubeconfig");
    std::fs::write(
        &config,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: http://{address}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\n    namespace: bench\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
        ),
    )
    .expect("write stub kubeconfig");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(["kube", "debug", "-n", "bench"])
        .args(args)
        .env("KUBECONFIG", &config)
        .env("HOME", home.path());
    for name in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "KUBERNETES_SERVICE_HOST",
        "KUBERNETES_SERVICE_PORT",
    ] {
        command.env_remove(name);
    }
    command.output().expect("run native aiperf binary")
}

fn stdout_of(output: &Output) -> String {
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout.clone()).expect("kube debug stdout is UTF-8")
}

/// Unknown readiness is neither healthy nor a failure: the raw text summary
/// reports zero classified failures for Ready, Ready=Unknown and
/// missing-Ready pods.
#[test]
fn debug_text_does_not_count_unknown_readiness_as_a_failure() {
    let stdout = stdout_of(&run_debug(non_failing_pods(), &[]));
    assert_eq!(
        stdout,
        "diagnostics: pods=3 events=0 nodes=3\n\
         diagnostics: jobsets=0 logs=0 classified_failures=0 indeterminate=2\n\
         AIPerfJob live-job phase=Running classification=active\n"
    );
}

/// A genuine probe failure is still counted next to unknown-readiness pods.
#[test]
fn debug_text_counts_only_the_genuine_failure_beside_unknown_readiness() {
    let stdout = stdout_of(&run_debug(pods_with_one_probe_failure(), &[]));
    assert_eq!(
        stdout,
        "diagnostics: pods=4 events=0 nodes=3\n\
         diagnostics: jobsets=0 logs=0 classified_failures=1 indeterminate=2\n\
         AIPerfJob live-job phase=Running classification=active\n"
    );
}

/// The JSON snapshot carries the new `readiness_unknown` pod label and the
/// node-pressure `unknown` label beside the existing values.
#[test]
fn debug_json_labels_unknown_readiness_and_node_pressure() {
    let stdout = stdout_of(&run_debug(pods_with_one_probe_failure(), &["-o", "json"]));
    let document: serde_json::Value =
        serde_json::from_str(&stdout).expect("kube debug -o json emits one JSON document");
    let labels = |key: &str, label: &str| -> Vec<(String, String)> {
        document["evidence"][key]
            .as_array()
            .unwrap_or_else(|| panic!("evidence.{key} must be an array: {stdout}"))
            .iter()
            .map(|item| {
                (
                    item["metadata"]["name"].as_str().unwrap_or("").to_owned(),
                    item[label].as_str().unwrap_or("").to_owned(),
                )
            })
            .collect()
    };
    let pair = |name: &str, label: &str| (name.to_owned(), label.to_owned());
    assert_eq!(
        labels("pods", "failure_classification"),
        vec![
            pair("ready-0", "running"),
            pair("unknown-0", "readiness_unknown"),
            pair("bare-0", "readiness_unknown"),
            pair("probe-0", "probe_unhealthy"),
        ],
        "{stdout}"
    );
    assert_eq!(
        labels("nodes", "pressure_classification"),
        vec![
            pair("calm-node", "none"),
            pair("unknown-node", "unknown"),
            pair("pressured-node", "DiskPressure"),
        ],
        "{stdout}"
    );
}

/// Terminal readiness retains the terminal phase, the indeterminate total is
/// visible in text, and the real JSON path returns logs without leaking a
/// credential-bearing annotation after the shared redaction seam.
#[test]
fn debug_terminal_readiness_and_indeterminate_reach_text_and_redacted_json() {
    let pods = || {
        vec![
            terminal_pod("done-0", "Succeeded"),
            terminal_pod("failed-0", "Failed"),
            unknown_pod("unknown-phase-0"),
        ]
    };
    let stdout = stdout_of(&run_debug(pods(), &[]));
    assert_eq!(
        stdout,
        "diagnostics: pods=3 events=0 nodes=3\n\
         diagnostics: jobsets=0 logs=3 classified_failures=1 indeterminate=1\n\
         AIPerfJob live-job phase=Running classification=active\n"
    );

    let stdout = stdout_of(&run_debug(pods(), &["--output", "json"]));
    let document: serde_json::Value =
        serde_json::from_str(&stdout).expect("kube debug --output json emits one JSON document");
    let pods = document["evidence"]["pods"]
        .as_array()
        .expect("evidence.pods must be an array");
    assert_eq!(pods.len(), 3, "{stdout}");
    for (pod, classification) in pods.iter().zip(["succeeded", "failed", "unknown"]) {
        assert_eq!(pod["failure_classification"], classification, "{stdout}");
        assert_eq!(pod["logs"][0]["container"], "worker", "{stdout}");
        assert_eq!(pod["logs"][0]["log"], "terminal-log", "{stdout}");
    }
    assert_eq!(
        pods[0]["metadata"]["annotations"]["apiToken"], "<redacted>",
        "{stdout}"
    );
    assert_eq!(
        document["evidence"]["nodes"][0]["pressure_classification"], "none",
        "{stdout}"
    );
    assert!(!stdout.contains("terminal-secret-do-not-emit"), "{stdout}");
}
