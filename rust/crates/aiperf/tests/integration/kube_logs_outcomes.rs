// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf kube logs` outcome lines through the real binary against a stub API
//! server: the `--output` summary, the absent-target error, and the
//! filter-matched-nothing messages, on the snapshot, `--follow` and `--output`
//! paths alike. The oracle serves every path from one reporter
//! (`src/aiperf/cli_commands/kube/logs.py:95-140,235-241` @ `a56e9873`), so
//! each case is driven through all the paths it applies to.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

const NOT_FOUND: &str = r#"{"kind":"Status","apiVersion":"v1","status":"Failure","message":"not found","reason":"NotFound","code":404}"#;

/// One pod of the job: its name, its single container, and that container's
/// log body.
struct StubPod {
    name: &'static str,
    container: &'static str,
    log: &'static str,
}

/// Run `aiperf kube logs <job_id> -n bench <args>` against a stub API server
/// that lists `pods` for the job label, serves each pod's log body, and reports
/// every AIPerfJob, AIPerfSweep and JobSet lookup as absent.
fn run_logs(job_id: &str, pods: &'static [StubPod], args: &[&str]) -> (Output, Vec<String>) {
    let mut items = Vec::new();
    for pod in pods {
        items.push(serde_json::json!({
            "metadata": {"name": pod.name, "namespace": "bench"},
            "spec": {"containers": [{"name": pod.container, "image": "test"}]}
        }));
    }
    let pod_list = serde_json::json!({"apiVersion": "v1", "kind": "PodList", "items": items});
    let pod_list = pod_list.to_string();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&requests);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut buffer = [0; 8192];
            let count = stream.read(&mut buffer).unwrap();
            let request = String::from_utf8_lossy(&buffer[..count]);
            let path = request.split_whitespace().nth(1).unwrap_or("").to_owned();
            recorded.lock().unwrap().push(path.clone());
            let log_pod = path
                .split("/pods/")
                .nth(1)
                .and_then(|rest| rest.split_once("/log"))
                .map(|(pod, _)| pod.to_owned());
            let (status, content_type, body) = if let Some(log_pod) = log_pod {
                let log = pods
                    .iter()
                    .find(|pod| pod.name == log_pod)
                    .map_or("", |pod| pod.log);
                ("200 OK", "text/plain", log.to_owned())
            } else if path.contains("/pods?") {
                ("200 OK", "application/json", pod_list.clone())
            } else {
                ("404 Not Found", "application/json", NOT_FOUND.to_owned())
            };
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    let home = tempfile::tempdir().unwrap();
    let config = home.path().join("kubeconfig");
    std::fs::write(&config, format!("apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: http://{address}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\n    namespace: bench\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n")).unwrap();
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(["kube", "logs", job_id, "-n", "bench"])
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
    let output = command.output().unwrap();
    let paths = requests.lock().unwrap().clone();
    (output, paths)
}

static TWO_PODS_ONE_SILENT: &[StubPod] = &[
    StubPod {
        name: "bench-run-0",
        container: "worker",
        log: "hello\n",
    },
    StubPod {
        name: "bench-run-1",
        container: "worker",
        log: "",
    },
];

static TWO_SILENT_PODS: &[StubPod] = &[
    StubPod {
        name: "bench-run-0",
        container: "worker",
        log: "",
    },
    StubPod {
        name: "bench-run-1",
        container: "worker",
        log: "",
    },
];

static ONE_WORKER_POD: &[StubPod] = &[StubPod {
    name: "bench-run-0",
    container: "worker",
    log: "hello\n",
}];

static NO_PODS: &[StubPod] = &[];

/// A partial dump names both the written and the matched pod counts
/// (`logs.py:130` @ `a56e9873`; `docs/kubernetes/logs.md` bulk dump), and the
/// silent pod leaves no file.
#[test]
fn output_dump_names_written_and_matched_pod_counts() {
    let output_dir = tempfile::tempdir().unwrap();
    let directory = output_dir.path().to_str().unwrap();
    let (output, _) = run_logs("bench-run", TWO_PODS_ONE_SILENT, &["-o", directory]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{stderr}");
    let logs = output_dir.path().join("logs");
    let expected = format!("Saved logs for 1 of 2 pod(s) to {}/\n", logs.display());
    assert!(
        stdout.contains(&expected),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(logs.join("bench-run-0.log").exists());
    assert!(!logs.join("bench-run-1.log").exists());
}

/// A dump that wrote nothing is a stderr warning, never a success line
/// (`logs.py:134-137` @ `a56e9873`).
#[test]
fn output_dump_that_wrote_nothing_warns_instead_of_claiming_a_save() {
    let output_dir = tempfile::tempdir().unwrap();
    let directory = output_dir.path().to_str().unwrap();
    let (output, _) = run_logs("bench-run", TWO_SILENT_PODS, &["-o", directory]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{stderr}");
    assert!(!stdout.contains("Saved logs"), "{stdout}");
    let expected = format!(
        "No logs written to {}/: none of the 2 matching pod(s) returned any output\n",
        output_dir.path().join("logs").display()
    );
    assert!(stderr.contains(&expected), "{stderr}");
}

/// An absent target fails naming the job, the namespace and the next action on
/// the snapshot, `--follow` and `--output` paths alike (`logs.py:111-113` @
/// `a56e9873`; `docs/kubernetes/logs.md` troubleshooting heading). `--follow`
/// does not print the bare `no matching pod/container targets` sentinel.
#[test]
fn absent_target_names_the_job_and_namespace_on_every_path() {
    let output_dir = tempfile::tempdir().unwrap();
    let directory = output_dir.path().to_str().unwrap();
    for args in [&[][..], &["--follow"][..], &["-o", directory][..]] {
        let (output, paths) = run_logs("typo-job", NO_PODS, args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(
            stderr.contains("No AIPerf job found with ID: typo-job (searched namespace bench)"),
            "{args:?}: {stderr}"
        );
        assert!(stderr.contains("aiperf kube list"), "{args:?}: {stderr}");
        assert!(
            !stderr.contains("no matching pod/container targets"),
            "{args:?}: {stderr}"
        );
        assert!(
            !paths.iter().any(|path| path.contains("/log")),
            "{args:?}: {paths:?}"
        );
    }
}

/// `--ignore-not-found` still turns an absent target into a quiet exit 0 on
/// every path.
#[test]
fn absent_target_with_ignore_not_found_exits_quietly_on_every_path() {
    let output_dir = tempfile::tempdir().unwrap();
    let directory = output_dir.path().to_str().unwrap();
    for args in [
        &["--ignore-not-found"][..],
        &["--follow", "--ignore-not-found"][..],
        &["-o", directory, "--ignore-not-found"][..],
    ] {
        let (output, _) = run_logs("typo-job", NO_PODS, args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(
            !stderr.contains("No AIPerf job found"),
            "{args:?}: {stderr}"
        );
    }
}

/// A container typo on a live job names the container filter, not the
/// garbage-collected case, and `--ignore-not-found` does not silence it: it
/// covers only an absent target (`logs.py:238-241` @ `a56e9873`;
/// `docs/kubernetes/logs.md` exit codes).
#[test]
fn container_typo_on_a_live_job_names_the_container_filter_on_every_path() {
    let output_dir = tempfile::tempdir().unwrap();
    let directory = output_dir.path().to_str().unwrap();
    for extra in [
        &[][..],
        &["--ignore-not-found"][..],
        &["--follow"][..],
        &["--follow", "--ignore-not-found"][..],
        &["-o", directory][..],
    ] {
        let mut args = vec!["--container", "wroker"];
        args.extend_from_slice(extra);
        let (output, paths) = run_logs("bench-run", ONE_WORKER_POD, &args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(
            stderr.contains("No matching containers found"),
            "{args:?}: {stderr}"
        );
        assert!(!stderr.contains("garbage-collected"), "{args:?}: {stderr}");
        assert!(
            !paths.iter().any(|path| path.contains("/log")),
            "{args:?}: {paths:?}"
        );
    }
}

/// Filtering is pod-first, so `--pod <typo> --container <valid>` names the pod
/// filter rather than sending the user to the container catalog.
#[test]
fn pod_typo_names_the_pod_filter_even_with_a_valid_container() {
    for extra in [&[][..], &["--follow"][..]] {
        let mut args = vec!["--pod", "wroker-0", "--container", "worker"];
        args.extend_from_slice(extra);
        let (output, _) = run_logs("bench-run", ONE_WORKER_POD, &args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(
            stderr.contains("No matching pods found"),
            "{args:?}: {stderr}"
        );
        assert!(
            !stderr.contains("No matching containers found"),
            "{args:?}: {stderr}"
        );
    }
}
