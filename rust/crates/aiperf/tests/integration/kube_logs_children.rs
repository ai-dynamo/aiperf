// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native logs selectors against admitted static-sweep child fixtures.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

fn logs_output(trials: &[u8], args: &[&str]) -> (Output, Vec<String>) {
    logs_output_with_names(trials, args, None)
}

fn logs_output_with_names(
    trials: &[u8],
    args: &[&str],
    names: Option<&[&str]>,
) -> (Output, Vec<String>) {
    logs_output_with(trials, args, names, &["child-pod"])
}

fn logs_output_with(
    trials: &[u8],
    args: &[&str],
    names: Option<&[&str]>,
    pods: &[&str],
) -> (Output, Vec<String>) {
    let children = trials.iter().enumerate().map(|(index, trial)| serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
        "metadata": {"name": names.map(|names| names[index].to_owned()).unwrap_or_else(|| format!("sweep-{index:04}")), "namespace": "bench", "labels": {
            "aiperf.nvidia.com/sweep": "sweep", "aiperf.nvidia.com/sweep-uid": "sweep-uid",
            "aiperf.nvidia.com/variation-index": "7", "aiperf.nvidia.com/trial-index": trial.to_string()
        }}
    })).collect::<Vec<_>>();
    let jobs = serde_json::json!({"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJobList", "items": children}).to_string();
    let sweeps = serde_json::json!({"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweepList", "items": [{
        "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
        "metadata": {"name": "sweep", "namespace": "bench", "uid": "sweep-uid"}
    }]}).to_string();
    let pod_list = serde_json::json!({
        "apiVersion": "v1", "kind": "PodList", "items": pods.iter().map(|name| {
            serde_json::json!({
                "metadata": {"name": name, "namespace": "bench"},
                "spec": {"containers": [{"name": "worker", "image": "test"}]}
            })
        }).collect::<Vec<_>>()
    })
    .to_string();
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
            let path = request.split_whitespace().nth(1).unwrap_or("");
            recorded.lock().unwrap().push(path.to_owned());
            let (status, content_type, body) = if path.contains("/aiperfjobs") {
                ("200 OK", "application/json", jobs.clone())
            } else if path.contains("/aiperfsweeps") {
                ("200 OK", "application/json", sweeps.clone())
            } else if path.contains("/log") {
                ("200 OK", "text/plain", "static child log\n".to_owned())
            } else if path.contains("/pods?") {
                ("200 OK", "application/json", pod_list.clone())
            } else {
                (
                    "404 Not Found",
                    "application/json",
                    "{\"kind\":\"Status\",\"apiVersion\":\"v1\",\"code\":404}".to_owned(),
                )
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
        .args(["kube", "logs", "sweep", "--variation", "7"])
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

#[test]
fn logs_variation_resolves_native_static_child() {
    let (output, paths) = logs_output(&[0], &[]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"static child log\n");
    assert!(
        paths
            .iter()
            .any(|path| path.contains("job-id%3Dsweep-0000")),
        "{paths:?}"
    );
}

#[test]
fn logs_trial_resolves_native_static_child() {
    let (output, paths) = logs_output(&[0, 1], &["--trial", "1"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"static child log\n");
    assert!(
        paths
            .iter()
            .any(|path| path.contains("job-id%3Dsweep-0001")),
        "{paths:?}"
    );
}

#[test]
fn logs_trial_resolves_static_multirun_suffixed_child() {
    let (output, paths) = logs_output_with_names(
        &[0, 1],
        &["--trial", "1"],
        Some(&["sweep-0007-t0", "sweep-0007-t1"]),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"static child log\n");
    assert!(
        paths
            .iter()
            .any(|path| path.contains("job-id%3Dsweep-0007-t1")),
        "{paths:?}"
    );
    assert!(
        !paths
            .iter()
            .any(|path| path.contains("job-id%3Dsweep-0007-t0")),
        "{paths:?}"
    );
}

#[test]
fn logs_ambiguous_variation_refuses_before_reading_pods() {
    let (output, paths) = logs_output(&[0, 1], &[]);
    assert_eq!(output.status.code(), Some(1));
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("ambiguous child target"));
    assert!(error.contains("trial not specified"));
    assert!(error.contains("specify --trial or an explicit child JOB_ID"));
    assert!(!error.contains("None"));
    assert!(!paths.iter().any(|path| path.contains("/pods")));
}

#[test]
fn logs_ambiguous_explicit_trial_advises_explicit_child() {
    let (output, paths) = logs_output(&[1, 1], &["--trial", "1"]);
    assert_eq!(output.status.code(), Some(1));
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("variation 7, trial 1"));
    assert!(error.contains("specify an explicit child JOB_ID"));
    assert!(!error.contains("specify --trial"));
    assert!(!error.contains("Some("));
    assert!(!paths.iter().any(|path| path.contains("/pods")));
}

#[test]
fn logs_missing_variation_reports_unspecified_trial() {
    let (output, paths) = logs_output(&[], &[]);
    assert_eq!(output.status.code(), Some(1));
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("no child found for sweep sweep, variation 7, trial not specified"));
    assert!(!error.contains("None"));
    assert!(!paths.iter().any(|path| path.contains("/pods")));
}

#[test]
fn logs_ignore_not_found_suppresses_only_missing_children() {
    let (output, paths) = logs_output(&[0], &["--trial", "1", "--ignore-not-found"]);
    assert!(output.status.success());
    assert!(output.stdout.is_empty());
    assert!(!paths.iter().any(|path| path.contains("/pods")));
    let (output, _) = logs_output(&[0, 1], &["--ignore-not-found"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("ambiguous child target"));
}

#[test]
fn logs_missing_trial_reports_coordinate_before_reading_pods() {
    let (output, paths) = logs_output(&[0], &["--trial", "1"]);
    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        error.contains("no child found for sweep sweep, variation 7, trial 1"),
        "{error}"
    );
    assert!(!paths.iter().any(|path| path.contains("/pods")));
}

#[test]
fn logs_output_refusal_names_pod_file_and_held_directory() {
    let output = tempfile::tempdir().unwrap();
    let leaf = output.path().join("logs/child-pod.log");
    std::fs::create_dir_all(&leaf).unwrap();
    let (result, _) = logs_output(&[0], &["--output", output.path().to_str().unwrap()]);
    assert_eq!(result.status.code(), Some(1));
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        error.contains("open pod log child-pod as child-pod.log"),
        "{error}"
    );
    assert!(
        error.contains("relative to held logs directory (acquired at"),
        "{error}"
    );
    assert!(error.contains(output.path().to_str().unwrap()), "{error}");
    assert!(leaf.is_dir());
    assert!(result.stdout.is_empty());
}

#[test]
fn logs_output_directory_refusal_names_path_and_required_kind() {
    let output = tempfile::tempdir().unwrap();
    let logs = output.path().join("logs");
    std::fs::write(&logs, b"not a directory").unwrap();
    let (result, _) = logs_output(&[0], &["--output", output.path().to_str().unwrap()]);
    assert_eq!(result.status.code(), Some(1));
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(error.contains("log output path"), "{error}");
    assert!(error.contains(logs.to_str().unwrap()), "{error}");
    assert!(error.contains("must be a directory"), "{error}");
    assert_eq!(std::fs::read(&logs).unwrap(), b"not a directory");
}

/// A multi-target refusal must not create even the output root. This fails if
/// the CLI preflight is moved after directory preparation or the first Begin.
#[test]
fn logs_output_refused_batch_leaves_absent_output_tree_absent() {
    let temporary = tempfile::tempdir().unwrap();
    let output = temporary.path().join("absent-output");
    let oversized = "z".repeat(253);
    let (result, paths) = logs_output_with(
        &[0],
        &["--output", output.to_str().unwrap()],
        None,
        &["child-pod", oversized.as_str()],
    );
    assert_eq!(result.status.code(), Some(1));
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        error.contains("255-byte filename component limit"),
        "{error}"
    );
    assert!(
        error.contains("the whole output batch was refused"),
        "{error}"
    );
    assert!(error.contains("before writing any pod logs"), "{error}");
    assert!(error.contains("without --output"), "{error}");
    assert!(result.stdout.is_empty());
    assert!(
        !output.exists(),
        "refused batch created {}",
        output.display()
    );
    assert!(!paths.iter().any(|path| path.contains("/log")), "{paths:?}");

    // Execute the suggested fallback: the long pod is included without --pod.
    let (fallback, _) = logs_output_with(&[0], &[], None, &["child-pod", oversized.as_str()]);
    assert!(fallback.status.success(), "{fallback:?}");
    assert_eq!(
        fallback.stdout,
        format!(
            "==> child-pod/worker <==\nstatic child log\n==> {oversized}/worker <==\nstatic child log\n"
        )
        .as_bytes()
    );
}

/// `kube logs --output` must refuse a filename it cannot represent for *any*
/// selected pod before it opens the first log stream, so an earlier pod's
/// existing output file is never truncated.
///
/// This drives the real CLI against the loopback API stub, so it covers the
/// call-site wiring of the batch preflight into `pod_logs` at the `--output`
/// branch. A regression that dropped that wiring would stream `child-pod`
/// (truncating and rewriting its existing file) and only then reject the
/// later oversized name.
#[test]
fn logs_output_preflights_every_target_before_streaming() {
    // A legal 253-byte Kubernetes DNS subdomain (labels of 63, 63, 63 and 61
    // bytes joined by three dots) that sorts after `child-pod`, so the walk
    // would reach it second. Its `.log` filename is 257 bytes and exceeds the
    // 255-byte filename component limit.
    let oversized = format!(
        "{}.{}.{}.{}",
        "z".repeat(63),
        "z".repeat(63),
        "z".repeat(63),
        "z".repeat(61)
    );
    assert_eq!(oversized.len(), 253);

    let output = tempfile::tempdir().unwrap();
    let logs = output.path().join("logs");
    std::fs::create_dir_all(&logs).unwrap();
    let sentinel = logs.join("child-pod.log");
    std::fs::write(&sentinel, b"earlier pod output\n").unwrap();

    let (result, paths) = logs_output_with(
        &[0],
        &["--output", output.path().to_str().unwrap()],
        None,
        &["child-pod", oversized.as_str()],
    );

    assert_eq!(
        result.status.code(),
        Some(1),
        "stderr: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        error.contains("255-byte filename component limit"),
        "expected the filename refusal, got: {error}"
    );
    assert!(
        !paths.iter().any(|path| path.contains("/log")),
        "no log stream may open before the batch preflight refuses: {paths:?}"
    );
    assert_eq!(
        std::fs::read(&sentinel).unwrap(),
        b"earlier pod output\n",
        "an earlier pod's existing output file must be preserved"
    );
}
