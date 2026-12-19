// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public controller startup, nested WebSocket forwarding and raw artifact proof.

#[path = "../support/kube_controller.rs"]
mod controller;

use controller::Cluster;

const CAPTURE_LIMIT: usize = 4 * 1024 * 1024;

struct CapturedStream {
    bytes: Vec<u8>,
    total: usize,
}

struct ChildCapture {
    stdout: std::thread::JoinHandle<std::io::Result<CapturedStream>>,
    stderr: std::thread::JoinHandle<std::io::Result<CapturedStream>>,
}

impl ChildCapture {
    fn start(child: &mut std::process::Child) -> Self {
        fn drain(
            mut pipe: impl std::io::Read + Send + 'static,
        ) -> std::thread::JoinHandle<std::io::Result<CapturedStream>> {
            std::thread::spawn(move || {
                let mut capture = CapturedStream {
                    bytes: Vec::new(),
                    total: 0,
                };
                let mut buffer = [0_u8; 8192];
                loop {
                    let count = pipe.read(&mut buffer)?;
                    if count == 0 {
                        return Ok(capture);
                    }
                    capture.total = capture.total.saturating_add(count);
                    let retained = count.min(CAPTURE_LIMIT.saturating_sub(capture.bytes.len()));
                    capture.bytes.extend_from_slice(&buffer[..retained]);
                    // Keep draining after overflow so the child cannot deadlock.
                }
            })
        }
        Self {
            stdout: drain(child.stdout.take().expect("piped child stdout")),
            stderr: drain(child.stderr.take().expect("piped child stderr")),
        }
    }

    fn finish(self, child: &mut std::process::Child) -> std::process::Output {
        let status = child.wait().unwrap();
        let stdout = self.stdout.join().unwrap().unwrap();
        let stderr = self.stderr.join().unwrap().unwrap();
        assert!(
            stdout.total <= CAPTURE_LIMIT && stderr.total <= CAPTURE_LIMIT,
            "fixture output exceeded retention bound: stdout={} stderr={}",
            stdout.total,
            stderr.total
        );
        std::process::Output {
            status,
            stdout: stdout.bytes,
            stderr: stderr.bytes,
        }
    }
}

#[test]
fn capture_stress_emitter() {
    if crate::isolation::ran_in_child(concat!(module_path!(), "::capture_stress_emitter"), &[]) {
        return;
    }
    use std::io::Write as _;
    std::io::stdout()
        .write_all(&vec![b'x'; 2 * 1024 * 1024])
        .unwrap();
    std::io::stderr()
        .write_all(&vec![b'e'; 2 * 1024 * 1024])
        .unwrap();
}

#[test]
fn child_capture_drains_both_streams_before_waiting_for_exit() {
    let (_, name) = concat!(module_path!(), "::capture_stress_emitter")
        .split_once("::")
        .unwrap();
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", name, "--nocapture", "--test-threads=1"])
        .env("AIPERF_ISOLATED_INTEGRATION_TEST", name)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt as _;
        // SAFETY: only async-signal-safe fcntl calls run between fork and exec.
        unsafe {
            command.pre_exec(|| {
                for fd in [libc::STDOUT_FILENO, libc::STDERR_FILENO] {
                    if libc::fcntl(fd, libc::F_SETPIPE_SZ, 4096) == -1 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }
    }
    let mut child = command.spawn().unwrap();
    let capture = ChildCapture::start(&mut child);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = capture.finish(&mut child);
            panic!("concurrent fixture capture stalled");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let output = capture.finish(&mut child);
    assert!(output.status.success());
    assert!(output.stdout.iter().filter(|byte| **byte == b'x').count() >= 2 * 1024 * 1024);
    assert_eq!(output.stderr, vec![b'e'; 2 * 1024 * 1024]);
}

fn profile_run(cluster: &Cluster, mode: &str, extra: &[&str]) -> std::process::Output {
    let mut arguments = vec![
        "kube",
        "profile",
        mode,
        "--name",
        "run",
        "--image",
        "aiperf:test",
        "--model",
        "m",
        "--url",
        "http://endpoint.invalid:8000",
        "-n",
        "bench",
    ];
    arguments.extend_from_slice(extra);
    let mut child = cluster
        .command(&arguments)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let capture = ChildCapture::start(&mut child);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let output = capture.finish(&mut child);
            panic!(
                "profile exceeded fixture deadline (mode={mode}, stdout={} bytes, stderr={} bytes): {}",
                output.stdout.len(),
                output.stderr.len(),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    capture.finish(&mut child)
}

#[test]
fn direct_foreground_collects_then_shuts_down_the_attached_incarnation() {
    for terminal in ["completed", "failed", "cancelled"] {
        let cluster = Cluster::new(terminal);
        let output = profile_run(
            &cluster,
            "--no-operator",
            &[if terminal == "completed" {
                "--detach=false"
            } else {
                "--no-detach"
            }],
        );
        assert_eq!(
            output.status.code(),
            Some(if terminal == "completed" { 0 } else { 1 }),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            std::fs::read(
                cluster
                    .directory
                    .path()
                    .join("artifacts/run/profile_export_console.txt")
            )
            .unwrap(),
            b"native raw controller proof\n"
        );
        let state = cluster.state.lock().unwrap();
        assert_eq!(state.shutdown_requests, ["current-uid"]);
        assert_eq!(state.downloads.len(), 1);
    }
}

#[test]
fn foreground_observation_retries_transient_reads_but_not_forbidden() {
    let cluster = Cluster::new("completed");
    {
        let mut state = cluster.state.lock().unwrap();
        state.missing = true;
        state.operator_transient_reads = 1;
    }
    let output = profile_run(&cluster, "--operator", &["--no-detach"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(cluster.state.lock().unwrap().operator_observations, 2);
    let cluster = Cluster::new("completed");
    cluster.state.lock().unwrap().operator_read_error = Some(403);
    let output = profile_run(&cluster, "--operator", &["--no-detach"]);
    assert!(!output.status.success());
    assert_eq!(cluster.state.lock().unwrap().operator_observations, 1);
    assert!(cluster.state.lock().unwrap().downloads.is_empty());
}

#[test]
fn foreground_operator_service_selection_and_server_epoch_are_not_cli_run_input() {
    let cluster = Cluster::new("completed");
    {
        let mut state = cluster.state.lock().unwrap();
        state.missing = true;
        state.operator_epoch = serde_json::json!(123456789012_i64);
        state.multiple_operators = true;
    }
    let output = profile_run(
        &cluster,
        "--operator",
        &["--no-detach", "--operator-namespace", "operator"],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        cluster
            .directory
            .path()
            .join("artifacts/bench__run__123456789012/profile_export_console.txt")
            .is_file()
    );
    assert!(
        cluster
            .state
            .lock()
            .unwrap()
            .downloads
            .iter()
            .all(|path| path.contains("/namespaces/operator/services/")
                && path.contains("/runs/123456789012/"))
    );
    let cluster = Cluster::new("completed");
    cluster.state.lock().unwrap().operator_epoch = serde_json::json!("../unsafe");
    let output = profile_run(&cluster, "--operator", &["--no-detach"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("operator result epoch must be a nonnegative int64")
    );
    assert!(!String::from_utf8_lossy(&output.stderr).contains("--run must"));
    assert!(cluster.state.lock().unwrap().downloads.is_empty());
}

#[test]
fn operator_fast_finish_uses_exact_epoch_without_a_controller_pod() {
    for terminal in ["completed", "failed", "cancelled"] {
        let cluster = Cluster::new(terminal);
        {
            let mut state = cluster.state.lock().unwrap();
            state.missing = true;
            state.include_nested_logs = true;
            state.pending_result_listings = 1;
        }
        let output = profile_run(&cluster, "--operator", &["--no-detach"]);
        assert_eq!(
            output.status.code(),
            Some(if terminal == "completed" { 0 } else { 1 }),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let root = cluster
            .directory
            .path()
            .join("artifacts/bench__run__1792572000");
        assert_eq!(
            std::fs::read(root.join("logs/aiperf.log")).unwrap(),
            b"native raw controller proof\n"
        );
        let state = cluster.state.lock().unwrap();
        assert_eq!(state.forwards, 0);
        assert!(
            state
                .downloads
                .iter()
                .all(|path| path.contains("/runs/1792572000/"))
        );
        assert_eq!(state.downloads.len(), 2);
        assert!(state.shutdown_requests.is_empty());
    }
}

#[test]
fn operator_verdict_outlives_provisional_progress_and_pod_deletion() {
    let cluster = Cluster::new("completed");
    {
        let mut state = cluster.state.lock().unwrap();
        state.pending_observations = 0;
        state.pending_operator_observations = 1;
        state.operator_terminal = Some("failed");
        state.disappear_after_progress = true;
    }
    let output = profile_run(&cluster, "--operator", &["--no-detach"]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let frames: Vec<serde_json::Value> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    assert!(frames.iter().any(|frame| frame["source"] == "controller"
        && frame["provisional"] == true
        && frame["state"] == "completed"));
    assert!(
        frames
            .iter()
            .any(|frame| frame["source"] == "operator" && frame["state"] == "failed")
    );
    let state = cluster.state.lock().unwrap();
    assert!(state.missing);
    assert_eq!(state.forwards, 1);
    assert!(state.operator_observations >= 2);
    assert_eq!(state.downloads.len(), 1);
    assert!(state.shutdown_requests.is_empty());
}

#[test]
fn detached_submission_never_attaches_or_collects() {
    for extra in [vec![], vec!["--detach"], vec!["--detach=true"]] {
        for mode in ["--operator", "--no-operator"] {
            let cluster = Cluster::new("completed");
            let output = profile_run(&cluster, mode, &extra);
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let state = cluster.state.lock().unwrap();
            assert_eq!(state.forwards, 0);
            assert!(state.downloads.is_empty());
            assert!(state.shutdown_requests.is_empty());
            assert!(!cluster.directory.path().join("artifacts").exists());
        }
    }
}

#[cfg(unix)]
#[test]
fn interrupting_artifact_body_detaches_without_partial_files_or_cluster_mutation() {
    for mode in ["--operator", "--no-operator"] {
        let cluster = Cluster::new("completed");
        cluster.state.lock().unwrap().block_result_body = true;
        let mut child = cluster
            .command(&[
                "kube",
                "profile",
                mode,
                "--no-detach",
                "--name",
                "run",
                "--image",
                "aiperf:test",
                "--model",
                "m",
                "--url",
                "http://endpoint.invalid:8000",
                "-n",
                "bench",
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let capture = ChildCapture::start(&mut child);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        while cluster.state.lock().unwrap().blocked_bodies == 0 {
            if std::time::Instant::now() >= deadline || child.try_wait().unwrap().is_some() {
                let _ = child.kill();
                let output = capture.finish(&mut child);
                panic!(
                    "profile never blocked in artifact body ({mode}): {}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // SAFETY: the fixture owns this live native command.
        assert_eq!(
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) },
            0
        );
        while child.try_wait().unwrap().is_none() {
            if std::time::Instant::now() >= deadline {
                let _ = child.kill();
                let _ = capture.finish(&mut child);
                panic!("artifact body cancellation did not detach ({mode})");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let output = capture.finish(&mut child);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{mode}: {stderr}");
        assert!(
            stderr.contains("Detached from result collection"),
            "{mode}: {stderr}"
        );
        assert!(
            stderr.contains("aiperf kube results --help"),
            "{mode}: {stderr}"
        );
        let help = cluster
            .command(&["kube", "results", "--help"])
            .output()
            .unwrap();
        assert!(
            help.status.success(),
            "{}",
            String::from_utf8_lossy(&help.stderr)
        );
        let state = cluster.state.lock().unwrap();
        assert_eq!(state.downloads.len(), 1, "cancelled transfer was retried");
        assert!(state.shutdown_requests.is_empty());
        assert!(
            state
                .mutations
                .iter()
                .all(|request| request.starts_with("POST "))
        );
        let destination = if mode == "--operator" {
            format!(
                "artifacts/bench__run__{}/profile_export_console.txt",
                state.operator_epoch
            )
        } else {
            "artifacts/run/profile_export_console.txt".to_owned()
        };
        assert!(
            !cluster.directory.path().join(destination).exists(),
            "partial artifact published"
        );
    }
}

#[cfg(unix)]
#[test]
fn interrupting_foreground_profile_detaches_without_cancelling_the_submission() {
    for mode in ["--operator", "--no-operator"] {
        let cluster = Cluster::new("completed");
        {
            let mut state = cluster.state.lock().unwrap();
            state.missing = true;
            state.pending_operator_observations = usize::MAX;
        }
        let mut child = cluster
            .command(&[
                "kube",
                "profile",
                mode,
                "--no-detach",
                "--name",
                "run",
                "--image",
                "aiperf:test",
                "--model",
                "m",
                "--url",
                "http://endpoint.invalid:8000",
                "-n",
                "bench",
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let capture = ChildCapture::start(&mut child);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let observed = {
                let state = cluster.state.lock().unwrap();
                state.observations > 0 || state.operator_observations > 0
            };
            if observed {
                break;
            }
            if std::time::Instant::now() >= deadline || child.try_wait().unwrap().is_some() {
                let _ = child.kill();
                let output = capture.finish(&mut child);
                panic!(
                    "profile did not begin observation (mode={mode}, stdout={} bytes, stderr={} bytes): {}",
                    output.stdout.len(),
                    output.stderr.len(),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // SAFETY: this test owns the live child and sends only SIGINT.
        assert_eq!(
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) },
            0
        );
        while child.try_wait().unwrap().is_none() {
            if std::time::Instant::now() >= deadline {
                let _ = child.kill();
                let _ = capture.finish(&mut child);
                panic!("foreground did not detach");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let output = capture.finish(&mut child);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let state = cluster.state.lock().unwrap();
        assert!(
            state
                .mutations
                .iter()
                .all(|request| request.starts_with("POST "))
        );
        assert!(!state.mutations.is_empty());
        assert!(state.shutdown_requests.is_empty());
        assert!(state.downloads.is_empty());
    }
}

#[test]
fn operator_foreground_refuses_replacement_and_never_substitutes_an_old_epoch() {
    let cluster = Cluster::new("completed");
    cluster.state.lock().unwrap().replace_operator = true;
    let output = profile_run(&cluster, "--operator", &["--no-detach"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("was replaced"));
    assert!(cluster.state.lock().unwrap().downloads.is_empty());
    let cluster = Cluster::new("cancelled");
    cluster.state.lock().unwrap().operator_without_epoch = true;
    let output = profile_run(&cluster, "--operator", &["--no-detach"]);
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(cluster.state.lock().unwrap().result_listings, 0);
}

/// `foreground::wait`'s own status notices are reports about the run
/// already under way, not protocol steps. A stderr device that cannot be
/// delivered must not replace the run's terminal code with the runtime-failure
/// 1.
///
/// The live-progress attach settles and `wait` emits one of its two status
/// notices — "Controller execution ended; waiting for the operator's final
/// verdict and results." or "Live controller progress unavailable; following
/// the submitted operator job." The operator job is held at `Running` for one
/// observation so the attach settles before the observer does — otherwise the
/// `biased` select returns the observer's completion first and neither notice
/// runs. A notice write failure on `/dev/full` must not turn the completed
/// run's 0 into 1.
#[cfg(target_os = "linux")]
#[test]
fn operator_foreground_keeps_the_terminal_code_when_stderr_cannot_be_written() {
    let cluster = Cluster::new("completed");
    cluster.state.lock().unwrap().pending_operator_observations = 1;
    let mut child = cluster
        .command(&[
            "kube",
            "profile",
            "--operator",
            "--name",
            "run",
            "--image",
            "aiperf:test",
            "--model",
            "m",
            "--url",
            "http://endpoint.invalid:8000",
            "-n",
            "bench",
            "--no-detach",
        ])
        .env("AIPERF_K8S_CONTROLLER_POD_READY_TIMEOUT_SECONDS", "1")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::from(
            std::fs::File::create("/dev/full").expect("open /dev/full"),
        ))
        .spawn()
        .expect("spawn aiperf kube profile");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll aiperf kube profile") {
            break status;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("operator foreground with a failing stderr exceeded its deadline");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    assert_eq!(
        status.code(),
        Some(0),
        "a completed operator run must keep exit 0 when stderr cannot be written"
    );
}

#[test]
fn results_list_runs_preview_preserves_latest_and_never_mutates_cluster() {
    use serde_json::json;
    let cluster = Cluster::new("completed");
    {
        let mut state = cluster.state.lock().unwrap();
        let prefix = "/api/v1/namespaces/operator/services/operator:8081/proxy/api/v1";
        state.objects.insert(
            format!("{prefix}/results/bench/run/runs"),
            json!({"latest_epoch":"1700000000", "runs":[
                {"epoch":"1700000000", "mtime_epoch":1},
                {"epoch":"1700000001", "mtime_epoch":2},
                {"epoch":"1700000002", "mtime_epoch":3}
            ]}),
        );
        state.objects.insert(
            format!("{prefix}/config/retention"),
            json!({"retain_runs":1, "retain_days":1}),
        );
    }
    let output = cluster.run(&[
        "kube",
        "results",
        "list-runs",
        "run",
        "--preview",
        "-o",
        "json",
    ]);
    assert!(output.status.success(), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        report["retention"],
        json!({"retain_runs":1, "retain_days":1})
    );
    for run in report["runs"].as_array().unwrap() {
        assert_eq!(run["would_delete"], run["epoch"] == "1700000001");
    }
    assert!(cluster.state.lock().unwrap().mutations.is_empty());
}

/// The oracle's text mode renders a table (EPOCH/TIMESTAMP/FILES/SIZE/LATEST,
/// plus WOULD DELETE under `--preview`) and prints `No runs found for ns/job`
/// with exit 0 on an empty run list. The run keys
/// arrive camelCase from the operator (`_CAMEL_CASE_WIRE`).
#[test]
fn results_list_runs_text_renders_the_table_and_the_empty_state() {
    use serde_json::json;
    let cluster = Cluster::new("completed");
    {
        let mut state = cluster.state.lock().unwrap();
        let prefix = "/api/v1/namespaces/operator/services/operator:8081/proxy/api/v1";
        state.objects.insert(
            format!("{prefix}/results/bench/run/runs"),
            json!({"namespace":"bench", "job_id":"run", "latestEpoch":"1700000002", "runs":[
                {"epoch":"1700000002", "mtimeEpoch":1700000002_i64, "fileCount":12, "totalSizeBytes":2048, "isLatest":true},
                {"epoch":"1700000001", "mtimeEpoch":1699999000_i64, "fileCount":3, "totalSizeBytes":512, "isLatest":false}
            ]}),
        );
    }
    let output = cluster.run(&["kube", "results", "list-runs", "run"]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    // The command announces an auto-detected non-default operator
    // namespace before the table (`results.py:138-155`). The stub's operator
    // Service lives in `operator`, not the chart default `aiperf-system`.
    let mut lines = stdout.lines();
    assert_eq!(
        lines.next(),
        Some("Auto-detected operator namespace: operator"),
        "an auto-detected non-default operator namespace must be announced \
         before the results output:\n{stdout}"
    );
    let header = lines.next().expect("table header");
    assert_eq!(
        header.split_whitespace().collect::<Vec<_>>(),
        ["EPOCH", "TIMESTAMP", "FILES", "SIZE", "LATEST"],
        "{stdout}"
    );
    assert!(stdout.contains("1700000002"), "{stdout}");
    assert!(stdout.contains("2023-11-14 22:13:22 UTC"), "{stdout}");
    assert!(stdout.contains("2.0 KiB"), "{stdout}");
    assert!(
        stdout
            .contains("Pass --run <epoch> to `aiperf kube results` to pin a historical download."),
        "{stdout}"
    );

    // An empty run list prints the oracle's message and exits 0.
    let cluster = Cluster::new("completed");
    {
        let mut state = cluster.state.lock().unwrap();
        let prefix = "/api/v1/namespaces/operator/services/operator:8081/proxy/api/v1";
        state.objects.insert(
            format!("{prefix}/results/bench/run/runs"),
            json!({"namespace":"bench", "job_id":"run", "latestEpoch":null, "runs":[]}),
        );
    }
    let output = cluster.run(&["kube", "results", "list-runs", "run"]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("No runs found for bench/run"), "{stdout}");
}

/// `--operator-namespace` suppresses the announcement (the user
/// already named the namespace) and so does machine-readable output, where the
/// line would corrupt the JSON stream (`results.py:597,606-607`).
#[test]
fn results_list_runs_suppresses_the_operator_namespace_announcement() {
    let cluster = Cluster::new("completed");
    let explicit = cluster.run(&[
        "kube",
        "results",
        "list-runs",
        "run",
        "--operator-namespace",
        "operator",
    ]);
    assert!(explicit.status.success(), "{explicit:?}");
    let stdout = String::from_utf8(explicit.stdout).unwrap();
    assert!(
        !stdout.contains("Auto-detected operator namespace"),
        "an explicit --operator-namespace is not an auto-detection:\n{stdout}"
    );
    assert!(stdout.contains("EPOCH"), "{stdout}");

    let json = cluster.run(&["kube", "results", "list-runs", "run", "-o", "json"]);
    assert!(json.status.success(), "{json:?}");
    let stdout = String::from_utf8(json.stdout).unwrap();
    assert!(
        !stdout.contains("Auto-detected operator namespace"),
        "machine-readable output must not carry the announcement:\n{stdout}"
    );
    serde_json::from_str::<serde_json::Value>(&stdout).expect("the JSON stream stays parseable");
}

#[test]
fn whole_sweep_results_include_aggregates_and_continue_after_child_failure() {
    use serde_json::json;
    for (missing_child, unsafe_entry, overlap) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let aggregate_name = if overlap {
            "v0-t0/profile_export_console.txt"
        } else {
            "aggregate/summary.json"
        };
        let cluster = Cluster::new("completed");
        {
            let mut state = cluster.state.lock().unwrap();
            let epoch = state.operator_epoch.to_string();
            let prefix = "/api/v1/namespaces/operator/services/operator:8081/proxy/api/v1/sweeps/bench/sweep";
            state.objects.insert("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps/sweep".to_owned(), json!({"apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfSweep", "metadata":{"name":"sweep","namespace":"bench"}}));
            state.objects.insert(format!("{prefix}/children"), json!({"sweepRunEpoch":epoch, "children":[
                {"name":if missing_child {"missing"} else {"run"}, "namespace":"bench", "variationIndex":0, "trialIndex":null, "childRunEpoch":epoch},
                {"name":"run", "namespace":"bench", "variationIndex":1, "trialIndex":0, "childRunEpoch":epoch}
            ]}));
            let mut files = vec![json!({"name":aggregate_name,"sizeBytes":18})];
            if unsafe_entry {
                // Not hidden (no dot-prefixed component), so it reaches the
                // unsafe-name check, which refuses the `:`.
                files.push(json!({"name":"unsafe:name.json","sizeBytes":1}));
            }
            state.objects.insert(
                format!("{prefix}/epochs/{epoch}/artifacts"),
                json!({"files":files}),
            );
            state.objects.insert(
                format!("{prefix}/epochs/{epoch}/artifacts/{aggregate_name}"),
                json!({"aggregate":true}),
            );
        }
        let output_dir = tempfile::tempdir().unwrap();
        let output = cluster.run(&[
            "kube",
            "results",
            "sweep",
            "-n",
            "bench",
            "-o",
            output_dir.path().to_str().unwrap(),
        ]);
        assert_eq!(
            output.status.code(),
            Some(if missing_child || unsafe_entry || overlap {
                1
            } else {
                0
            }),
            "{output:?}"
        );
        assert!(output_dir.path().join("sweep_manifest.json").is_file());
        assert!(!output_dir.path().join("unsafe:name.json").exists());
        assert_eq!(
            String::from_utf8_lossy(&output.stderr).contains("Refusing unsafe sweep artifact"),
            unsafe_entry
        );
        if overlap {
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("result artifact names collide")
            );
        }
        assert!(
            !String::from_utf8_lossy(&output.stdout).contains("native raw controller proof"),
            "sweep must not replay each child's console"
        );
        assert_eq!(
            std::fs::read(output_dir.path().join("v1-t0/profile_export_console.txt")).unwrap(),
            cluster.artifact_bytes()
        );
        assert_eq!(
            std::fs::read(output_dir.path().join(aggregate_name)).unwrap(),
            br#"{"aggregate":true}"#
        );
        if !missing_child && !overlap {
            assert_eq!(
                std::fs::read(output_dir.path().join("v0-t0/profile_export_console.txt")).unwrap(),
                cluster.artifact_bytes()
            );
        }
    }
}

#[test]
fn result_failure_stderr_escapes_the_complete_remote_status_chain() {
    use serde_json::json;
    for (sweep, credential, sdk_level) in [false, true].into_iter().flat_map(|sweep| {
        [
            // One representative credential; the redaction grammar has its
            // own coverage in the core redactor and the dispatch formatter.
            "api_key=sink-secret-369",
        ]
        .into_iter()
        .flat_map(move |credential| {
            [None, Some("debug"), Some("trace")]
                .map(move |sdk_level| (sweep, credential, sdk_level))
        })
    }) {
        let cluster = Cluster::new("completed");
        let failure_path;
        {
            let mut state = cluster.state.lock().unwrap();
            let epoch = state.operator_epoch.to_string();
            let proxy = "/api/v1/namespaces/operator/services/operator:8081/proxy/api/v1";
            if sweep {
                let prefix = format!("{proxy}/sweeps/bench/sweep");
                state.objects.insert("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps/sweep".to_owned(), json!({"apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfSweep", "metadata":{"name":"sweep","namespace":"bench"}}));
                state.objects.insert(format!("{prefix}/children"), json!({"sweepRunEpoch":epoch,"children":[{"name":"run","namespace":"bench","variationIndex":0,"trialIndex":0,"childRunEpoch":epoch}]}));
                failure_path = format!("{prefix}/epochs/{epoch}/artifacts");
            } else {
                failure_path =
                    format!("{proxy}/results/bench/run/runs/{epoch}/profile_export_console.txt");
            }
            state.api_errors.insert(failure_path.clone(), json!({"kind":"Status","apiVersion":"v1","status":"Failure","code":403,"reason":"Forbidden","message":format!("decoded filename \u{202e}\u{2028}\x1b[2J\nlf-marker {credential}")}));
        }
        let output_dir = tempfile::tempdir().unwrap();
        let mut command = cluster.command(&[
            "kube",
            "results",
            if sweep { "sweep" } else { "run" },
            "-n",
            "bench",
            "-o",
            output_dir.path().to_str().unwrap(),
        ]);
        command.env("NO_COLOR", "1").env("TERM", "dumb");
        if let Some(level) = sdk_level {
            command.env("AIPERF_LOG", format!("kube_client::client={level}"));
        }
        let output = command.output().unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        if sdk_level.is_some() {
            assert!(
                stderr.contains("SDK diagnostic payload omitted"),
                "actual SDK Debug event must be exercised: {stderr:?}"
            );
        }
        assert!(stderr.contains("decoded filename"), "{stderr:?}");
        assert!(!stderr.contains("sink-secret-369"), "{stderr:?}");
        assert!(
            !stderr.contains(['\u{202e}', '\u{2028}', '\x1b', '\r']),
            "{stderr:?}"
        );
        // The injected LF must be escaped, not emitted before the marker.
        assert!(stderr.contains("lf-marker"), "{stderr:?}");
        assert!(!stderr.contains("\nlf-marker"), "{stderr:?}");
        assert!(stderr.ends_with('\n'));
        assert!(
            cluster
                .state
                .lock()
                .unwrap()
                .requests
                .contains(&failure_path)
        );
    }
}

#[test]
fn non_json_gateway_failures_keep_sdk_warning_and_stderr_safe() {
    use serde_json::json;
    for sweep in [false, true] {
        let cluster = Cluster::new("completed");
        let failure_path;
        {
            let mut state = cluster.state.lock().unwrap();
            let epoch = state.operator_epoch.to_string();
            let proxy = "/api/v1/namespaces/operator/services/operator:8081/proxy/api/v1";
            if sweep {
                let prefix = format!("{proxy}/sweeps/bench/sweep");
                state.objects.insert("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps/sweep".to_owned(), json!({"apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfSweep", "metadata":{"name":"sweep","namespace":"bench"}}));
                state.objects.insert(format!("{prefix}/children"), json!({"sweepRunEpoch":epoch,"children":[{"name":"run","namespace":"bench","variationIndex":0,"trialIndex":0,"childRunEpoch":epoch}]}));
                failure_path = format!("{prefix}/epochs/{epoch}/artifacts");
            } else {
                failure_path =
                    format!("{proxy}/results/bench/run/runs/{epoch}/profile_export_console.txt");
            }
            state.raw_api_errors.insert(failure_path.clone(), (
                502,
                "gateway-control-369 \x1b[2J\u{202e}\u{2028}\nCookie session=gateway-secret-369\n".as_bytes().to_vec(),
            ));
        }
        let output_dir = tempfile::tempdir().unwrap();
        let output = cluster
            .command(&[
                "kube",
                "results",
                if sweep { "sweep" } else { "run" },
                "-n",
                "bench",
                "-o",
                output_dir.path().to_str().unwrap(),
            ])
            .env("NO_COLOR", "1")
            .env("TERM", "dumb")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains("Unsuccessful data error parse:"),
            "actual SDK warning must be exercised: {stderr:?}"
        );
        assert!(stderr.contains("gateway-control-369"), "{stderr:?}");
        assert!(
            stderr.contains("upstream body omitted"),
            "actual SDK sentinel must select safe omission: {stderr:?}"
        );
        assert!(stderr.contains("502"), "{stderr:?}");
        assert!(stderr.contains("<redacted>"), "{stderr:?}");
        assert!(!stderr.contains("gateway-secret-369"), "{stderr:?}");
        assert!(
            !stderr.contains(['\x1b', '\u{202e}', '\u{2028}', '\r']),
            "{stderr:?}"
        );
        assert!(!stderr.contains("\nCookie"), "{stderr:?}");
        assert!(stderr.ends_with('\n'));
        assert!(
            cluster
                .state
                .lock()
                .unwrap()
                .requests
                .contains(&failure_path)
        );
    }
}

#[test]
fn results_repeated_download_atomically_replaces_existing_artifacts() {
    for from_pods in [false, true] {
        let cluster = Cluster::new("completed");
        cluster.state.lock().unwrap().pending_observations = 0;
        let output_dir = tempfile::tempdir().unwrap();
        let path = output_dir.path().join("profile_export_console.txt");
        std::fs::write(&path, b"previous download").unwrap();
        let mut args = vec![
            "kube",
            "results",
            "run",
            "-n",
            "bench",
            "--output",
            output_dir.path().to_str().unwrap(),
        ];
        if from_pods {
            args.push("--from-pods");
        }
        for _ in 0..2 {
            let output = cluster.run(&args);
            assert!(output.status.success(), "{output:?}");
            assert_eq!(std::fs::read(&path).unwrap(), cluster.artifact_bytes());
        }
    }
}

/// The pod-backed dialer must use the results port the controller Pod
/// declares, not a literal, so a `ports.results_sidecar` override cannot leave
/// result downloads on a dead port.
#[test]
fn from_pods_dials_the_results_port_the_controller_pod_declares() {
    let cluster = Cluster::new("completed");
    {
        let mut state = cluster.state.lock().unwrap();
        state.pending_observations = 0;
        state.results_port = 9191;
    }
    let output_dir = tempfile::tempdir().unwrap();
    let output = cluster.run(&[
        "kube",
        "results",
        "run",
        "-n",
        "bench",
        "--from-pods",
        "--output",
        output_dir.path().to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        std::fs::read(output_dir.path().join("profile_export_console.txt")).unwrap(),
        cluster.artifact_bytes()
    );
}

/// `--summary-only` must select the names the run actually wrote. A run
/// authored with `artifacts.prefix` writes `<prefix>.json` and
/// `<prefix>_console.txt`; a `profile_export` substring test would keep
/// nothing and fail the `downloaded > 0` check. Both the
/// operator-retained and the direct pod-backed listing report the resolved
/// names, so both routes must select them.
#[test]
fn summary_only_downloads_the_prefixed_run_summary_and_console() {
    use serde_json::json;
    for from_pods in [false, true] {
        let cluster = Cluster::new("completed");
        cluster.state.lock().unwrap().pending_observations = 0;
        let size = cluster.artifact_bytes().len();
        {
            let mut state = cluster.state.lock().unwrap();
            let epoch = state
                .operator_epoch
                .to_string()
                .trim_matches('"')
                .to_owned();
            let retained =
                "/api/v1/namespaces/operator/services/operator:8081/proxy/api/v1/results/bench/run";
            state.objects.insert(
                format!("{retained}/runs/{epoch}"),
                json!({
                    "ready": true,
                    "summaryFilename": "bench.json",
                    "consoleFilename": "bench_console.txt",
                    "files": [
                        {"name":"bench.json","storedName":"bench.json","sizeBytes":size,"compressed":false},
                        {"name":"bench_console.txt","storedName":"bench_console.txt","sizeBytes":size,"compressed":false},
                        {"name":"bench.jsonl","storedName":"bench.jsonl","sizeBytes":size,"compressed":false},
                        {"name":"bench_server_metrics.json","storedName":"bench_server_metrics.json","sizeBytes":size,"compressed":false}
                    ]
                }),
            );
            state.pod_result_listing = Some(json!({
                "ready": true,
                "summaryFilename": "bench.json",
                "consoleFilename": "bench_console.txt",
                "files": [
                    {"name":"bench.json","size":size},
                    {"name":"bench_console.txt","size":size},
                    {"name":"bench.jsonl","size":size},
                    {"name":"bench_server_metrics.json","size":size}
                ]
            }));
        }
        let output_dir = tempfile::tempdir().unwrap();
        let mut args = vec![
            "kube",
            "results",
            "run",
            "-n",
            "bench",
            "--summary-only",
            "--output",
            output_dir.path().to_str().unwrap(),
        ];
        if from_pods {
            args.push("--from-pods");
        }
        let output = cluster.run(&args);
        assert!(output.status.success(), "from_pods={from_pods}: {output:?}");
        assert_eq!(
            std::fs::read(output_dir.path().join("bench.json")).unwrap(),
            cluster.artifact_bytes(),
            "from_pods={from_pods}"
        );
        assert_eq!(
            std::fs::read(output_dir.path().join("bench_console.txt")).unwrap(),
            cluster.artifact_bytes(),
            "from_pods={from_pods}"
        );
        assert!(
            !output_dir.path().join("bench.jsonl").exists(),
            "from_pods={from_pods}: the per-record export is not a summary artifact"
        );
        assert!(
            !output_dir
                .path()
                .join("profile_export_aiperf.json")
                .exists(),
            "from_pods={from_pods}: the default name belongs to a different run"
        );
    }
}

#[test]
fn results_explicit_job_resolves_context_namespace() {
    for from_pods in [false, true] {
        let cluster = Cluster::new("completed");
        cluster.state.lock().unwrap().pending_observations = 0;
        let output_dir = tempfile::tempdir().unwrap();
        let mut args = vec![
            "kube",
            "results",
            "--job-id",
            "run",
            "--output",
            output_dir.path().to_str().unwrap(),
        ];
        if from_pods {
            args.push("--from-pods");
        }
        let output = cluster.run(&args);
        assert!(output.status.success(), "{output:?}");
        assert_eq!(
            std::fs::read(output_dir.path().join("profile_export_console.txt")).unwrap(),
            cluster.artifact_bytes()
        );
    }
}

#[test]
fn explicit_targets_refuse_unset_namespace_before_any_cluster_contact() {
    let mut outcomes = Vec::new();
    for leaf in [
        vec!["shutdown"],
        vec!["attach"],
        vec!["logs"],
        vec!["results"],
        vec!["results", "list-runs"],
    ] {
        let cluster = Cluster::new("completed");
        cluster.state.lock().unwrap().pending_observations = 0;
        let config = cluster.directory.path().join("kubeconfig");
        let source = std::fs::read_to_string(&config).unwrap();
        assert!(source.contains(", namespace: bench"));
        std::fs::write(&config, source.replace(", namespace: bench", "")).unwrap();
        let mut args = vec!["kube"];
        args.extend(&leaf);
        args.push("run");
        let output = cluster.run(&args);
        let requests = cluster.state.lock().unwrap().requests.clone();
        outcomes.push((leaf, requests, output));
    }
    assert!(
        outcomes.iter().all(|(_, requests, _)| requests.is_empty()),
        "cluster contact before namespace resolution: {:?}",
        outcomes
            .iter()
            .map(|(leaf, requests, _)| (leaf, requests))
            .collect::<Vec<_>>()
    );
    for (leaf, _, output) in outcomes {
        assert_eq!(output.status.code(), Some(1), "{leaf:?}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("pass --namespace"),
            "{leaf:?}: {output:?}"
        );
    }
}

/// `--local-port 0` is the oracle's documented spelling and must still reach
/// the controller. Accepting the flag and then dropping it would be the same
/// silent no-op that the non-zero refusal exists to prevent.
#[test]
fn shutdown_accepts_the_ephemeral_local_port_and_still_sends_the_request() {
    let cluster = Cluster::new("completed");
    cluster.state.lock().unwrap().pending_observations = 0;
    let output = cluster.run(&[
        "kube",
        "shutdown",
        "run",
        "-n",
        "bench",
        "--local-port",
        "0",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        cluster.state.lock().unwrap().shutdown_requests,
        ["current-uid"]
    );
}

#[test]
fn shutdown_http_error_statuses_match_oracle_success_without_replay() {
    for status in [409, 404, 500] {
        let cluster = Cluster::new("completed");
        {
            let mut state = cluster.state.lock().unwrap();
            state.pending_observations = 0;
            state.shutdown_http_status = Some(status);
        }
        let output = cluster.run(&["kube", "shutdown", "run", "-n", "bench"]);
        assert_eq!(output.status.code(), Some(0), "HTTP {status}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(&format!("API returned HTTP {status}: {{}}")),
            "{stderr}"
        );
        assert!(!stderr.contains("still running"), "{stderr}");
        assert!(!stderr.contains("kube cancel"), "{stderr}");
        assert_eq!(
            cluster.state.lock().unwrap().shutdown_requests,
            ["current-uid"]
        );
    }
}

#[test]
fn shutdown_refusal_reports_the_controller_api_body_like_the_oracle() {
    // `aiperf kube shutdown` exits 0 whether the API accepted or refused, so
    // the printed message is the only signal. The oracle prints
    // `API returned HTTP {status}: {body}`; dropping the body leaves the user
    // with a status and no reason.
    let cluster = Cluster::new("completed");
    {
        let mut state = cluster.state.lock().unwrap();
        state.pending_observations = 0;
        state.shutdown_http_status = Some(403);
        state.shutdown_http_body = Some(r#"{"error":"token expired"}"#.to_owned());
    }
    let output = cluster.run(&["kube", "shutdown", "run", "-n", "bench"]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(r#"API returned HTTP 403: {"error":"token expired"}"#),
        "the controller's refusal body must reach the user: {stderr}"
    );
}

#[test]
fn shutdown_success_confirms_the_request_like_the_oracle() {
    // The oracle prints `Shutdown requested for {job_id}` plus the
    // results-still-available note. Both the accepted and the refused path
    // exit 0, so a silent success leaves `kube shutdown 2>/dev/null` with the
    // same empty output whether the API accepted or declined.
    let cluster = Cluster::new("completed");
    cluster.state.lock().unwrap().pending_observations = 0;
    let output = cluster.run(&["kube", "shutdown", "run", "-n", "bench"]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("Shutdown requested for run"),
        "the accepted shutdown must be confirmed: {stdout}"
    );
    assert!(
        stdout.contains("remain available via `aiperf kube results`"),
        "the oracle's follow-up note must be present: {stdout}"
    );
}

#[test]
fn shutdown_conflicts_distinguish_running_from_redacted_controller_refusals() {
    // Only the exact running cause gets the body-free mid-benchmark warning.
    // Other conflicts retain their redacted cause, not misleading cancel advice.
    for (body, cause) in [
        (r#"{"error":"controller is still running"}"#, None),
        (
            r#"{"error":"benchmark running"}"#,
            Some("benchmark running"),
        ),
        (
            r#"{"error":"controller Pod incarnation does not match","api_key":"shutdown-fixture-secret"}"#,
            Some("controller Pod incarnation does not match"),
        ),
    ] {
        let cluster = Cluster::new("completed");
        {
            let mut state = cluster.state.lock().unwrap();
            state.pending_observations = 0;
            state.shutdown_http_status = Some(409);
            state.shutdown_http_body = Some(body.to_owned());
        }
        let output = cluster.run(&["kube", "shutdown", "run", "-n", "bench"]);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        if let Some(cause) = cause {
            assert!(stderr.contains("API returned HTTP 409:"), "{stderr}");
            assert!(stderr.contains(cause), "{stderr}");
            assert!(!stderr.contains("still running"), "{stderr}");
            assert!(!stderr.contains("kube cancel"), "{stderr}");
            if body.contains("shutdown-fixture-secret") {
                assert!(stderr.contains("<redacted>"), "{stderr}");
            }
        } else {
            assert!(
                stderr.contains("Warning: run is still running; the API will not shut down mid-benchmark. Use `aiperf kube cancel run` to stop it.\n"),
                "{stderr}"
            );
            assert!(
                !stderr.contains(body),
                "the running body was echoed: {stderr}"
            );
            assert!(!stderr.contains("API returned HTTP"), "{stderr}");
        }
        for diagnostic in [&output.stdout, &output.stderr] {
            assert!(
                !String::from_utf8_lossy(diagnostic).contains("shutdown-fixture-secret"),
                "shutdown diagnostics leaked the fixture credential"
            );
        }
        assert_eq!(
            cluster.state.lock().unwrap().shutdown_requests,
            ["current-uid"]
        );
    }
}

#[test]
fn shutdown_http_refusal_is_reported_with_oracle_success_exit() {
    let cluster = Cluster::new("completed");
    cluster.state.lock().unwrap().missing = true;
    let output = cluster.run(&[
        "kube",
        "shutdown",
        "--job-id",
        "run",
        "-n",
        "bench",
        "--ignore-not-found",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(cluster.state.lock().unwrap().forwards, 0);
    let output = cluster.run(&["kube", "shutdown", "--job-id", "run", "-n", "bench"]);
    assert!(!output.status.success());
    {
        let mut state = cluster.state.lock().unwrap();
        state.missing = false;
        state.pending_observations = 0;
        state.replace_on_shutdown = true;
    }
    let output = cluster.run(&[
        "kube",
        "shutdown",
        "--job-id",
        "run",
        "-n",
        "bench",
        "--ignore-not-found",
    ]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(
            r#"API returned HTTP 409: {"error":"controller Pod incarnation does not match"}"#
        ),
        "{stderr}"
    );
    assert!(!stderr.contains("still running"), "{stderr}");
    assert!(!stderr.contains("kube cancel"), "{stderr}");
    assert_eq!(
        cluster.state.lock().unwrap().shutdown_requests,
        ["current-uid"]
    );
}

#[test]
fn collection_shutdown_is_uid_fenced_and_never_replayed() {
    for replaced in [false, true] {
        let cluster = Cluster::new("completed");
        {
            let mut state = cluster.state.lock().unwrap();
            state.pending_observations = 0;
            state.replace_on_shutdown = replaced;
        }
        let output_dir = tempfile::tempdir().unwrap();
        let output = cluster.run(&[
            "kube",
            "results",
            "--job-id",
            "run",
            "-n",
            "bench",
            "--from-pods",
            "--shutdown",
            "--output",
            output_dir.path().to_str().unwrap(),
        ]);
        assert_eq!(
            output.status.success(),
            !replaced,
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            std::fs::read(output_dir.path().join("profile_export_console.txt")).unwrap(),
            b"native raw controller proof\n"
        );
        let state = cluster.state.lock().unwrap();
        assert_eq!(state.shutdown_requests, ["current-uid"]);
        assert_eq!(state.downloads.len(), 1);
    }
}

#[test]
fn attach_waits_for_current_running_phase_without_requiring_ready() {
    let cluster = Cluster::new("completed");
    let output = cluster.run(&["kube", "attach", "--job-id", "run", "-n", "bench"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let frame: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(frame["state"], "completed");
    assert!(String::from_utf8_lossy(&output.stderr).contains("Ready is not required"));
    let state = cluster.state.lock().unwrap();
    assert!(state.observations >= 4);
    assert_eq!(state.forwards, 1);
}

/// An authored CR name is a DNS subdomain, so a dotted job ID is a legal
/// attach target: startup discovery and the controller port-forward must
/// select the honestly labeled Pods, not reject the name as a DNS label.
#[test]
fn attach_accepts_a_dotted_job_id_and_selects_pods_by_their_labels() {
    let cluster = Cluster::new("completed");
    cluster.state.lock().unwrap().job_id = "run.dotted".to_owned();
    let output = cluster.run(&["kube", "attach", "--job-id", "run.dotted", "-n", "bench"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let frame: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(frame["state"], "completed");
    let state = cluster.state.lock().unwrap();
    assert!(
        state.observations >= 4,
        "selector-filtered startup observations"
    );
    assert_eq!(state.forwards, 1, "controller port-forward established");
}

#[test]
fn failed_and_cancelled_terminal_progress_is_not_success() {
    for terminal in ["failed", "cancelled"] {
        let cluster = Cluster::new(terminal);
        let output = cluster.run(&["kube", "attach", "--job-id", "run", "-n", "bench"]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let frame: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(frame["state"], terminal);
    }
}

#[test]
fn terminal_startup_and_missing_deadline_never_open_a_forward() {
    for phase in ["Failed", "Succeeded"] {
        let cluster = Cluster::new("completed");
        cluster.state.lock().unwrap().startup_terminal = Some(phase);
        let output = cluster.run(&["kube", "attach", "--job-id", "run", "-n", "bench"]);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("terminal Pod phase"));
        assert_eq!(cluster.state.lock().unwrap().forwards, 0);
    }
    let cluster = Cluster::new("completed");
    cluster.state.lock().unwrap().missing = true;
    let output = cluster
        .command(&["kube", "attach", "--job-id", "run", "-n", "bench"])
        .env("AIPERF_K8S_CONTROLLER_POD_READY_TIMEOUT_SECONDS", "0.05")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("deadline"));
    assert_eq!(cluster.state.lock().unwrap().forwards, 0);
    let output = cluster.run(&[
        "kube",
        "attach",
        "--job-id",
        "run",
        "-n",
        "bench",
        "--ignore-not-found",
    ]);
    assert!(output.status.success());
}

#[cfg(unix)]
#[test]
fn interrupt_detaches_startup_without_mutating_cluster_state() {
    let cluster = Cluster::new("completed");
    cluster.state.lock().unwrap().missing = true;
    let mut child = cluster
        .command(&["kube", "attach", "--job-id", "run", "-n", "bench"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let capture = ChildCapture::start(&mut child);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while cluster.state.lock().unwrap().observations == 0 {
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = capture.finish(&mut child);
            panic!("startup was not observed");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    // SAFETY: this test owns this live child process and sends only SIGINT.
    assert_eq!(
        unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) },
        0
    );
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = capture.finish(&mut child);
            panic!("startup detachment exceeded deadline");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let output = capture.finish(&mut child);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(cluster.state.lock().unwrap().forwards, 0);
}

#[test]
fn result_replacement_after_transfer_is_rejected_before_file_creation() {
    let cluster = Cluster::new("completed");
    {
        let mut state = cluster.state.lock().unwrap();
        state.pending_observations = 0;
        state.replace_on_file = true;
    }
    let output = cluster
        .command(&[
            "kube",
            "results",
            "--job-id",
            "run",
            "-n",
            "bench",
            "--from-pods",
            "--output",
            "received",
        ])
        .env("AIPERF_K8S_RESULTS_DOWNLOAD_MAX_RETRIES", "0")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("replaced"));
    assert_eq!(cluster.state.lock().unwrap().downloads.len(), 1);
    assert!(
        !cluster
            .directory
            .path()
            .join("received/profile_export_console.txt")
            .exists()
    );
}

#[test]
fn terminal_controller_results_refuse_an_unavailable_port_forward_transport() {
    let cluster = Cluster::new("completed");
    cluster.state.lock().unwrap().startup_terminal = Some("Succeeded");
    let output = cluster.run(&[
        "kube",
        "results",
        "--job-id",
        "run",
        "-n",
        "bench",
        "--from-pods",
    ]);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("terminal Pod cannot be port-forwarded")
    );
    assert_eq!(cluster.state.lock().unwrap().forwards, 0);
}

#[test]
fn actual_port_forward_result_download_preserves_raw_bytes() {
    let cluster = Cluster::new("completed");
    {
        let mut state = cluster.state.lock().unwrap();
        state.pending_observations = 0;
        state.chunked_results = true;
        state.pending_result_listings = 2;
    }
    let output = cluster.run(&[
        "kube",
        "results",
        "--job-id",
        "run",
        "-n",
        "bench",
        "--from-pods",
        "--output",
        "received",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        std::fs::read(
            cluster
                .directory
                .path()
                .join("received/profile_export_console.txt")
        )
        .unwrap(),
        cluster.artifact_bytes()
    );
    assert_eq!(
        cluster.state.lock().unwrap().downloads,
        ["/api/results/files/profile_export_console.txt"]
    );
}
