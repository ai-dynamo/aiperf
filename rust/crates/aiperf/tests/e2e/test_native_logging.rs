// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;

#[path = "../support/common.rs"]
#[allow(dead_code)]
mod protocol_fixtures;

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use common::{DEFAULT_MODEL, MockServer, exec_binary};

fn run_native_profile(
    mock_url: &str,
    artifact_dir: &std::path::Path,
    extra_args: &[&str],
    extra_env: &[(&str, &str)],
) -> (i32, String, String) {
    let mut cmd = Command::new(exec_binary());
    cmd.arg("profile")
        .args(["--model", DEFAULT_MODEL])
        .args(["--tokenizer", &common::default_tokenizer()])
        .args(["--url", mock_url])
        .args(["--endpoint-type", "chat"])
        .arg("--streaming")
        .args(extra_args)
        .arg("--artifact-dir")
        .arg(artifact_dir)
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("MALLOC_ARENA_MAX", "2")
        // A caller-set `AIPERF_LOG` would hide propagation regressions: the
        // engine child inherits it directly. These tests must observe only
        // what the parent propagates.
        .env_remove("AIPERF_LOG")
        // Host color vars must not leak in either: forced color wraps
        // severity tokens in ANSI escapes, which can hide a leaked engine
        // INFO line from the literal " INFO " absence pins (false pass) and
        // break the -v " DEBUG " match (false fail). The captured sinks must
        // be plain under the default policy.
        .env_remove("CLICOLOR_FORCE")
        .env_remove("NO_COLOR")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, value) in extra_env {
        cmd.env(key, value);
    }

    run_native_command(cmd, None)
}

fn run_native_command(mut cmd: Command, input: Option<Vec<u8>>) -> (i32, String, String) {
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn native aiperf");
    // Protocol-v2 stdin is a live control pipe: EOF requests cancellation.
    // Keep it open until the child exits, just like the public parent does.
    let _control_input = input.map(|bytes| {
        let mut stdin = child.stdin.take().expect("protocol stdin pipe");
        stdin.write_all(&bytes).expect("write typed run");
        stdin.write_all(b"\n").expect("terminate request frame");
        stdin
    });
    // Drain both pipes concurrently to prevent child blockage on full buffers.
    let mut out = child.stdout.take().expect("child stdout");
    let mut err = child.stderr.take().expect("child stderr");
    let out_thread = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        out.read_to_end(&mut bytes).expect("read native stdout");
        String::from_utf8_lossy(&bytes).into_owned()
    });
    let err_thread = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        err.read_to_end(&mut bytes).expect("read native stderr");
        String::from_utf8_lossy(&bytes).into_owned()
    });

    let deadline = Instant::now() + Duration::from_secs(180);
    let status = loop {
        match child.try_wait().expect("try_wait") {
            Some(status) => break status,
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                break child.wait().expect("wait after kill");
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    };
    let stdout = out_thread.join().expect("stdout reader");
    let stderr = err_thread.join().expect("stderr reader");
    (status.code().unwrap_or(-1), stdout, stderr)
}

#[test]
fn offline_logging_honors_tokenizer_override_with_cold_repository_cache() {
    const CHILD: &str = "LOGGING_OVERRIDE_REGRESSION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // Isolate the harness override from parallel tests without mutating
        // process-global environment in this test executable.
        let qualified = concat!(
            module_path!(),
            "::offline_logging_honors_tokenizer_override_with_cold_repository_cache"
        );
        let (_, name) = qualified
            .split_once("::")
            .expect("crate-qualified test name");
        let output = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                name,
                "--nocapture",
                "--include-ignored",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env("AIPERF_E2E_TOKENIZER", "cl100k_base")
            .output()
            .expect("spawn isolated regression");
        assert!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout).contains("test result: ok. 1 passed;"),
            "isolated offline logging regression must execute exactly one passing test:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let mock = MockServer::start();
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = tempfile::tempdir().expect("cold cache");
    let cache_path = cache.path().to_str().expect("utf-8 cache path");
    let (exit, stdout, stderr) = run_native_profile(
        &mock.url,
        dir.path(),
        &["--request-count", "2", "--concurrency", "1"],
        &[
            ("HF_HOME", cache_path),
            ("HF_HUB_CACHE", cache_path),
            ("AIPERF_CACHE_DIR", cache_path),
        ],
    );
    assert_eq!(
        exit, 0,
        "offline run with builtin override failed:\n{stderr}"
    );
    let log = std::fs::read_to_string(dir.path().join("logs/aiperf.log")).expect("log");
    for output in [&log, &stdout, &stderr] {
        assert_no_fabricated_parent_phase_status(output);
        assert!(!output.to_lowercase().contains("warmup"), "{output}");
    }
    assert_file_only_run_lifecycle(&log, &stdout, &stderr);
}

fn assert_file_only_run_lifecycle(log: &str, stdout: &str, stderr: &str) {
    // These native milestones are log-file-only events.
    for milestone in ["AIPerf run started", "Native AIPerf run completed"] {
        assert!(log.contains(milestone), "{log}");
        for stream in [stdout, stderr] {
            assert!(!stream.contains(milestone), "{stream}");
        }
    }
}

#[test]
fn file_only_lifecycle_assertion_rejects_missing_or_console_milestones() {
    let log = "AIPerf run started\nNative AIPerf run completed";
    assert_file_only_run_lifecycle(log, "Starting AIPerf System", "");
    for milestone in ["AIPerf run started", "Native AIPerf run completed"] {
        assert!(
            std::panic::catch_unwind(|| {
                assert_file_only_run_lifecycle(&log.replace(milestone, ""), "", "");
            })
            .is_err()
        );
        for (stdout, stderr) in [(milestone, ""), ("", milestone)] {
            assert!(
                std::panic::catch_unwind(|| {
                    assert_file_only_run_lifecycle(log, stdout, stderr);
                })
                .is_err()
            );
        }
    }
}

fn assert_no_fabricated_parent_phase_status(output: &str) {
    // The child legitimately logs resolved phase lifecycle; only parent guesses are unsupported.
    for unsupported in [
        "Initialized 2 phase(s)",
        "Phase warmup started",
        "Phase warmup complete",
        "Phase profiling started",
        "Phase profiling complete",
    ] {
        assert!(
            !output.lines().any(|line| {
                (line.contains(" - profile - ") || line.contains("(profile.rs:"))
                    && line.contains(unsupported)
            }),
            "unsupported lifecycle claim {unsupported:?}:\n{output}"
        );
    }
}

#[tokio::test]
async fn profiling_only_logs_no_fabricated_warmup_or_phase_count() {
    let mock = MockServer::start();
    let dir = tempfile::tempdir().expect("tempdir");
    let (exit, stdout, stderr) = run_native_profile(
        &mock.url,
        dir.path(),
        &["--request-count", "2", "--concurrency", "1"],
        &[],
    );
    assert_eq!(exit, 0, "{stderr}");
    let log = std::fs::read_to_string(dir.path().join("logs/aiperf.log")).unwrap();
    for output in [&log, &stdout, &stderr] {
        assert_no_fabricated_parent_phase_status(output);
        // With no warmup configured, no sink may mention warmup at all,
        // including an engine line about a phase the run does not have.
        assert!(
            !output.to_lowercase().contains("warmup"),
            "no warmup is configured, so no output may mention it:\n{output}"
        );
    }
    assert!(log.contains(" - profile - INFO - Starting AIPerf System"));
    assert!(log.contains("Native AIPerf run completed"));
}

/// A run that fails engine-side dataset validation must not print
/// phase lifecycle lines for phases that never started.
#[tokio::test]
async fn invalid_dataset_produces_no_phase_lifecycle_lines() {
    let mock = MockServer::start();
    let dir = tempfile::tempdir().expect("tempdir");
    let dataset = dir.path().join("bad.jsonl");
    std::fs::write(&dataset, "this is not json\n").expect("write bad dataset");
    let (exit, stdout, stderr) = run_native_profile(
        &mock.url,
        dir.path(),
        &[
            "--request-count",
            "2",
            "--concurrency",
            "1",
            "--input-file",
            dataset.to_str().expect("utf-8 temp path"),
        ],
        &[],
    );
    // Runtime failure after argv parsing, per the documented exit-code policy.
    assert_eq!(exit, 1, "{stderr}");
    let log = std::fs::read_to_string(dir.path().join("logs/aiperf.log")).unwrap();
    for output in [&log, &stderr, &stdout] {
        assert!(
            !output.contains("Initialized")
                && !output.contains(" started |")
                && !output.contains(" complete |"),
            "a run rejected before execution must show no phase lifecycle in any sink:\n{output}"
        );
    }
}

#[tokio::test]
async fn native_front_door_writes_full_log_narrative() {
    let mock = MockServer::start();
    let dir = tempfile::tempdir().expect("tempdir");

    let (exit, stdout, stderr) = run_native_profile(
        &mock.url,
        dir.path(),
        &[
            "--request-count",
            "8",
            "--warmup-request-count",
            "2",
            "--concurrency",
            "2",
        ],
        &[],
    );
    assert_eq!(exit, 0, "native aiperf profile run should exit 0");

    let log_path = dir.path().join("logs").join("aiperf.log");
    let log = std::fs::read_to_string(&log_path)
        .unwrap_or_else(|e| panic!("logs/aiperf.log missing at {}: {e}", log_path.display()));

    assert_no_fabricated_parent_phase_status(&log);
    assert_no_fabricated_parent_phase_status(&stdout);
    assert_no_fabricated_parent_phase_status(&stderr);

    // The engine emits the real configured lifecycle — the resolved
    // phase list, then per-phase start/complete in execution order. (Each
    // engine worker logs its own shard's lines; the per-shard duplication is
    // a known quirk, so presence and order are pinned here, not uniqueness.)
    let ordered_milestones = [
        "Starting AIPerf System",
        "Initialized 2 phase(s): ['Warmup', 'Profiling']",
        "Phase warmup (warmup) started",
        "Phase warmup (warmup) complete",
        "Phase profiling (profiling) started",
        "Phase profiling (profiling) complete",
        "All credits completed",
        "Processing records results...",
        "Exporting all records",
        "Native AIPerf run completed",
    ];

    let mut search_from = 0usize;
    for milestone in ordered_milestones {
        let found = log[search_from..].find(milestone).unwrap_or_else(|| {
            panic!(
                "log/aiperf.log missing milestone {milestone:?} (after prior milestones).\n\
                 --- log ---\n{log}"
            )
        });
        search_from += found + milestone.len();
    }

    // Exactly one completion line, and internal naming stays at
    // DEBUG — invisible at the default INFO level everywhere.
    assert_eq!(
        log.matches("Native AIPerf run completed").count(),
        1,
        "the completion line must appear exactly once:\n{log}"
    );
    // The written export names are DEBUG too: like the oracle, the default
    // console lists exported files in the end-of-run summary, not the log.
    for internal in ["aiperf-v2.json", "exporter complete", "Exports written to"] {
        assert!(
            !log.contains(internal) && !stderr.contains(internal),
            "{internal:?} is internal detail and must not appear at INFO:\n{log}\n{stderr}"
        );
    }

    for output in [&stdout, &stderr, &log] {
        assert!(
            !output.contains("record retention path selected"),
            "internal retention diagnostic leaked at INFO: {output}"
        );
    }
    assert!(
        log.contains(" - INFO - "),
        "log should contain INFO-level lines in the oracle file format"
    );
    assert!(
        !log.contains(" - DEBUG - ") && !log.contains(" - TRACE - "),
        "default run must not emit DEBUG/TRACE lines"
    );
}

/// `--log-level ERROR` must filter the engine child exactly like the
/// parent — zero INFO lines on the console and in the durable file log.
#[tokio::test]
async fn error_log_level_filters_parent_engine_and_file() {
    let mock = MockServer::start();
    let dir = tempfile::tempdir().expect("tempdir");
    let (exit, stdout, stderr) = run_native_profile(
        &mock.url,
        dir.path(),
        &[
            "--request-count",
            "2",
            "--concurrency",
            "1",
            "--log-level",
            "ERROR",
        ],
        &[],
    );
    assert_eq!(exit, 0, "{stderr}");
    let log = std::fs::read_to_string(dir.path().join("logs/aiperf.log")).unwrap();
    for console in [&stdout, &stderr] {
        assert!(
            !console.contains(" INFO "),
            "engine INFO lines must not reach the console at ERROR:\n{console}"
        );
    }
    assert!(
        !log.contains(" INFO "),
        "engine INFO lines must not reach logs/aiperf.log at ERROR:\n{log}"
    );
}

/// `-v` must raise the engine child to DEBUG, not just the parent.
/// Parent file-log lines name an `aiperf` crate source file; an engine DEBUG line
/// names a runtime-side one.
#[tokio::test]
async fn verbose_reaches_the_engine_child() {
    let mock = MockServer::start();
    let dir = tempfile::tempdir().expect("tempdir");
    let (exit, _stdout, stderr) = run_native_profile(
        &mock.url,
        dir.path(),
        &["--request-count", "2", "--concurrency", "1", "-v"],
        &[],
    );
    assert_eq!(exit, 0, "{stderr}");
    let log = std::fs::read_to_string(dir.path().join("logs/aiperf.log")).unwrap();
    assert!(
        log.lines()
            .any(|line| line.contains(" - DEBUG - ") && !line.contains(" - profile - ")),
        "expected engine-side DEBUG lines in logs/aiperf.log:\n{log}"
    );
}

/// Inspect actual parent records and forwarded engine records, not only the
/// resolved directive: both must follow YAML unless env/argv explicitly wins.
#[tokio::test]
async fn yaml_logging_updates_parent_and_execution_child_raw_sinks() {
    let mock = MockServer::start();
    for (yaml, extra_args, extra_env, debug, info) in [
        ("DEBUG", vec![], vec![], true, true),
        ("NOTICE", vec![], vec![], false, false),
        (
            "DEBUG",
            vec![],
            vec![("AIPERF_LOG", "notice")],
            false,
            false,
        ),
        ("NOTICE", vec!["--log-level=debug"], vec![], true, true),
    ] {
        let directory = tempfile::tempdir().expect("tempdir");
        let config = directory.path().join("config.yaml");
        std::fs::write(
            &config,
            format!(
                r#"schemaVersion: "2.0"
benchmark:
  model: {DEFAULT_MODEL}
  endpoint: {{url: {}, type: chat, streaming: true}}
  dataset:
    type: synthetic
    entries: 2
    prompts: {{isl: 8, osl: 4}}
  phases: {{type: concurrency, requests: 2, concurrency: 1}}
  logging:
    level: {yaml}
"#,
                mock.url
            ),
        )
        .expect("write logging config");
        let artifact = directory.path().join("artifacts");
        let mut args = vec![
            "--config",
            config.to_str().expect("config path"),
            "--request-count",
            "2",
            "--concurrency",
            "1",
            "--workers-max",
            "1",
            "--no-gpu-telemetry",
            "--random-seed",
            "42",
        ];
        args.extend(extra_args);
        let (exit, stdout, stderr) = run_native_profile(&mock.url, &artifact, &args, &extra_env);
        assert_eq!(exit, 0, "{yaml}: {stdout}\n{stderr}");
        let log = std::fs::read_to_string(artifact.join("logs/aiperf.log")).expect("log");
        for text in [&stdout, &log] {
            // These records have different owners: binding is in the parent;
            // retention selection is inside the execution child.
            for marker in ["file logging initialized", "record retention path selected"] {
                assert_eq!(text.contains(marker), debug, "{yaml}/{marker}: {text}");
            }
            assert!(
                text.contains("Phase profiling (profiling) started"),
                "{text}"
            );
        }
        for marker in ["AIPerf run started", "Native AIPerf run completed"] {
            assert_eq!(log.contains(marker), info, "{yaml}/{marker}: {log}");
        }
        if !info {
            assert!(!log.contains(" - INFO - "), "{log}");
            assert!(!log.contains(" - DEBUG - "), "{log}");
        }
    }
}

fn logging_run(
    artifact: &std::path::Path,
    url: &str,
    level: &str,
    groups: u32,
) -> aiperf_core::config::model::BenchmarkRun {
    let request = protocol_fixtures::direct_request(serde_json::json!({
        "protocol_version": 2,
        "run": {
        "benchmark_id": format!("logging-{level}-{groups}"),
        "artifact_dir": artifact,
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": DEFAULT_MODEL}]},
            "endpoint": {"type": "chat", "urls": [url], "streaming": true},
            "tokenizer": {
                "name": common::default_tokenizer(), "revision": "main",
                "trust_remote_code": false, "apply_chat_template": false
            },
            "logging": {"level": level},
            "datasets": [{
                "type": "synthetic", "entries": 2, "sampling": "sequential",
                "turn_delay_ratio": 1.0,
                "prompts": {"batch_size": 1, "isl": {"mean": 8.0, "stddev": 0.0}, "random_corpus_style": "vllm"}
            }],
            "phases": [{
                "name": "profiling", "type": "concurrency", "exclude_from_results": false,
                "concurrency": groups, "requests": 2,
                "cancellation": {"rate": 0.0, "delay": 0.001}
            }],
            "transport": {"type": "http"},
            "runtime": {"workers": groups, "worker_groups": groups}
        },
        "cli_command": null, "label": "", "random_seed": 42,
        "planned_replay_traces": [], "sweep_id": null,
        "trial": 0, "variation": null, "variables": {}
        }
    }));
    serde_json::from_value(request["run"].clone()).expect("typed logging run")
}

fn run_logging_consumer(
    mode: &str,
    groups: u32,
    level: &str,
    override_env: Option<&str>,
    url: &str,
) {
    let directory = tempfile::tempdir().expect("tempdir");
    let artifact = directory.path().join("artifacts");
    let request = aiperf_core::protocol::runner_v2::RunRequestV2 {
        protocol_version: 2,
        run: logging_run(&artifact, url, level, groups),
    };
    let input = directory.path().join("run.json");
    let mut command = Command::new(exec_binary());
    let control_input;
    if mode == "controller" {
        control_input = None;
        // The public mounted-run producer must apply cfg.logging before it
        // constructs the private execution child's AIPERF_LOG overlay.
        std::fs::write(&input, serde_json::to_vec(&request.run).unwrap()).unwrap();
        command.args(["controller", "--benchmark-run"]).arg(&input);
        command.stdin(Stdio::null());
    } else {
        // Typed serialization owns the complete strict direct wire, including
        // nullable defaults; this is not the public controller's bare run.
        control_input = Some(serde_json::to_vec(&request).unwrap());
        command.arg("--execute-v2");
        command.stdin(Stdio::piped());
    }
    let api_port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("reserve controller API port")
        .local_addr()
        .expect("controller API address")
        .port();
    command
        .env_remove("AIPERF_LOG")
        .env_remove("AIPERF_LOG_TRANSPORT")
        .env_remove("AIPERF_WORKER_GROUP_ID")
        .env_remove("AIPERF_WORKER_GROUP_COUNT")
        .env("AIPERF_K8S_PORT_API_SERVICE", api_port.to_string())
        .env("AIPERF_DISTRIBUTED_LAUNCHER", "local")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("NO_COLOR", "1")
        .env("CLICOLOR_FORCE", "0")
        .env("PYTHONIOENCODING", "utf-8");
    if let Some(directive) = override_env {
        command.env("AIPERF_LOG", directive);
    }
    let (exit, stdout, stderr) = run_native_command(command, control_input);
    assert_eq!(exit, 0, "{mode}/{groups}/{level}: {stdout}\n{stderr}");
    let events: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("protocol event, not a console log"))
        .collect();
    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["event"], "run_terminal", "{stdout}");
    assert_eq!(terminal["outcome"], "succeeded", "{stdout}");
    let expected = override_env.unwrap_or(level);
    let debug = expected.eq_ignore_ascii_case("debug");
    if mode == "controller" {
        // A parent-specific record proves the role itself reloaded; child
        // records alone would also pass if only direct admission were fixed.
        assert_eq!(
            stderr.contains("controller API listener ready"),
            debug,
            "{stderr}"
        );
    }
    assert_eq!(
        stderr.contains("record retention path selected"),
        debug,
        "{stderr}"
    );
    assert!(
        stderr.contains("Phase profiling (profiling) started"),
        "{stderr}"
    );
    if expected.eq_ignore_ascii_case("notice") {
        assert!(
            !stderr.contains(
                "executing controller-issued credits instead of an autonomous phase loop"
            ),
            "{stderr}"
        );
        // A direct multi-group run has no inherited env overlay: workers only
        // learn the level after fetching their run. Pre-fetch bootstrap INFO
        // is not run-level output and is deliberately outside this assertion.
        if mode == "controller" || groups == 1 {
            assert!(!stderr.contains(" INFO "), "{stderr}");
            assert!(!stderr.contains(" DEBUG "), "{stderr}");
        }
    }
    if groups > 1 {
        assert!(
            artifact.join("distributed-heartbeat.json").is_file(),
            "{stdout}\n{stderr}"
        );
        if debug {
            // The NOTICE absence control above must have a positive companion
            // from the same post-fetch worker path, not only bootstrap INFO.
            assert!(
                stderr.contains(
                    "executing controller-issued credits instead of an autonomous phase loop"
                ),
                "{stderr}"
            );
        }
    }
}

#[tokio::test]
async fn direct_protocol_logging_uses_the_typed_run_without_a_parent_overlay() {
    let mock = MockServer::start();
    for groups in [1, 2] {
        if groups > 1 && !cfg!(feature = "distributed") {
            continue;
        }
        for level in ["DEBUG", "NOTICE"] {
            run_logging_consumer("direct", groups, level, None, &mock.url);
        }
    }
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn mounted_controller_logging_reaches_execution_and_worker_groups() {
    let mock = MockServer::start();
    for groups in [1, 2] {
        for (level, environment) in [("DEBUG", None), ("NOTICE", None), ("DEBUG", Some("notice"))] {
            run_logging_consumer("controller", groups, level, environment, &mock.url);
        }
    }
}

/// The oracle's preflight `logging.basicConfig` stderr
/// handler echoes every record until the system controller's logging handoff:
/// `Starting AIPerf System`, the resolver chain's tokenizer lines, then the
/// controller constructor's `--osl` advisory, each under its Python logger
/// name in `%(asctime)s - %(name)s - %(levelname)s - %(message)s`. Nothing
/// after the handoff reaches stderr, and stdout keeps the same order.
#[tokio::test]
async fn pre_handoff_lines_also_reach_stderr_in_the_oracle_format() {
    let mock = MockServer::start();
    let dir = tempfile::tempdir().expect("tempdir");
    let (exit, stdout, stderr) = run_native_profile(
        &mock.url,
        dir.path(),
        // An authored seed: an unauthored one adds a native-only INFO line
        // (no oracle counterpart) inside the window.
        &[
            "--request-count",
            "2",
            "--concurrency",
            "1",
            "--osl",
            "4",
            "--random-seed",
            "42",
        ],
        &[],
    );
    assert_eq!(exit, 0, "{stderr}");
    let record = regex::Regex::new(
        r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - ([\w.]+) - (INFO|WARNING) - (.*)$",
    )
    .unwrap();
    let echoed: Vec<(String, String, String)> = stderr
        .lines()
        .filter_map(|line| record.captures(line))
        .map(|caps| (caps[1].to_owned(), caps[2].to_owned(), caps[3].to_owned()))
        .collect();
    assert!(
        echoed.len() >= 2,
        "expected the pre-handoff echo on stderr:\n{stderr}"
    );
    assert_eq!(
        echoed[0],
        (
            "aiperf.cli_runner._single_run".to_owned(),
            "INFO".to_owned(),
            "Starting AIPerf System".to_owned()
        ),
        "{stderr}"
    );
    let last = echoed.last().unwrap();
    assert_eq!((last.0.as_str(), last.1.as_str()), ("aiperf", "WARNING"));
    assert!(
        last.2.starts_with("Using --osl without ignore_eos"),
        "{stderr}"
    );
    for (logger, _, message) in &echoed[1..echoed.len() - 1] {
        assert_eq!(logger, "aiperf.config.resolution.resolvers", "{stderr}");
        assert!(
            message.contains("okenizer") || message.contains("HF offline"),
            "{stderr}"
        );
    }
    // Stdout carries the same lines, the advisory after the tokenizer lines
    // and before anything the oracle logs after its handoff.
    let position = |needle: &str| stdout.lines().position(|line| line.contains(needle));
    let advisory = position("Using --osl without ignore_eos").expect("advisory on stdout");
    if let Some(validated) = position("tokenizer validated") {
        assert!(validated < advisory, "{stdout}");
    }
    let started = position("Phase profiling (profiling) started").expect("phase line");
    assert!(advisory < started, "{stdout}");
    assert!(
        !stderr.contains("Phase profiling"),
        "post-handoff lines must not reach stderr:\n{stderr}"
    );
}

#[tokio::test]
async fn truncation_policy_logs_replace_the_osl_advisory_and_warn_on_ignore_eos() {
    let mock = MockServer::start();
    let dir = tempfile::tempdir().expect("tempdir");
    let (exit, stdout, stderr) = run_native_profile(
        &mock.url,
        dir.path(),
        &[
            "--request-count",
            "1",
            "--concurrency",
            "1",
            "--osl",
            "4",
            "--random-seed",
            "42",
            "--end-conversation-on-truncation",
            "--extra-inputs",
            "ignore_eos:true",
        ],
        &[],
    );
    assert_eq!(exit, 0, "{stderr}");
    let info = "end_conversation_on_truncation enabled (explicitly set): a conversation ends \
                after any turn truncated by the output-token cap, and its remaining turns are \
                skipped";
    let warning = "ignore_eos is set while end_conversation_on_truncation is enabled: every turn \
                   will run to the output-token cap, so every multi-turn conversation ends after \
                   its first turn. Drop ignore_eos or pass --no-end-conversation-on-truncation.";
    assert!(stdout.contains(info), "missing info line:\n{stdout}");
    assert!(stderr.contains(info), "missing stderr info line:\n{stderr}");
    assert!(
        stderr.contains("aiperf.controller.system_controller"),
        "truncation lines must use the pre-handoff controller logger:\n{stderr}"
    );
    assert!(
        stdout.contains(warning),
        "missing conflict warning:\n{stdout}"
    );
    assert!(
        stderr.contains(warning),
        "missing stderr conflict warning:\n{stderr}"
    );
    assert!(
        !stdout.contains("Using --osl without ignore_eos"),
        "ignore_eos independently suppresses the advisory; the separate case below must isolate the truncation guard:\n{stdout}"
    );

    // Isolate truncation-specific suppression from ignore_eos's own advisory
    // predicate: removing the new truncation guard must fail this case.
    let dir = tempfile::tempdir().expect("tempdir");
    let (exit, stdout, stderr) = run_native_profile(
        &mock.url,
        dir.path(),
        &[
            "--request-count",
            "1",
            "--concurrency",
            "1",
            "--osl",
            "4",
            "--random-seed",
            "42",
            "--end-conversation-on-truncation",
        ],
        &[],
    );
    assert_eq!(exit, 0, "{stderr}");
    assert!(stdout.contains(info), "missing info line:\n{stdout}");
    assert!(stderr.contains(info), "missing stderr info line:\n{stderr}");
    assert!(
        !stdout.contains("Using --osl without ignore_eos"),
        "truncation alone must suppress the contradictory OSL advisory:\n{stdout}"
    );
}
