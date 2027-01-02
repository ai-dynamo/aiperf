// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Standalone fast e2e coverage for the socket-free `aiperf --dry-run` path.
//!
//! Every test launches the product binary through the same subprocess and
//! artifact boundary used by the full e2e suite. No mock server, URL, network,
//! or wall-clock inference delay is involved.

use crate::common;
use common::{
    Artifacts, ISL, ITL_MS, OSL, TTFT_MS, assert_credits_balanced, assert_request_count,
    assert_turn_indices_sequential, run, run_config,
};

fn readiness_profile_command(artifact_dir: &std::path::Path) -> std::process::Command {
    let mut command = std::process::Command::new(common::binary());
    command.args([
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--endpoint-type",
        "chat",
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--request-count",
        "2",
        "--workers-max",
        "1",
        "--synthetic-input-tokens-mean",
        "20",
        "--synthetic-input-tokens-stddev",
        "0",
        "--output-tokens-mean",
        "4",
        "--output-tokens-stddev",
        "0",
        "--artifact-dir",
    ]);
    command.arg(artifact_dir);
    command.env_remove("AIPERF_WORKER_GROUP_ID");
    command.env_remove("AIPERF_WORKER_GROUP_COUNT");
    command
}

#[test]
fn simulated_dry_run_rejects_content_server_at_plan_time() {
    let refused = run(&["--content-server"]);
    let diagnostics = refused.diagnostics();
    assert_eq!(refused.output.status.code(), Some(1), "{diagnostics}");
    for expected in [
        "content_server is incompatible with transport.type=dry_run and transport.clock=sim",
        "--dry-run-clock real",
        "--no-content-server",
    ] {
        assert!(diagnostics.contains(expected), "{diagnostics}");
    }
    assert!(
        !diagnostics.contains("timers are disabled"),
        "{diagnostics}"
    );
    assert!(
        !refused.artifacts.dir.join("inputs.json").exists(),
        "plan-time refusal must not start the engine: {diagnostics}"
    );
}

fn assert_warning_terminal_publication(fails_export: bool) {
    let directory = tempfile::tempdir().unwrap();
    if fails_export {
        std::fs::create_dir(directory.path().join("profile_export_aiperf.csv")).unwrap();
    }
    let output = readiness_profile_command(directory.path())
        .args(["--ui", "none"])
        .env("AIPERF_LOG", "warn")
        .env("NO_COLOR", "1")
        .env("CLICOLOR_FORCE", "0")
        .env("COLUMNS", "200")
        .env("PYTHONIOENCODING", "utf-8")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(i32::from(fails_export)),
        "stdout={stdout}\nstderr={stderr}"
    );
    assert!(!stdout.contains("Starting AIPerf System"), "{stdout}");
    let advisory = "Using --osl without ignore_eos or min_tokens";
    let log = std::fs::read_to_string(directory.path().join("logs/aiperf.log")).unwrap();
    for (sink, text) in [
        ("stdout", stdout.as_ref()),
        ("stderr", stderr.as_ref()),
        ("file", log.as_str()),
    ] {
        assert_eq!(text.matches(advisory).count(), 1, "{sink}: {text}");
    }
    let advisory_at = stdout.find(advisory).unwrap();
    let summary_at = stdout
        .find("Benchmark Duration")
        .unwrap_or_else(|| panic!("missing summary: {stdout}"));
    assert!(advisory_at < summary_at, "late advisory: {stdout}");
    assert!(
        directory
            .path()
            .join(".aiperf_artifact_ownership.json")
            .is_file()
    );
    let readiness: serde_json::Value = serde_json::from_slice(
        &std::fs::read(directory.path().join(".aiperf_results_ready.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(readiness["ready"], true);
    assert_eq!(readiness["partial"], fails_export);
    assert_eq!(readiness["was_cancelled"], false);
    if fails_export {
        let error_at = stdout.find("AIPerf run failed").unwrap();
        let panel_at = stdout.find("AIPerf System Exit Errors").unwrap();
        assert!(summary_at < error_at && error_at < panel_at, "{stdout}");
        assert!(stdout.contains("export_failed"), "{stdout}");
        // WARNING filters out the child's INFO/NOTICE handoff lines. Flush
        // the advisory first but keep this window open for the failure echo.
        for (sink, text) in [
            ("stdout", stdout.as_ref()),
            ("stderr", stderr.as_ref()),
            ("file", log.as_str()),
        ] {
            assert_eq!(
                text.matches("AIPerf run failed").count(),
                1,
                "{sink}: {text}"
            );
        }
        assert!(stderr.find(advisory).unwrap() < stderr.find("AIPerf run failed").unwrap());
    } else {
        let timestamp = regex::Regex::new(r"(?m)^\d{2}:\d{2}:\d{2}\.\d{3} ").unwrap();
        assert!(stdout[summary_at..].contains("Log File:"), "{stdout}");
        assert!(
            !timestamp.is_match(&stdout[summary_at..]),
            "late log: {stdout}"
        );
        for text in [stdout.as_ref(), stderr.as_ref(), log.as_str()] {
            assert!(!text.contains("AIPerf run failed"), "{text}");
        }
        assert!(!stdout.contains("AIPerf System Exit Errors"), "{stdout}");
    }
}

#[test]
fn warning_success_flushes_advisory_before_summary() {
    assert_warning_terminal_publication(false);
}

#[test]
fn warning_export_failure_flushes_advisory_before_summary_and_terminal_error() {
    assert_warning_terminal_publication(true);
}

#[test]
fn public_rerun_archives_older_analysis_family_without_claiming_its_directory() {
    let directory = tempfile::tempdir().unwrap();
    let first = readiness_profile_command(directory.path())
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    // An older completed run has no names-only manifest. Its known analysis
    // leaves must survive even when the next run does not request analysis.
    std::fs::remove_file(directory.path().join(".aiperf_artifact_ownership.json")).unwrap();
    let names = [
        "dataset_analysis.txt",
        "dataset_analysis.json",
        "dataset_analysis.csv",
        "dataset_analysis.html",
    ];
    for name in names {
        std::fs::write(directory.path().join(name), name.as_bytes()).unwrap();
    }
    let sentinel = directory.path().join("dataset_analysis-user.txt");
    std::fs::write(&sentinel, b"user-owned\n").unwrap();
    let second = readiness_profile_command(directory.path())
        .output()
        .unwrap();
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    let history = directory.path().join(".aiperf-history/run-0001");
    for name in names {
        assert_eq!(std::fs::read(history.join(name)).unwrap(), name.as_bytes());
        assert!(!directory.path().join(name).exists());
    }
    assert_eq!(std::fs::read(sentinel).unwrap(), b"user-owned\n");
}

/// Inspect the real file-loader -> execution -> capture -> CSV boundary, not
/// just a synthesized DatasetAnalysis passed directly to the exporter.
#[test]
fn dataset_analysis_csv_round_trips_authored_ids_from_captured_dry_run() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("conversations.jsonl");
    let ids = ["a,b", "a\"b", "a\rb", "a\nb", "a\r\nb"];
    let body = ids
        .iter()
        .map(|id| {
            serde_json::json!({
                "session_id": id,
                "turns": [{"text": "hello", "output_length": 8}]
            })
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&source, format!("{body}\n")).unwrap();
    let artifacts = directory.path().join("artifacts");
    let mut request = common::graph_request(
        serde_json::json!({
            "type": "file", "format": "multi_turn", "path": source,
            "sampling": "sequential", "options": {}
        }),
        &artifacts,
        "dataset-analysis-csv-quoting",
    );
    request["run"]["random_seed"] = serde_json::json!(7);
    let cfg = &mut request["run"]["cfg"];
    cfg["phases"][0]["requests"] = serde_json::json!(ids.len());
    cfg["transport"] = serde_json::json!({
        "type": "dry_run", "clock": "sim", "ttft_ms": 10.0, "itl_ms": 2.0,
        "ttft_jitter_cv": 0.0, "itl_jitter_cv": 0.0
    });
    cfg["artifacts"] = serde_json::json!({
        "trace": false, "inputs_path": "inputs.json",
        "records_path": "profile_export.jsonl",
        "dataset_analysis_path": "dataset_analysis",
        "dataset_analysis_per_conversation": true
    });
    let output = common::run_execute_v2(&request);
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(common::terminal_envelope(&output)["success"], true);
    let captured = Artifacts {
        dir: artifacts.clone(),
    }
    .jsonl();
    let mut captured_ids: Vec<_> = captured
        .iter()
        .map(|record| record["metadata"]["conversation_id"].as_str().unwrap())
        .collect();
    let mut expected_ids = ids.to_vec();
    captured_ids.sort();
    expected_ids.sort();
    assert_eq!(
        captured_ids, expected_ids,
        "the authored ids must reach capture"
    );

    let bytes = std::fs::read(artifacts.join("dataset_analysis.csv")).unwrap();
    let expected_header = b"metric,avg,min,max,sum,p1,p5,p10,p25,p50,p75,p90,p95,p99,std\r\n";
    assert!(bytes.starts_with(expected_header));
    assert!(bytes.ends_with(b"\r\n"));
    let mut reader = csv::Reader::from_reader(bytes.as_slice());
    assert_eq!(reader.headers().unwrap().len(), 15);
    let mut conversation_metrics = Vec::new();
    for row in reader.records() {
        let row = row.expect("every captured-analysis CSV row has 15 fields");
        assert_eq!(row.len(), 15);
        if row[0].starts_with("conv[") {
            conversation_metrics.push(row[0].to_owned());
        }
    }
    let mut expected: Vec<_> = ids
        .iter()
        .flat_map(|id| [format!("conv[{id}]_isl"), format!("conv[{id}]_osl")])
        .collect();
    expected.sort();
    conversation_metrics.sort();
    assert_eq!(conversation_metrics, expected);
}

#[test]
fn success_completion_is_logged_exactly_once_in_the_artifact_log() {
    let directory = tempfile::tempdir().unwrap();
    let output = readiness_profile_command(directory.path())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let log = std::fs::read_to_string(directory.path().join("logs/aiperf.log")).unwrap();
    assert_eq!(
        log.matches("AIPerf run completed").count(),
        1,
        "exactly one completion event must reach the raw artifact log:\n{log}",
    );
    assert!(log.contains("Native AIPerf run completed"), "{log}");
    for (name, bytes) in [("stdout", &output.stdout), ("stderr", &output.stderr)] {
        let text = String::from_utf8_lossy(bytes);
        assert_eq!(
            text.matches("AIPerf run completed").count(),
            0,
            "the authoritative completion event is file-only; {name}:\n{text}",
        );
        assert!(!text.contains("AIPerf run failed"), "{name}:\n{text}");
    }
    assert!(!log.contains("AIPerf run failed"), "{log}");
}

/// The operator-authored `--artifact-dir` may be a symlink alias. A completed
/// run must then publish its ownership manifest into the target instead of
/// exiting non-zero after the benchmark finished.
#[cfg(unix)]
#[test]
fn symlinked_artifact_root_completes_and_publishes_the_ownership_manifest() {
    let parent = tempfile::tempdir().unwrap();
    let target = parent.path().join("artifacts");
    std::fs::create_dir(&target).unwrap();
    let alias = parent.path().join("artifact-alias");
    std::os::unix::fs::symlink(&target, &alias).unwrap();

    let output = readiness_profile_command(&alias).output().unwrap();
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(target.join(".aiperf_artifact_ownership.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["schema_version"], 1);
    assert!(
        manifest["files"]
            .as_array()
            .unwrap()
            .iter()
            .any(|file| file.as_str() == Some("aiperf-v2.json")),
        "{manifest}"
    );
    assert!(
        target.join("logs/aiperf.log").is_file(),
        "the run log must follow the same alias into the target"
    );
}

#[test]
fn local_readiness_is_complete_only_after_successful_export() {
    let directory = tempfile::tempdir().unwrap();
    let output = readiness_profile_command(directory.path())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let artifacts = Artifacts {
        dir: directory.path().to_path_buf(),
    };
    assert_eq!(artifacts.native_report()["schema_version"], "2.0");
    assert_eq!(artifacts.summary()["request_count"]["avg"], 2.0);
    let marker: serde_json::Value = serde_json::from_slice(
        &std::fs::read(directory.path().join(".aiperf_results_ready.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        marker,
        serde_json::json!({
            "ready": true,
            "was_cancelled": false,
            "partial": false,
            "terminal_phase": "Succeeded",
        }),
    );
    for row in artifacts.jsonl() {
        let metadata = &row["metadata"];
        // The oracle's raw-record writer excludes absent timing values
        // with model_dump(exclude_none=True).
        for field in ["credit_issued_ns", "request_start_ns", "request_end_ns"] {
            assert!(metadata.get(field).is_none(), "{field} must stay absent");
        }
        assert!(metadata.get("request_ack_ns").is_none());
        assert!(metadata["request_start_monotonic_ns"].is_number());
    }
}

#[test]
fn local_primary_export_failure_retains_authority_and_partial_readiness() {
    let directory = tempfile::tempdir().unwrap();
    let blocked = directory.path().join("profile_export_aiperf.csv");
    std::fs::create_dir(&blocked).unwrap();
    let sentinel = blocked.join("user-owned.txt");
    std::fs::write(&sentinel, "do not replace this directory").unwrap();
    let output = readiness_profile_command(directory.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(diagnostics.contains("export_failed"), "{diagnostics}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    // The native terminal diagnostic lives once on stdout, not on the startup stderr mirror.
    assert_eq!(stdout.matches("AIPerf run failed").count(), 1, "{stdout}");
    assert_eq!(stderr.matches("AIPerf run failed").count(), 0, "{stderr}");
    // The displayed summary precedes the failure record (the log-then-raise
    // ordering): the child publishes its console summary before the
    // export-failed terminal, and the owner's post-drain presentation prints
    // the summary, then the ERROR, then the exit-errors panel.
    let summary_at = stdout
        .find("Benchmark Duration")
        .unwrap_or_else(|| panic!("missing displayed summary:\n{stdout}"));
    let error_at = stdout
        .find("AIPerf run failed")
        .expect("failure record present (asserted above)");
    assert!(
        summary_at < error_at,
        "the displayed summary must precede the failure record:\n{stdout}"
    );
    let panel_at = stdout
        .find("AIPerf System Exit Errors")
        .unwrap_or_else(|| panic!("missing exit-errors panel:\n{stdout}"));
    assert!(
        error_at < panel_at,
        "the failure record must precede the exit-errors panel:\n{stdout}"
    );
    let log = std::fs::read_to_string(directory.path().join("logs/aiperf.log")).unwrap();
    assert_eq!(log.matches("AIPerf run failed").count(), 1, "{log}");
    for text in [stdout.as_ref(), stderr.as_ref(), log.as_str()] {
        assert_eq!(text.matches("AIPerf run completed").count(), 0, "{text}");
    }
    let artifacts = Artifacts {
        dir: directory.path().to_path_buf(),
    };
    assert!(artifacts.native_report().is_object());
    assert_eq!(artifacts.summary()["request_count"]["avg"], 2.0);
    assert_eq!(
        std::fs::read_to_string(sentinel).unwrap(),
        "do not replace this directory"
    );
    let marker: serde_json::Value = serde_json::from_slice(
        &std::fs::read(directory.path().join(".aiperf_results_ready.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(marker["ready"], true);
    assert_eq!(marker["partial"], true);
    assert_eq!(marker["was_cancelled"], false);
    assert!(!marker["failed_exporters"].as_array().unwrap().is_empty());
}

#[test]
fn phase_export_failure_keeps_root_artifacts_and_still_fails_the_native_run() {
    for is_worker_partition in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        let blocked = directory.path().join("phases/warmup");
        std::fs::create_dir_all(blocked.parent().unwrap()).unwrap();
        std::fs::write(&blocked, "operator-owned phase directory blocker").unwrap();
        let mut command = readiness_profile_command(directory.path());
        command.args([
            "--warmup-request-count",
            "2",
            "--export-level",
            "raw",
            "--export-outputs-json",
        ]);
        if is_worker_partition {
            command
                .env("AIPERF_WORKER_GROUP_ID", "0")
                .env("AIPERF_WORKER_GROUP_COUNT", "1")
                // The direct boundary refuses launcher-only worker-group wiring
                // without the explicit solo-debug opt-in (identity partition only).
                .env("AIPERF_WORKER_GROUP_SOLO_DEBUG", "1");
        }
        let output = command.output().unwrap();
        let diagnostics = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert_eq!(output.status.code(), Some(1), "{diagnostics}");
        assert!(diagnostics.contains("execution_failed"), "{diagnostics}");
        assert!(diagnostics.contains("warmup"), "{diagnostics}");
        assert!(
            diagnostics.contains("phase artifact export failed"),
            "{diagnostics}"
        );
        if is_worker_partition {
            // With no controller attached this is an early-return witness, not
            // shipping or controller-terminal coverage. Worker partitions must
            // retain the base failure boundary, before inputs.json is written.
            assert!(!directory.path().join("inputs.json").exists());
            assert!(!diagnostics.contains("deferring local failure"));
        } else {
            for name in [
                "profile_export.jsonl",
                "profile_export_raw.jsonl",
                "inputs.json",
                "outputs.json",
            ] {
                let bytes = std::fs::read(directory.path().join(name)).unwrap_or_else(|error| {
                    panic!("missing root artifact {name}: {error}; {diagnostics}")
                });
                assert!(!bytes.is_empty(), "empty root artifact {name}");
            }
            // Engine warnings use its stderr channel, but the public parent
            // renders parsed child logs to stdout at the default log level.
            assert!(
                String::from_utf8_lossy(&output.stdout).contains("deferring local failure"),
                "{diagnostics}"
            );
            assert!(!directory.path().join(".aiperf_results_ready.json").exists());
        }
        for name in [
            "profile_export_aiperf.json",
            "profile_export_aiperf.csv",
            "aiperf-v2.json",
        ] {
            assert!(!directory.path().join(name).exists(), "unexpected {name}");
        }
        let manifest: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join("phase_manifest.json")).unwrap(),
        )
        .unwrap();
        let phases = manifest["phases"].as_array().unwrap();
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0]["total_request_count"], 2);
        assert!(phases[0].get("metrics_json").is_none());
        assert!(phases[1]["metrics_json"].is_string());
        assert!(
            directory
                .path()
                .join("phases/profiling/profile_export_aiperf.json")
                .is_file()
        );
        assert_eq!(
            std::fs::read_to_string(blocked).unwrap(),
            "operator-owned phase directory blocker",
        );
    }
}

#[test]
fn single_worker_partition_does_not_publish_local_complete_readiness() {
    // Exercise the coordinator's worker-partition boundary even at count one;
    // a full controller/worker transport run has separate distributed coverage.
    let directory = tempfile::tempdir().unwrap();
    let output = readiness_profile_command(directory.path())
        .env("AIPERF_WORKER_GROUP_ID", "0")
        .env("AIPERF_WORKER_GROUP_COUNT", "1")
        // The direct boundary refuses launcher-only worker-group wiring without
        // the explicit solo-debug opt-in (identity partition only).
        .env("AIPERF_WORKER_GROUP_SOLO_DEBUG", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let artifacts = Artifacts {
        dir: directory.path().to_path_buf(),
    };
    assert!(artifacts.native_report().is_object());
    assert_eq!(artifacts.summary()["request_count"]["avg"], 2.0);
    assert!(!directory.path().join(".aiperf_results_ready.json").exists());
}

/// Combined stdout+stderr plus the exit code of a profile run against a fresh
/// artifact dir, for refusal assertions.
fn run_refusal_probe(
    extra_env: &[(&str, &str)],
) -> (std::process::Output, String, tempfile::TempDir) {
    let directory = tempfile::tempdir().unwrap();
    let mut command = readiness_profile_command(directory.path());
    command.env("AIPERF_LOG", "warn");
    for (name, value) in extra_env {
        command.env(name, value);
    }
    let output = command.output().unwrap();
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (output, diagnostics, directory)
}

/// A manually injected `AIPERF_WORKER_GROUP_ID` is internal controller→worker-group
/// launch wiring with no issuer on the direct execution path: honoring it would skip
/// controller promotion and run a degenerate solo worker-group slice whose report is
/// indistinguishable from a complete run. The boundary must fail closed instead.
#[test]
fn forged_worker_group_identity_on_plain_profile_fails_closed() {
    let (output, diagnostics, directory) = run_refusal_probe(&[
        ("AIPERF_WORKER_GROUP_ID", "0"),
        ("AIPERF_WORKER_GROUP_COUNT", "4"),
    ]);
    assert_ne!(
        output.status.code(),
        Some(0),
        "a forged worker-group identity must not exit successfully: {diagnostics}"
    );
    assert!(
        diagnostics.contains("AIPERF_WORKER_GROUP_ID"),
        "the refusal must name the offending wiring: {diagnostics}"
    );
    assert!(
        !directory.path().join("profile_export_aiperf.json").exists(),
        "a refused run must not write a plausible report: {diagnostics}"
    );
}

/// `AIPERF_WORKER_GROUP_ID` alone (no count) still suppresses controller promotion, so a
/// `worker_groups > 1` config would run as one silent non-distributed process. The id's
/// presence is what the boundary refuses, independent of whether the pair parses.
#[test]
fn worker_group_id_without_a_valid_partition_fails_closed() {
    for env in [
        &[("AIPERF_WORKER_GROUP_ID", "0")][..],
        &[
            ("AIPERF_WORKER_GROUP_ID", "0"),
            ("AIPERF_WORKER_GROUP_COUNT", "0"),
        ][..],
        &[
            ("AIPERF_WORKER_GROUP_ID", "7"),
            ("AIPERF_WORKER_GROUP_COUNT", "4"),
        ][..],
    ] {
        let (output, diagnostics, _directory) = run_refusal_probe(env);
        assert_ne!(
            output.status.code(),
            Some(0),
            "env {env:?} must be refused: {diagnostics}"
        );
        assert!(
            diagnostics.contains("AIPERF_WORKER_GROUP_ID"),
            "the refusal must name the offending wiring for {env:?}: {diagnostics}"
        );
    }
}

/// Controller-provisioned phase ordinal bases shift the run-global issuance sequence;
/// nothing on the direct boundary ever issues them, so their presence is forged wiring.
#[test]
fn forged_phase_ordinal_bases_fail_closed() {
    let (output, diagnostics, _directory) = run_refusal_probe(&[(
        "AIPERF_WORKER_GROUP_PHASE_ORDINAL_BASES",
        "{\"profiling\": 1000}",
    )]);
    assert_ne!(
        output.status.code(),
        Some(0),
        "forged phase ordinal bases must not exit successfully: {diagnostics}"
    );
    assert!(
        diagnostics.contains("AIPERF_WORKER_GROUP_PHASE_ORDINAL_BASES"),
        "the refusal must name the offending wiring: {diagnostics}"
    );
}

/// The solo-debug opt-in is bounded to the identity partition: it must not unlock a
/// corpus-slicing shape, and a wrong opt-in value must not unlock anything.
#[test]
fn solo_debug_opt_in_stays_bounded_to_the_identity_partition() {
    for env in [
        &[
            ("AIPERF_WORKER_GROUP_SOLO_DEBUG", "1"),
            ("AIPERF_WORKER_GROUP_ID", "0"),
            ("AIPERF_WORKER_GROUP_COUNT", "2"),
        ][..],
        &[
            ("AIPERF_WORKER_GROUP_SOLO_DEBUG", "1"),
            ("AIPERF_WORKER_GROUP_ID", "1"),
            ("AIPERF_WORKER_GROUP_COUNT", "1"),
        ][..],
        &[
            ("AIPERF_WORKER_GROUP_SOLO_DEBUG", "yes"),
            ("AIPERF_WORKER_GROUP_ID", "0"),
            ("AIPERF_WORKER_GROUP_COUNT", "1"),
        ][..],
    ] {
        let (output, diagnostics, _directory) = run_refusal_probe(env);
        assert_ne!(
            output.status.code(),
            Some(0),
            "env {env:?} must be refused: {diagnostics}"
        );
    }
}

#[test]
fn config_cli_lengths_complete_missing_or_null_prompts_and_export_exact_lengths() {
    for prompts in ["", ", prompts: null"] {
        let yaml = format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  tokenizer: {{name: cl100k_base}}\n  transport: {{type: dry_run, clock: sim, ttft_ms: 10, itl_ms: 2}}\n  endpoint: {{type: chat, url: http://dry-run.invalid:8000, streaming: true}}\n  dataset: {{type: synthetic, entries: 5{prompts}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 2}}\n  artifacts: {{dir: $ARTIFACT_DIR}}\n"
        );
        let run = common::run_config_with_args(
            &yaml,
            &["--isl", "128", "--osl", "32", "--export-level", "raw"],
        );
        run.assert_success();
        assert_eq!(run.output.status.code(), Some(0));
        let raw = run.artifacts.raw_jsonl();
        assert_eq!(raw.len(), 2, "raw records must be exported");
        for record in &raw {
            assert!(record.is_object(), "{record}");
            assert!(record["error"].is_null(), "{record}");
        }
        let records = run.artifacts.jsonl();
        assert_eq!(records.len(), 2);
        for record in &records {
            assert_eq!(Artifacts::metric(record, "input_sequence_length"), 128.0);
            assert_eq!(Artifacts::metric(record, "output_sequence_length"), 32.0);
            assert_eq!(Artifacts::metric(record, "time_to_first_token"), 10.0);
            assert_eq!(Artifacts::metric(record, "inter_token_latency"), 2.0);
        }
        assert_eq!(
            run.artifacts.summary()["input_sequence_length"]["avg"],
            128.0
        );

        // With no explicit CLI mean the absent `prompts` block lowers to the
        // oracle's text-disabled default (`SyntheticDataset.prompts = None`),
        // so the same document now reaches composition and is refused there
        // because no modality is enabled.
        let refused = run_config(&yaml);
        assert_eq!(
            refused.output.status.code(),
            Some(1),
            "{}",
            refused.diagnostics()
        );
        assert!(
            refused
                .diagnostics()
                .contains("all synthetic text, image, audio, and video inputs are disabled"),
            "{}",
            refused.diagnostics()
        );
        assert!(
            !refused
                .artifacts
                .dir
                .join("profile_export_raw.jsonl")
                .exists()
        );
    }
}

fn sequence_distribution_config(isl_line: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  tokenizer: {{name: cl100k_base}}\n  transport: {{type: dry_run, clock: sim, ttft_ms: 10, itl_ms: 2}}\n  endpoint: {{type: chat, url: http://dry-run.invalid:8000, streaming: true}}\n  dataset:\n    type: synthetic\n    entries: 5\n    prompts:\n{isl_line}      sequenceDistribution:\n        - {{isl: 64, osl: 8, probability: 100}}\n  phases: {{type: concurrency, concurrency: 1, requests: 2}}\n  artifacts: {{dir: $ARTIFACT_DIR}}\n"
    )
}

/// Companion: a `sequenceDistribution` supplies lengths but does not
/// enable text (the oracle gates text on `prompts.isl` alone,
/// `dataset/composer/synthetic.py:76-78`). Without an ISL and without media
/// the dataset has no enabled modality and composition refuses it.
#[test]
fn config_sequence_distribution_without_isl_is_refused_without_media() {
    let refused = run_config(&sequence_distribution_config(""));
    assert_eq!(
        refused.output.status.code(),
        Some(1),
        "{}",
        refused.diagnostics()
    );
    assert!(
        refused
            .diagnostics()
            .contains("all synthetic text, image, audio, and video inputs are disabled"),
        "{}",
        refused.diagnostics()
    );
    assert!(
        !refused
            .artifacts
            .dir
            .join("profile_export_raw.jsonl")
            .exists()
    );
}

/// The shipped `long_context.yaml` shape: an explicit positive ISL enables
/// text and every dispatched request takes its lengths from the distribution
/// entry, not from that ISL.
#[test]
fn config_sequence_distribution_with_explicit_isl_composes_distribution_lengths() {
    let run = run_config(&sequence_distribution_config("      isl: 550\n"));
    run.assert_success();
    let records = run.artifacts.jsonl();
    assert_eq!(records.len(), 2, "{}", run.diagnostics());
    for record in &records {
        assert_eq!(Artifacts::metric(record, "input_sequence_length"), 64.0);
        assert_eq!(Artifacts::metric(record, "output_sequence_length"), 8.0);
    }
}

fn assert_sweep_coordinate_lengths(artifacts: &Artifacts, isl: f64) {
    let raw = artifacts.raw_jsonl();
    assert_eq!(raw.len(), 2, "raw records must be exported");
    for record in &raw {
        assert!(record.is_object(), "{record}");
        assert!(record["error"].is_null(), "{record}");
    }
    for record in artifacts.jsonl() {
        assert_eq!(Artifacts::metric(&record, "input_sequence_length"), isl);
        assert_eq!(Artifacts::metric(&record, "output_sequence_length"), 32.0);
    }
    assert_eq!(artifacts.summary()["input_sequence_length"]["avg"], isl);
    assert_eq!(artifacts.summary()["output_sequence_length"]["avg"], 32.0);
}

#[test]
fn config_sweep_with_cli_completed_lengths_exports_each_coordinate() {
    let yaml = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  tokenizer: {name: cl100k_base}\n  transport: {type: dry_run, clock: sim, ttft_ms: 10, itl_ms: 2}\n  endpoint: {type: chat, url: http://dry-run.invalid:8000, streaming: true}\n  dataset: {type: synthetic, entries: 5}\n  phases: {type: concurrency, concurrency: 1, requests: 2}\n  artifacts: {dir: $ARTIFACT_DIR}\nsweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [1, 2]\n";
    let run = common::run_config_with_args(
        yaml,
        &["--isl", "128", "--osl", "32", "--export-level", "raw"],
    );
    run.assert_success();
    for coordinate in ["concurrency_1", "concurrency_2"] {
        assert_sweep_coordinate_lengths(
            &Artifacts {
                dir: run.artifacts.dir.join(coordinate),
            },
            128.0,
        );
    }
}

#[test]
fn config_cli_isl_magic_list_exports_each_coordinate_length() {
    let yaml = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  tokenizer: {name: cl100k_base}\n  transport: {type: dry_run, clock: sim, ttft_ms: 10, itl_ms: 2}\n  endpoint: {type: chat, url: http://dry-run.invalid:8000, streaming: true}\n  dataset: {type: synthetic, entries: 5}\n  phases: {type: concurrency, concurrency: 1, requests: 2}\n  artifacts: {dir: $ARTIFACT_DIR}\n";
    let run = common::run_config_with_args(
        yaml,
        &["--isl", "128,512", "--osl", "32", "--export-level", "raw"],
    );
    run.assert_success();
    for (coordinate, isl) in [("mean_128", 128.0), ("mean_512", 512.0)] {
        assert_sweep_coordinate_lengths(
            &Artifacts {
                dir: run.artifacts.dir.join(coordinate),
            },
            isl,
        );
    }
}

#[test]
fn records_have_exact_analytic_timing_without_a_url() {
    let run = run(&["--request-count", "6", "--concurrency", "2"]);
    run.assert_success();
    let records = run.artifacts.jsonl();
    assert_eq!(records.len(), 6);
    assert_request_count(&run, 6, "dry-run profile count").expect("shared timing request count");
    assert_credits_balanced(&run).expect("shared timing credit balance");
    assert_turn_indices_sequential(&run).expect("shared timing turn ordering");
    for record in records {
        assert_eq!(
            Artifacts::metric(&record, "input_sequence_length"),
            ISL as f64
        );
        assert_eq!(
            Artifacts::metric(&record, "output_sequence_length"),
            OSL as f64
        );
        assert_eq!(Artifacts::metric(&record, "time_to_first_token"), TTFT_MS);
        assert_eq!(Artifacts::metric(&record, "inter_token_latency"), ITL_MS);
        assert_eq!(
            Artifacts::metric(&record, "request_latency"),
            TTFT_MS + (OSL as f64 - 1.0) * ITL_MS
        );
        assert!(record["error"].is_null());
    }
}

#[test]
fn warmup_is_retained_but_excluded_from_profile_metrics() {
    let run = run(&[
        "--warmup-request-count",
        "3",
        "--request-count",
        "12",
        "--concurrency",
        "4",
        "--workers-max",
        "2",
    ]);
    run.assert_success();
    let records = run.artifacts.jsonl();
    assert_eq!(records.len(), 15);
    assert_eq!(
        records
            .iter()
            .filter(|record| record["metadata"]["benchmark_phase"] == "profiling")
            .count(),
        12
    );
    assert_eq!(run.artifacts.summary()["request_count"]["avg"], 12.0);
}

#[test]
fn raw_and_summary_exports_are_consistent() {
    let run = run(&["--request-count", "5", "--export-level", "raw"]);
    run.assert_success();
    assert_eq!(
        std::fs::read_to_string(run.artifacts.dir.join("profile_export_raw.jsonl"))
            .expect("read raw JSONL")
            .lines()
            .count(),
        5
    );
    assert!(
        run.artifacts
            .dir
            .join("profile_export_aiperf.csv")
            .is_file()
    );
    let report = run.artifacts.summary();
    assert_eq!(report["request_count"]["avg"], 5.0);
    assert_eq!(report["time_to_first_token"]["avg"], TTFT_MS);
    assert_eq!(report["request_latency"]["avg"], TTFT_MS + 6.0);
}

#[test]
fn steady_state_sweep_creates_the_standard_profile_tree() {
    let run = run(&[
        "--concurrency",
        "2,4",
        "--num-profile-runs",
        "2",
        "--request-count",
        "8",
        "--steady-state",
    ]);
    run.assert_success();
    for trial in ["trial_0001", "trial_0002"] {
        for concurrency in ["2", "4"] {
            let path = run
                .artifacts
                .dir
                .join("profile_runs")
                .join(trial)
                .join(format!("concurrency_{concurrency}"));
            assert!(path.join("profile_export_aiperf.json").is_file());
        }
    }
    assert!(run.artifacts.dir.join("aggregate").is_dir());
}

#[test]
fn report_metadata_uses_build_version_unique_ids_and_absolute_final_trial_paths() {
    let directory = tempfile::tempdir().expect("isolated profile working directory");
    let mut ids = std::collections::BTreeSet::new();
    for (invocation, num_runs) in [("single", 1), ("first", 2), ("second", 2)] {
        let output = std::process::Command::new(common::binary())
            .current_dir(directory.path())
            .args([
                "profile",
                "--model",
                common::MODEL,
                "--tokenizer",
                "builtin",
                "--endpoint-type",
                "chat",
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--request-count",
                "2",
                "--num-profile-runs",
                &num_runs.to_string(),
                "--synthetic-input-tokens-mean",
                "20",
                "--synthetic-input-tokens-stddev",
                "0",
                "--output-tokens-mean",
                "4",
                "--output-tokens-stddev",
                "0",
                "--artifact-dir",
                invocation,
            ])
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .output()
            .expect("launch profile with relative artifact root");
        assert!(
            output.status.success(),
            "profile failed: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        for trial in 0..num_runs {
            let root = directory.path().join(invocation);
            let final_dir = if num_runs == 1 {
                root
            } else {
                root.join("profile_runs")
                    .join(format!("run_{:04}", trial + 1))
            }
            .canonicalize()
            .expect("canonical final artifact directory");
            let artifacts = Artifacts {
                dir: final_dir.clone(),
            };
            let summary = artifacts.summary();
            let native = artifacts.native_report();
            assert_eq!(native["aiperf_version"], env!("CARGO_PKG_VERSION"));
            assert_eq!(summary["aiperf_version"], native["aiperf_version"]);
            let id = summary["benchmark_id"].as_str().expect("benchmark ID");
            // Ordinary runs use uuid4().hex[:12]; the multi-run executor
            // overlays each trial with a fresh full uuid4().hex identity.
            assert_eq!(id.len(), if num_runs == 1 { 12 } else { 32 });
            assert!(
                id.bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
                "oracle benchmark ID must be lowercase hex: {id}"
            );
            if num_runs > 1 {
                assert_eq!(
                    uuid::Uuid::parse_str(id)
                        .expect("multi-run trial UUID")
                        .get_version_num(),
                    4,
                    "multi-run trials must use UUIDv4 identities"
                );
            }
            assert!(
                ids.insert(id.to_owned()),
                "run ID reused across trials or invocations"
            );
            assert_eq!(
                summary["run_info"]["artifact_dir"],
                serde_json::json!(final_dir)
            );
            assert_eq!(summary["run_info"]["trial"], trial);
            assert_eq!(summary["request_count"]["avg"], 2.0);
        }
    }
    assert_eq!(ids.len(), 5);
}

#[test]
fn config_v2_multi_run_convergence_stops_trials_at_the_adaptive_criterion() {
    // The sim clock makes every trial's request_latency identical, so the cv
    // criterion (relative standard deviation) is 0 and fires as soon as
    // minRuns completes: exactly two trials land although numRuns allows
    // four. varySeedPerTrial rides the same envelope section.
    let yaml = r#"schemaVersion: "2.0"
randomSeed: 7
multiRun:
  numRuns: 4
  varySeedPerTrial: true
  convergence:
    metric: request_latency
    stat: avg
    mode: cv
    threshold: 0.9
    minRuns: 2
benchmark:
  model: openai/gpt-oss-120b
  tokenizer: {name: cl100k_base}
  transport:
    type: dry_run
    clock: sim
    ttft_ms: 10
    itl_ms: 2
  endpoint:
    type: chat
    url: http://dry-run.invalid:8000
    streaming: true
  dataset:
    type: synthetic
    prompts: {isl: 20, osl: 4}
  profiling:
    type: concurrency
    concurrency: 2
    requests: 8
  artifacts:
    dir: $ARTIFACT_DIR
"#;
    let run = run_config(yaml);
    run.assert_success();
    // No-sweep multi-trial runs land in profile_runs/run_NNNN (trial_NNNN is
    // the swept layout).
    let profile_runs = run.artifacts.dir.join("profile_runs");
    assert!(profile_runs.join("run_0001").is_dir());
    assert!(profile_runs.join("run_0002").is_dir());
    assert!(
        !profile_runs.join("run_0003").exists(),
        "cv convergence must stop the variation at minRuns below the numRuns ceiling"
    );
    assert!(run.artifacts.dir.join("aggregate").is_dir());
}

#[test]
fn config_v2_profile_without_schema_version_exports_completed_requests() {
    let yaml = r#"randomSeed: 7
benchmark:
  model: org/model
  tokenizer: {name: builtin}
  transport:
    type: dry_run
    clock: sim
    ttft_ms: 10
    itl_ms: 2
  endpoint:
    type: chat
    url: http://dry-run.invalid:8000
    streaming: true
  dataset:
    type: synthetic
    prompts: {isl: 8, osl: 4}
  phases: {type: concurrency, concurrency: 1, requests: 2}
  artifacts:
    dir: $ARTIFACT_DIR
"#;
    let run = run_config(yaml);
    run.assert_success();
    assert_request_count(&run, 2, "profile with defaulted schemaVersion")
        .expect("two raw request records must reach the exported artifact");
    assert_eq!(run.artifacts.summary()["request_count"]["avg"], 2.0);
    assert_eq!(run.artifacts.native_report()["schema_version"], "2.0");
}

#[test]
fn config_v2_multi_run_seamless_profiling_survives_warmup_removal() {
    for disable_warmup in [true, false] {
        let yaml = format!(
            r#"schemaVersion: "2.0"
randomSeed: 7
multiRun:
  numRuns: 2
  disableWarmupAfterFirst: {disable_warmup}
benchmark:
  model: openai/gpt-oss-120b
  tokenizer: {{name: builtin}}
  transport:
    type: dry_run
    clock: sim
    ttft_ms: 10
    itl_ms: 2
  endpoint:
    type: chat
    url: http://dry-run.invalid:8000
    streaming: true
  dataset:
    type: synthetic
    prompts: {{isl: 20, osl: 4}}
  phases:
    - {{name: warmup, type: concurrency, concurrency: 1, requests: 1, seamless: false}}
    - {{name: profiling, type: concurrency, concurrency: 1, requests: 2, seamless: true}}
  artifacts:
    exportLevel: raw
    dir: $ARTIFACT_DIR
"#
        );
        let run = run_config(&yaml);
        run.assert_success();
        for trial in ["run_0001", "run_0002"] {
            let artifacts = Artifacts {
                dir: run.artifacts.dir.join("profile_runs").join(trial),
            };
            let summary = artifacts.summary();
            assert_eq!(summary["request_count"]["avg"], 2.0);
            let phases = summary["input_config"]["phases"]
                .as_array()
                .expect("resolved per-trial phases");
            if disable_warmup && trial == "run_0002" {
                assert_eq!(phases.len(), 1);
                assert_eq!(phases[0]["name"], "profiling");
                assert_eq!(phases[0]["seamless"], false);
            } else {
                assert_eq!(phases.len(), 2);
                assert_eq!(phases[0]["name"], "warmup");
                assert_eq!(phases[0]["seamless"], false);
                assert_eq!(phases[1]["name"], "profiling");
                assert_eq!(phases[1]["seamless"], true);
            }
            let expected_records = if disable_warmup && trial == "run_0002" {
                2
            } else {
                3
            };
            assert_eq!(artifacts.jsonl().len(), expected_records);
            assert_eq!(artifacts.raw_jsonl().len(), expected_records);
        }
    }
}

/// An authored export prefix renames the authoritative report with the rest of
/// the family — `<stem>_aiperf-v2.json` — and never the bare `<stem>.json` the
/// summary owns, nor the default `aiperf-v2.json`.
#[test]
fn authored_export_prefix_renames_the_authoritative_report() {
    let run = run(&["--profile-export-prefix", "foo"]);
    run.assert_success();
    let stemmed = run.artifacts.dir.join("foo_aiperf-v2.json");
    assert!(
        stemmed.is_file(),
        "missing stemmed report in {:?}",
        run.artifacts.dir
    );
    assert!(!run.artifacts.dir.join("aiperf-v2.json").exists());
    // The summary keeps its own replacing name; the report must not collide
    // with it.
    assert!(run.artifacts.dir.join("foo.json").is_file());
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&stemmed).unwrap()).unwrap();
    assert!(
        report.get("summary").is_some(),
        "the stemmed artifact must be the report, not a summary render: {report:#?}"
    );
}

/// An absolute `--profile-export-prefix` names a file inside the run's artifact
/// directory, exactly as the oracle's `build_artifacts` reduces it
/// (`_converter_runtime.py`: `p.name if p.is_absolute() else str(p)`). The
/// directory portion is dropped rather than refused, so a command line the
/// oracle runs must not fail at plan time here.
#[test]
fn authored_export_prefix_accepts_an_absolute_path() {
    let directory = tempfile::tempdir().unwrap();
    // The absolute prefix's directory is a sibling of the artifact directory,
    // so "the file name landed in the artifact directory" and "the directory
    // portion was used" are distinguishable.
    let elsewhere = directory.path().join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();
    let absolute = elsewhere.join("bench");
    let output = readiness_profile_command(directory.path())
        .args([
            "--profile-export-prefix",
            absolute.to_str().expect("utf-8 temp path"),
            "--ui",
            "none",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "an absolute export prefix must be accepted:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    // The stem is the file name, so the family lands inside the artifact
    // directory under `bench*`, never under the absolute path's directory.
    assert!(
        directory.path().join("bench.json").is_file(),
        "missing bench.json in {:?}",
        directory.path()
    );
    assert!(
        directory.path().join("bench_aiperf-v2.json").is_file(),
        "missing bench_aiperf-v2.json in {:?}",
        directory.path()
    );
    assert!(
        !elsewhere.join("bench.json").exists(),
        "the absolute path's directory portion must not be used: {:?}",
        elsewhere.join("bench.json")
    );
}

/// A reused artifact directory must survive a change of export stem. The first
/// run publishes its ownership manifest; a second run authoring a different
/// prefix must rotate that generation away, because the manifest publication is
/// write-once (`linkat` with no replace) and would otherwise fail with `EEXIST`
/// after the second benchmark had already finished.
#[test]
fn reused_artifact_directory_survives_a_changed_export_prefix() {
    let directory = tempfile::tempdir().unwrap();
    let first = readiness_profile_command(directory.path())
        .args(["--ui", "none"])
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "first run failed:\n{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(directory.path().join("aiperf-v2.json").is_file());
    assert!(
        directory
            .path()
            .join(".aiperf_artifact_ownership.json")
            .is_file(),
        "a completed run must publish its ownership manifest"
    );

    let second = readiness_profile_command(directory.path())
        .args(["--profile-export-prefix", "foo", "--ui", "none"])
        .output()
        .unwrap();
    assert!(
        second.status.success(),
        "a reused directory with a changed export prefix must not fail publication:\n{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert!(directory.path().join("foo_aiperf-v2.json").is_file());
    assert!(
        directory
            .path()
            .join(".aiperf-history/run-0001/aiperf-v2.json")
            .is_file(),
        "the prior generation must be archived, not left to collide"
    );
    assert!(
        directory
            .path()
            .join(".aiperf_artifact_ownership.json")
            .is_file()
    );
}

/// Hold `<artifact_dir>/.aiperf-run.lock` the way a live `aiperf profile`
/// invocation does, until the returned descriptor drops.
fn hold_artifact_dir_lock(artifact_dir: &std::path::Path) -> std::fs::File {
    let anchor = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(artifact_dir.join(".aiperf-run.lock"))
        .unwrap();
    anchor
        .try_lock()
        .expect("the test filesystem supports advisory locks");
    anchor
}

fn directory_entries(
    directory: &std::path::Path,
) -> std::collections::BTreeSet<std::ffi::OsString> {
    std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect()
}

fn assert_artifact_dir_busy(output: &std::process::Output, artifact_dir: &std::path::Path) {
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "a run into a held artifact directory must fail:\n{diagnostics}"
    );
    assert!(
        diagnostics.contains("another AIPerf run is already writing to")
            && diagnostics.contains("--artifact-dir"),
        "the refusal must say why and name the remedy:\n{diagnostics}"
    );
    let leaf = artifact_dir.file_name().unwrap().to_string_lossy();
    assert!(
        diagnostics.contains(&*leaf),
        "the refusal must name the directory:\n{diagnostics}"
    );
}

/// One artifact directory admits one live `aiperf profile` invocation. A run
/// that finds the directory's lock held refuses before it rotates or writes
/// anything, names the directory and the remedy, and exits non-zero. Once the
/// holder goes away the same command reruns normally, rotating the prior
/// bundle while the lock anchor itself stays in place.
#[test]
fn held_artifact_directory_refuses_a_second_run_before_touching_it() {
    let directory = tempfile::tempdir().unwrap();
    let first = readiness_profile_command(directory.path())
        .args(["--ui", "none"])
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "first run failed:\n{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let report = std::fs::read(directory.path().join("aiperf-v2.json")).unwrap();
    let entries = directory_entries(directory.path());

    let holder = hold_artifact_dir_lock(directory.path());
    let refused = readiness_profile_command(directory.path())
        .args(["--ui", "none"])
        .output()
        .unwrap();
    assert_artifact_dir_busy(&refused, directory.path());
    assert!(
        !directory.path().join(".aiperf-history").exists(),
        "a refused run must not rotate the holder's bundle away"
    );
    assert_eq!(
        directory_entries(directory.path()),
        entries,
        "a refused run must not create artifacts"
    );
    assert_eq!(
        std::fs::read(directory.path().join("aiperf-v2.json")).unwrap(),
        report
    );

    drop(holder);
    let rerun = readiness_profile_command(directory.path())
        .args(["--ui", "none"])
        .output()
        .unwrap();
    assert!(
        rerun.status.success(),
        "a released directory must accept the rerun:\n{}",
        String::from_utf8_lossy(&rerun.stderr)
    );
    let history = directory.path().join(".aiperf-history/run-0001");
    assert_eq!(
        std::fs::read(history.join("aiperf-v2.json")).unwrap(),
        report
    );
    assert!(directory.path().join(".aiperf-run.lock").is_file());
    assert!(
        !history.join(".aiperf-run.lock").exists(),
        "rotation must never archive the lock anchor"
    );
}

/// The hold covers the whole invocation, not one trial. Each trial of a
/// multi-run invocation writes its own `profile_runs/run_NNNN`, so a per-trial
/// lock would let a second invocation into a held root; it must be refused
/// before it creates any trial directory.
#[test]
fn held_artifact_root_refuses_a_multi_run_invocation_before_any_trial() {
    let directory = tempfile::tempdir().unwrap();
    let holder = hold_artifact_dir_lock(directory.path());
    let refused = readiness_profile_command(directory.path())
        .args(["--ui", "none", "--num-profile-runs", "2"])
        .output()
        .unwrap();
    assert_artifact_dir_busy(&refused, directory.path());
    assert!(
        !directory.path().join("profile_runs").exists(),
        "no trial may start under another invocation's held root"
    );
    drop(holder);
}

#[test]
fn sim_clock_makes_seeded_runs_byte_identical() {
    let a = run(&[
        "--request-count",
        "20",
        "--concurrency",
        "4",
        "--random-seed",
        "7",
    ]);
    let b = run(&[
        "--request-count",
        "20",
        "--concurrency",
        "4",
        "--random-seed",
        "7",
    ]);
    a.assert_success();
    b.assert_success();
    let report_a = std::fs::read(a.artifacts.dir.join("aiperf-v2.json")).expect("read report A");
    let report_b = std::fs::read(b.artifacts.dir.join("aiperf-v2.json")).expect("read report B");
    assert_eq!(report_a, report_b);
}

/// Byte-exact value contract over the metrics core's own output.
///
/// `aiperf-v2.json` is the direct product of the metrics pipeline, and it was
/// the least-guarded artifact in the tree: five files under `cli/tests/e2e/` read
/// it, only three of them Rust tests, against nine for the v1 projection.
/// `sim_clock_makes_seeded_runs_byte_identical` proves the bytes are stable
/// run-to-run but pins no value — two runs of an equally-wrong build agree.
///
/// Every flag that moves a value is pinned below: seed, tokenizer, model,
/// endpoint type, streaming, an exact request count (never a duration), the
/// concurrency, worker cap, dispatch mode, synthetic ISL/OSL with zero stddev,
/// sequential sampling, and the export level. `--dry-run-clock sim` forces
/// `workers = 1` and integer virtual time, so the run is fully deterministic.
///
/// Two fields are substituted rather than pinned, and both are asserted
/// separately for shape:
///
/// * `aiperf_version` tracks the crate version, so pinning it would force a
///   re-bless on every release bump.
/// * `distribution_id` is a BLAKE3 hash of the `aiperf` binary itself
///   (`core::distribution_identity`), so it changes on every recompile --
///   pinning it would make this golden fail on every commit and stop being a
///   lock on anything.
///
/// Re-bless deliberately by reviewing the diff — never by deleting the file.
#[test]
fn native_v2_dry_run_matches_the_value_golden() {
    const GOLDEN: &str = include_str!("golden/native_v2_dry_run.json");
    const VERSION_PLACEHOLDER: &str = "<version>";
    const DISTRIBUTION_PLACEHOLDER: &str = "<distribution-id>";

    let run = run(&[
        "--random-seed",
        "1234",
        "--request-count",
        "8",
        "--concurrency",
        "2",
        "--workers-max",
        "1",
        "--dispatch",
        "independent",
        "--dataset-sampling-strategy",
        "sequential",
        "--export-level",
        "raw",
    ]);
    run.assert_success();

    let actual = std::fs::read_to_string(run.artifacts.dir.join("aiperf-v2.json"))
        .expect("read aiperf-v2.json");
    let version = run.artifacts.native_report()["aiperf_version"]
        .as_str()
        .expect("aiperf-v2.json carries a string aiperf_version")
        .to_string();
    assert_eq!(
        version,
        env!("CARGO_PKG_VERSION"),
        "report version disagrees with the crate version"
    );

    let distribution_id = run.artifacts.native_report()["run"]["distribution_id"]
        .as_str()
        .expect("aiperf-v2.json carries a string distribution_id")
        .to_string();
    let hex = distribution_id
        .strip_prefix("blake3:")
        .expect("distribution_id is blake3-prefixed");
    assert!(
        hex.len() == 64
            && hex
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "distribution_id is not 64 lowercase hex digits: {distribution_id}"
    );

    let normalized = actual
        .replace(
            &format!("\"aiperf_version\": \"{version}\""),
            &format!("\"aiperf_version\": \"{VERSION_PLACEHOLDER}\""),
        )
        .replace(
            &format!("\"distribution_id\": \"{distribution_id}\""),
            &format!("\"distribution_id\": \"{DISTRIBUTION_PLACEHOLDER}\""),
        );
    assert_eq!(
        normalized.trim_end(),
        GOLDEN.trim_end(),
        "aiperf-v2.json diverged from tests/golden/native_v2_dry_run.json; \
         review the diff and re-bless deliberately if the change is intended"
    );
}

/// An unseeded run publishes the effective root in `run_info` only.
///
/// The effective root is resolved from entropy at the coordinator's Execute
/// boundary and normalized onto the run before preparation. Exported
/// `input_config` copies echo only what the user authored, so neither the
/// run-level summary nor the per-phase summaries may carry a `random_seed` the
/// user never wrote — they must agree about the authored root.
#[test]
fn unseeded_run_keeps_every_exported_input_config_authored_only() {
    let directory = tempfile::tempdir().unwrap();
    let output = readiness_profile_command(directory.path())
        .args(["--warmup-request-count", "2", "--ui", "none"])
        .output()
        .unwrap();
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(output.status.success(), "{diagnostics}");

    let artifacts = Artifacts {
        dir: directory.path().to_path_buf(),
    };
    let summary = artifacts.summary();
    let effective = summary["run_info"]["random_seed"]
        .as_u64()
        .unwrap_or_else(|| panic!("summary publishes the effective root: {summary}"));
    assert!(
        summary["input_config"].get("random_seed").is_none(),
        "the run summary must not echo a generated effective root: {}",
        summary["input_config"]
    );
    assert!(
        summary["input_config"]["datasets"][0].is_object(),
        "the run summary must carry its exported dataset: {}",
        summary["input_config"]["datasets"]
    );
    assert!(
        summary["input_config"]["datasets"][0]
            .get("random_seed")
            .is_none(),
        "the run summary must not echo the generated root per dataset: {}",
        summary["input_config"]["datasets"]
    );

    // The two-phase run writes per-phase summaries from the plan-level export,
    // which is the artifact family that must agree with the summary.
    let phase_path = directory
        .path()
        .join("phases/profiling/profile_export_aiperf.json");
    let phase: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&phase_path).unwrap_or_else(|error| {
            panic!(
                "missing phase summary {}: {error}; {diagnostics}",
                phase_path.display()
            )
        }))
        .unwrap();
    assert!(
        phase["input_config"].is_object(),
        "the phase summary must carry its exported input_config: {phase}"
    );
    assert!(
        phase["input_config"].get("random_seed").is_none(),
        "the phase summary must not echo a generated effective root: {}",
        phase["input_config"]
    );
    assert!(
        phase["input_config"]["datasets"][0].is_object(),
        "the phase summary must carry its exported dataset: {}",
        phase["input_config"]["datasets"]
    );
    assert!(
        phase["input_config"]["datasets"][0]
            .get("random_seed")
            .is_none(),
        "the phase summary must not echo the generated root per dataset: {}",
        phase["input_config"]["datasets"]
    );
    assert_eq!(
        phase["run_info"]["random_seed"],
        serde_json::json!(effective),
        "both artifacts publish the same effective root"
    );
}
