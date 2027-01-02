// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! End-to-end coverage for the `--dry-run` transport.
//!
//! The analytic sink opens no sockets, and its TTFT, ITL, request latency, and
//! OSL are exact.
//!
//! These fixtures select the built-in tokenizer, so the dry-run transport and
//! its synthetic prompts run without a model download or network access.

use std::path::PathBuf;
use std::process::Command;

fn aiperf_bin() -> PathBuf {
    PathBuf::from(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
}

const TTFT_MS: f64 = 10.0;
const ITL_MS: f64 = 2.0;
const OSL: f64 = 12.0;
const ISL: f64 = 20.0;
const REQUESTS: usize = 8;

/// Expected request latency for a zero-jitter analytic model:
/// `ttft + (osl - 1) * itl`.
fn expected_request_latency_ms() -> f64 {
    TTFT_MS + (OSL - 1.0) * ITL_MS
}

fn metric_value(record: &serde_json::Value, key: &str) -> f64 {
    record["metrics"][key]["value"]
        .as_f64()
        .unwrap_or_else(|| panic!("record missing numeric metric {key:?}: {record}"))
}

#[test]
fn dry_run_fabricates_exact_per_record_timing_with_zero_network() {
    let out_dir = tempfile::tempdir().expect("tempdir");

    let output = Command::new(aiperf_bin())
        .args([
            "profile",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--url",
            "127.0.0.1:9",
            "--endpoint-type",
            "chat",
            "--streaming",
            "--concurrency",
            "2",
            "--request-count",
            &REQUESTS.to_string(),
            "--synthetic-input-tokens-mean",
            &(ISL as u64).to_string(),
            "--synthetic-input-tokens-stddev",
            "0",
            "--output-tokens-mean",
            &(OSL as u64).to_string(),
            "--output-tokens-stddev",
            "0",
            "--dry-run",
            "--dry-run-ttft-ms",
            &TTFT_MS.to_string(),
            "--dry-run-itl-ms",
            &ITL_MS.to_string(),
            "--artifact-dir",
            out_dir.path().to_str().unwrap(),
        ])
        .output()
        .expect("spawn aiperf profile --dry-run");

    assert!(
        output.status.success(),
        "dry-run profile failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let native = out_dir.path().join("aiperf-v2.json");
    let records_path = out_dir.path().join("profile_export.jsonl");
    assert!(native.exists(), "aiperf-v2.json not written");
    assert!(records_path.exists(), "profile_export.jsonl not written");

    let records = std::fs::read_to_string(&records_path).expect("read jsonl");
    let mut count = 0usize;
    for line in records.lines().filter(|line| !line.trim().is_empty()) {
        let record: serde_json::Value = serde_json::from_str(line).expect("record json");
        assert_eq!(metric_value(&record, "time_to_first_token"), TTFT_MS);
        assert_eq!(metric_value(&record, "inter_token_latency"), ITL_MS);
        assert_eq!(metric_value(&record, "output_sequence_length"), OSL);
        assert_eq!(
            metric_value(&record, "request_latency"),
            expected_request_latency_ms()
        );
        assert!(
            record["error"].is_null(),
            "dry-run record errored: {record}"
        );
        count += 1;
    }
    assert_eq!(count, REQUESTS, "expected {REQUESTS} fabricated records");

    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.path().join("profile_export_aiperf.json"))
            .expect("read summary"),
    )
    .expect("summary json");
    assert_eq!(
        summary["time_to_first_token"]["avg"].as_f64(),
        Some(TTFT_MS)
    );
    assert_eq!(summary["inter_token_latency"]["avg"].as_f64(), Some(ITL_MS));
    assert_eq!(
        summary["request_latency"]["avg"].as_f64(),
        Some(expected_request_latency_ms())
    );
    assert_eq!(summary["output_sequence_length"]["avg"].as_f64(), Some(OSL));
    assert_eq!(
        summary["request_count"]["avg"].as_f64(),
        Some(REQUESTS as f64)
    );
}

fn run_sim_dry_run(out: &std::path::Path, extra: &[&str]) -> std::process::Output {
    let mut args: Vec<String> = vec![
        "profile".into(),
        "--model".into(),
        "mock-model".into(),
        "--tokenizer".into(),
        "builtin".into(),
        "--url".into(),
        "127.0.0.1:9".into(),
        "--endpoint-type".into(),
        "chat".into(),
        "--streaming".into(),
        "--synthetic-input-tokens-mean".into(),
        "50".into(),
        "--synthetic-input-tokens-stddev".into(),
        "0".into(),
        "--output-tokens-mean".into(),
        (OSL as u64).to_string(),
        "--output-tokens-stddev".into(),
        "0".into(),
        "--dry-run".into(),
        "--dry-run-clock".into(),
        "sim".into(),
        "--dry-run-ttft-ms".into(),
        TTFT_MS.to_string(),
        "--dry-run-itl-ms".into(),
        ITL_MS.to_string(),
        "--artifact-dir".into(),
        out.to_str().unwrap().into(),
    ];
    args.extend(extra.iter().map(|s| s.to_string()));
    Command::new(aiperf_bin())
        .env_remove("AIPERF_LOG")
        .args(&args)
        .output()
        .expect("spawn aiperf profile --dry-run --dry-run-clock sim")
}

#[test]
fn sim_clock_dry_run_is_deterministic_and_exact() {
    let a = tempfile::tempdir().expect("tempdir");
    let b = tempfile::tempdir().expect("tempdir");
    let seeded = [
        "--concurrency",
        "4",
        "--request-count",
        "200",
        "--random-seed",
        "123",
    ];
    let out_a = run_sim_dry_run(a.path(), &seeded);
    let out_b = run_sim_dry_run(b.path(), &seeded);
    assert!(
        out_a.status.success(),
        "sim run A failed: {}",
        String::from_utf8_lossy(&out_a.stderr)
    );
    assert!(
        out_b.status.success(),
        "sim run B failed: {}",
        String::from_utf8_lossy(&out_b.stderr)
    );

    let report_a = std::fs::read(a.path().join("aiperf-v2.json")).expect("report A");
    let report_b = std::fs::read(b.path().join("aiperf-v2.json")).expect("report B");
    assert_eq!(
        report_a, report_b,
        "seeded sim runs must produce byte-identical aiperf-v2.json"
    );

    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(a.path().join("profile_export_aiperf.json")).expect("summary"),
    )
    .expect("summary json");
    assert_eq!(
        summary["time_to_first_token"]["avg"].as_f64(),
        Some(TTFT_MS)
    );
    assert_eq!(summary["inter_token_latency"]["avg"].as_f64(), Some(ITL_MS));
    assert_eq!(
        summary["request_latency"]["avg"].as_f64(),
        Some(expected_request_latency_ms())
    );
    assert_eq!(summary["request_count"]["avg"].as_f64(), Some(200.0));
}

/// Config-v2 `endpoint.dryRun` authors the analytic transport directly on the
/// endpoint and needs no URL: the exemption holds through every validation
/// layer (lowering, wire config, endpoint profiles, server-metrics sidecar),
/// and the run executes to a full artifact set.
#[test]
fn config_v2_endpoint_dry_run_needs_no_url_and_executes() {
    let out_dir = tempfile::tempdir().expect("tempdir");
    let config_path = out_dir.path().join("endpoint-dry-run.yaml");
    std::fs::write(
        &config_path,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  tokenizer: {name: builtin}\n  endpoint: {type: chat, streaming: true, dryRun: {ttftMs: 10.0, itlMs: 2.0, clock: sim}}\n  dataset: {prompts: {isl: 20, osl: 12}}\n  phases: {type: concurrency, requests: 4, concurrency: 2}\n",
    )
    .expect("write config");

    let output = Command::new(aiperf_bin())
        .args(["profile", "--config"])
        .arg(&config_path)
        .arg("--artifact-dir")
        .arg(out_dir.path())
        .output()
        .expect("spawn aiperf profile --config (endpoint.dryRun, no url)");
    assert!(
        output.status.success(),
        "no-URL endpoint.dryRun profile failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.path().join("profile_export_aiperf.json"))
            .expect("summary"),
    )
    .expect("summary json");
    assert_eq!(summary["request_count"]["avg"].as_f64(), Some(4.0));
    assert_eq!(
        summary["time_to_first_token"]["avg"].as_f64(),
        Some(TTFT_MS)
    );
}

/// Exercise the production parse/emission path and both Config-v2 transport
/// spellings. Orphaned CLI values must not lie about liveness or recommend a
/// whole-transport replacement, and must leave authored timings intact.
#[test]
fn orphaned_cli_values_warn_without_changing_config_authored_dry_runs() {
    for (transport, key) in [
        (
            "  endpoint: {type: chat, streaming: true, dryRun: {ttftMs: 10.0, itlMs: 2.0, clock: sim}}\n",
            "benchmark.endpoint.dryRun",
        ),
        (
            "  endpoint: {type: chat, streaming: true, url: 'http://127.0.0.1:9'}\n  transport: {type: dry_run, ttft_ms: 10.0, itl_ms: 2.0, clock: sim}\n",
            "benchmark.transport",
        ),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let config = directory.path().join("dry-run.yaml");
        std::fs::write(
            &config,
            format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n{transport}  dataset: {{prompts: {{isl: 20, osl: 12}}}}\n  phases: {{type: concurrency, requests: 2, concurrency: 1}}\n"
            ),
        )
        .unwrap();
        for (name, flags, expects_warning) in [
            (
                "orphan",
                vec!["--dry-run-ttft-ms", "999", "--dry-run-clock", "real"],
                true,
            ),
            ("quiet", vec![], false),
            (
                "switch",
                vec![
                    "--dry-run",
                    "--dry-run-ttft-ms",
                    "10",
                    "--dry-run-itl-ms",
                    "2",
                    "--dry-run-clock",
                    "sim",
                ],
                false,
            ),
        ] {
            let artifacts = directory.path().join(name);
            let output = Command::new(aiperf_bin())
                .args(["profile", "--config"])
                .arg(&config)
                .args(flags)
                .args(["--artifact-dir"])
                .arg(&artifacts)
                .env("AIPERF_LOG", "warn")
                .env("NO_COLOR", "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{name}: {stdout}\n{stderr}");
            assert_eq!(
                stdout.matches("Ignored CLI dry-run values:").count(),
                usize::from(expects_warning),
                "{name}: {stdout}\n{stderr}"
            );
            for text in [stdout.as_ref(), stderr.as_ref()] {
                assert!(!text.contains("the run is live"), "{text}");
                assert!(!text.contains("Add --dry-run"), "{text}");
                assert!(
                    !text.contains("set these values in benchmark.endpoint.dryRun instead"),
                    "the refused replacement advice must be gone: {text}"
                );
            }
            if expects_warning {
                let warning = stdout
                    .lines()
                    .find(|line| line.contains("Ignored CLI dry-run values:"))
                    .expect("warning count checked above");
                for flag in ["--dry-run-clock", "--dry-run-ttft-ms"] {
                    assert!(
                        warning.contains(flag),
                        "the warning must name {flag}: {warning}"
                    );
                }
                assert!(
                    stdout.contains(&format!("selected by {key}")),
                    "the warning must name the spelling the plan used ({key}): {stdout}"
                );
                assert!(
                    stdout.contains(&format!("Author the values in {key}")),
                    "the advice must edit the existing section ({key}): {stdout}"
                );
            }
            let records = std::fs::read_to_string(artifacts.join("profile_export.jsonl")).unwrap();
            let mut count = 0;
            for line in records.lines().filter(|line| !line.trim().is_empty()) {
                let record: serde_json::Value = serde_json::from_str(line).unwrap();
                assert!(record["error"].is_null(), "{record}");
                assert_eq!(metric_value(&record, "time_to_first_token"), TTFT_MS);
                assert_eq!(metric_value(&record, "inter_token_latency"), ITL_MS);
                count += 1;
            }
            assert_eq!(count, 2);
        }
    }
}

/// Follow the warning's advice for both spellings: author the value in the
/// section that already selects the dry run. The other authored coefficient
/// survives (the run's ITL stays 2 ms) and the new value takes effect.
#[test]
fn following_the_orphan_advice_preserves_authored_dry_run_settings() {
    for authored in [
        "  endpoint: {type: chat, streaming: true, dryRun: {ttftMs: 12.0, itlMs: 2.0, clock: sim}}\n",
        "  endpoint: {type: chat, streaming: true, url: 'http://127.0.0.1:9'}\n  transport: {type: dry_run, ttft_ms: 12.0, itl_ms: 2.0, clock: sim, virtual_workers: {enabled: true, width: 2}}\n",
    ] {
        let directory = tempfile::tempdir().unwrap();
        let config = directory.path().join("dry-run.yaml");
        let artifacts = directory.path().join("artifacts");
        std::fs::write(
            &config,
            format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n{authored}  dataset: {{prompts: {{isl: 20, osl: 12}}}}\n  phases: {{type: concurrency, requests: 2, concurrency: 1}}\n"
            ),
        )
        .unwrap();
        let output = Command::new(aiperf_bin())
            .args(["profile", "--config"])
            .arg(&config)
            .args(["--artifact-dir"])
            .arg(&artifacts)
            .env("AIPERF_LOG", "warn")
            .env("NO_COLOR", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stdout}\n{stderr}");
        assert!(
            !stdout.contains("Ignored CLI dry-run"),
            "the followed advice must leave no dropped CLI value: {stdout}"
        );
        let records = std::fs::read_to_string(artifacts.join("profile_export.jsonl")).unwrap();
        let mut count = 0;
        for line in records.lines().filter(|line| !line.trim().is_empty()) {
            let record: serde_json::Value = serde_json::from_str(line).unwrap();
            assert!(record["error"].is_null(), "{record}");
            assert_eq!(
                metric_value(&record, "time_to_first_token"),
                12.0,
                "the value authored in the selected section must take effect"
            );
            assert_eq!(
                metric_value(&record, "inter_token_latency"),
                ITL_MS,
                "the sibling authored coefficient must survive"
            );
            count += 1;
        }
        assert_eq!(count, 2);
    }
}

/// Both document producers must survive the CLI switch into exported metrics.
#[test]
fn cli_dry_run_preserves_document_latency_and_overrides_only_authored_members() {
    for transport in [false, true] {
        for override_itl in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let config = root.path().join("dry-run.yaml");
            let artifacts = root.path().join("artifacts");
            let endpoint = if transport {
                "  transport: {type: dry_run, ttft_ms: 500, itl_ms: 100, clock: sim}\n\
                 \x20 endpoint: {type: chat, url: http://127.0.0.1:9, streaming: true}\n"
            } else {
                "  endpoint: {type: chat, streaming: true, dryRun: {ttftMs: 500, itlMs: 100, clock: sim}}\n"
            };
            std::fs::write(
                &config,
                format!(
                    "schemaVersion: '2.0'\nbenchmark:\n  model: m\n\
                     \x20 tokenizer: {{name: builtin}}\n{endpoint}\
                     \x20 dataset: {{prompts: {{isl: 20, osl: 4}}}}\n\
                     \x20 phases: {{type: concurrency, requests: 2, concurrency: 1}}\n"
                ),
            )
            .unwrap();
            let mut command = Command::new(aiperf_bin());
            command.args(["profile", "--config"]).arg(&config);
            command
                .arg("--dry-run")
                .arg("--artifact-dir")
                .arg(&artifacts);
            if override_itl {
                command.args(["--dry-run-itl-ms", "1"]);
            }
            let output = command.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            let summary: serde_json::Value = serde_json::from_slice(
                &std::fs::read(artifacts.join("profile_export_aiperf.json")).unwrap(),
            )
            .unwrap();
            let itl = if override_itl { 1.0 } else { 100.0 };
            assert_eq!(summary["time_to_first_token"]["avg"], 500.0, "{summary}");
            assert_eq!(summary["inter_token_latency"]["avg"], itl, "{summary}");
            assert_eq!(
                summary["request_latency"]["avg"],
                500.0 + 3.0 * itl,
                "{summary}"
            );
        }
    }
}

/// Preserving the authored virtual-worker block must preserve its guard too.
#[test]
fn cli_real_clock_refuses_preserved_document_virtual_workers() {
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("virtual-workers.yaml");
    std::fs::write(
        &config,
        "schemaVersion: '2.0'\nbenchmark:\n  model: m\n\
         \x20 tokenizer: {name: builtin}\n\
         \x20 endpoint: {type: chat, url: http://127.0.0.1:9, streaming: true}\n\
         \x20 transport: {type: dry_run, clock: sim, virtual_workers: {enabled: true}}\n\
         \x20 dataset: {prompts: {isl: 20, osl: 4}}\n\
         \x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .unwrap();
    let output = Command::new(aiperf_bin())
        .args(["profile", "--config"])
        .arg(config)
        .args(["--dry-run", "--dry-run-clock", "real", "--artifact-dir"])
        .arg(root.path().join("artifacts"))
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("virtual_workers require clock: sim"),
        "{stderr}"
    );
}

#[test]
fn sim_clock_compresses_a_duration_bounded_run_to_instant() {
    // A 120-second duration-bounded run must complete in far less than 120s of
    // wall time under the virtual clock (arrival pacing + duration bound run on
    // SimClock). Allow generous headroom for tokenizer/dataset startup.
    let out_dir = tempfile::tempdir().expect("tempdir");
    let start = std::time::Instant::now();
    let output = run_sim_dry_run(
        out_dir.path(),
        &["--request-rate", "10", "--benchmark-duration", "120"],
    );
    let wall = start.elapsed();
    assert!(
        output.status.success(),
        "sim duration run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        wall < std::time::Duration::from_secs(60),
        "virtual-clock 120s run took {wall:?} of wall time — the SimClock is not governing pacing",
    );
    // The run reports ~120s of *virtual* benchmark duration despite finishing fast.
    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.path().join("profile_export_aiperf.json"))
            .expect("summary"),
    )
    .expect("summary json");
    let virtual_duration = summary["benchmark_duration"]["avg"]
        .as_f64()
        .expect("benchmark_duration");
    assert!(
        (100.0..=130.0).contains(&virtual_duration),
        "expected ~120s of virtual benchmark_duration, got {virtual_duration}",
    );
}

/// Regression coverage: a seamless concurrency-typed receiving
/// phase starts at its predecessor's sending-complete, while the predecessor's
/// in-flight sessions still hold every slot of the run-wide shared session
/// pool. The receiver's burst admission must wake on the predecessor's pool
/// releases; waking only on a phase-local progress signal would never
/// fire for a phase that has issued nothing, so the receiver would send zero
/// requests and the run would deadlock. The bounded wait turns that into
/// a test failure instead of a hung suite.
#[test]
fn seamless_concurrency_receiver_completes_under_sim_clock() {
    let out_dir = tempfile::tempdir().expect("tempdir");
    let config_path = out_dir.path().join("seamless-concurrency.yaml");
    std::fs::write(
        &config_path,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  tokenizer: {name: builtin}\n  endpoint: {type: chat, streaming: true, dryRun: {ttftMs: 10.0, itlMs: 2.0, clock: sim}}\n  dataset: {prompts: {isl: 20, osl: 12}}\n  phases:\n    - {name: warmup, type: concurrency, concurrency: 2, requests: 4}\n    - {name: profiling, type: concurrency, concurrency: 2, requests: 2, seamless: true}\n",
    )
    .expect("write config");

    let mut child = Command::new(aiperf_bin())
        .args(["profile", "--config"])
        .arg(&config_path)
        .arg("--artifact-dir")
        .arg(out_dir.path())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn aiperf profile --config (seamless concurrency)");

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let output = loop {
        if child.try_wait().expect("try_wait").is_some() {
            break child.wait_with_output().expect("run output");
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let stalled = child.wait_with_output().expect("stalled run output");
            panic!(
                "seamless concurrency receiver did not finish within 60s — the seamless-concurrency deadlock is back: {}\n{}",
                String::from_utf8_lossy(&stalled.stdout),
                String::from_utf8_lossy(&stalled.stderr),
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    assert!(
        output.status.success(),
        "seamless concurrency profile failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.path().join("profile_export_aiperf.json"))
            .expect("summary"),
    )
    .expect("summary json");
    assert_eq!(
        summary["request_count"]["avg"].as_f64(),
        Some(2.0),
        "the export covers the profiling phase's 2 requests (warmup is not measured)",
    );
}

/// `--dry-run` is documented as performing no network I/O to the benchmarked
/// endpoint ("Exercise the full benchmark pipeline without network I/O to the
/// benchmarked endpoint", `--dry-run` help). The dry-run
/// transport authors `http://dry-run.invalid` as the endpoint URL, and the
/// `.invalid` TLD is reserved by RFC 2606, so asking that endpoint for a
/// served-model listing can only ever produce a DNS failure.
///
/// An omitted `--model` must not run the endpoint-discovery probe: that would
/// fail with "the endpoint at http://dry-run.invalid could not be queried for
/// its served models" plus a `ConnectError('dns: ...')` cause — a network
/// access inside the socket-free path, reported as an endpoint problem rather
/// than as the missing option it is. The refusal must be local and name
/// `--model`.
#[test]
fn dry_run_without_a_model_refuses_locally_without_probing_the_endpoint() {
    let out_dir = tempfile::tempdir().expect("tempdir");
    let output = Command::new(aiperf_bin())
        .args([
            "profile",
            "--tokenizer",
            "builtin",
            "--endpoint-type",
            "chat",
            "--streaming",
            "--request-count",
            "1",
            "--concurrency",
            "1",
            "--dry-run",
            "--artifact-dir",
        ])
        .arg(out_dir.path())
        .output()
        .expect("spawn aiperf profile --dry-run without --model");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !output.status.success(),
        "a model-less dry run must refuse: stdout={stdout}\nstderr={stderr}"
    );
    assert!(
        stderr.contains("missing required option --model"),
        "the refusal must name the missing option; stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("could not be queried"),
        "the socket-free dry run must not probe the endpoint; stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("dry-run.invalid"),
        "the socket-free dry run must not name a dial target; stderr:\n{stderr}"
    );
}

/// The rendered `--dry-run` help must scope the no-network promise to the
/// benchmarked endpoint. The flag clears readiness, model discovery,
/// server-metrics scraping, GPU telemetry, `--reset-kv-cache`, and
/// `--server-profiler` at the plan seam, but it does not stop an authored
/// live telemetry export sink (OTLP/MLflow streaming) from dialing, so an
/// unqualified "without network I/O" overstates what the flag does.
///
/// This pins `aiperf profile --help` itself. The sibling
/// `dry_run_without_a_model_refuses_locally_without_probing_the_endpoint`
/// test exercises behaviour, not the rendered contract, and would pass
/// unchanged under an unqualified wording.
#[test]
fn dry_run_help_scopes_the_no_network_promise_to_the_benchmarked_endpoint() {
    let output = Command::new(aiperf_bin())
        .args(["profile", "--help"])
        .output()
        .expect("spawn aiperf profile --help");
    assert_eq!(output.status.code(), Some(0), "`aiperf profile --help`");
    let stdout = String::from_utf8_lossy(&output.stdout);

    // Scope the assertion to the `--dry-run` option's own block: the
    // `--dry-run-clock` and `--dry-run-*` knobs carry their own descriptions,
    // and "network I/O" also appears elsewhere on the surface.
    let lines: Vec<&str> = stdout.lines().collect();
    let start = lines
        .iter()
        .position(|line| {
            let trimmed = line.trim_start();
            trimmed.starts_with("--dry-run") && !trimmed.starts_with("--dry-run-")
        })
        .unwrap_or_else(|| panic!("`aiperf profile --help` must list --dry-run:\n{stdout}"));
    // The block runs from the option's line to the next option line.
    let end = lines[start + 1..]
        .iter()
        .position(|line| {
            let trimmed = line.trim_start();
            (trimmed.starts_with("--")
                && trimmed
                    .chars()
                    .nth(2)
                    .is_some_and(|c| c.is_ascii_alphabetic()))
                || (trimmed.len() > 4
                    && trimmed.starts_with('-')
                    && trimmed.as_bytes()[1].is_ascii_alphabetic()
                    && trimmed[2..].starts_with(", --"))
        })
        .map_or(lines.len(), |offset| start + 1 + offset);
    // clap wraps a long description across lines, so compare on a
    // whitespace-collapsed view of just this option's block.
    let block = lines[start..end]
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    assert!(
        block.contains("without network I/O to the benchmarked endpoint"),
        "the --dry-run help must scope the no-network promise to the \
         benchmarked endpoint: {block}"
    );
    assert!(
        !block.contains("without network I/O:"),
        "the unqualified no-network promise must be gone: {block}"
    );
}

/// `--dry-run` derives `server_metrics.enabled: false` because the analytic
/// transport opens no socket to scrape, and that derived overlay overrides an
/// authored `--server-metrics`. The flag is nevertheless accepted, so the
/// override must be announced: a flag the tool accepts and silently drops is
/// worse than one it refuses. The run stays successful and socket-free.
#[test]
fn dry_run_warns_when_it_suppresses_an_authored_server_metrics_target() {
    let out_dir = tempfile::tempdir().expect("tempdir");
    let output = Command::new(aiperf_bin())
        .args([
            "profile",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--url",
            "127.0.0.1:9",
            "--endpoint-type",
            "chat",
            "--streaming",
            "--concurrency",
            "1",
            "--request-count",
            "1",
            "--dry-run",
            "--server-metrics",
            "http://127.0.0.1:9091",
            "--artifact-dir",
        ])
        .arg(out_dir.path())
        .output()
        .expect("spawn aiperf profile --dry-run --server-metrics");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "the dry run must still succeed: stdout={stdout}\nstderr={stderr}"
    );
    // `aiperf profile` routes its console log stream to stdout; the
    // pre-handoff stderr echo only covers the run phase, after planning.
    let console = format!("{stdout}{stderr}");
    assert!(
        console.contains("--dry-run suppresses server-metrics collection"),
        "the suppressed --server-metrics enable must be announced; \
         stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        console.contains("will not be scraped"),
        "the warning must say the targets are not scraped; \
         stdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

/// `--dry-run` clears `endpoint.reset_kv_cache` and `endpoint.server_profiler`
/// because the analytic transport opens no socket to drive them, and the CLI
/// dry-run arm authors `http://dry-run.invalid` (RFC 2606, never resolves) as
/// the endpoint. Both flags are nevertheless accepted, so the existing hook
/// suppression must be announced and the run must stay successful. This test
/// covers the warning stream and level, and preservation of the established
/// hook suppression; it does not cover automatic network-latency probes or
/// claim that every optional sidecar is socket-free.
#[test]
fn dry_run_suppresses_and_announces_an_authored_endpoint_control_hook() {
    for level in ["warning", "error"] {
        let out_dir = tempfile::tempdir().expect("tempdir");
        let output = Command::new(aiperf_bin())
            .args([
                "profile",
                "--model",
                "mock-model",
                "--tokenizer",
                "builtin",
                "--endpoint-type",
                "chat",
                "--streaming",
                "--concurrency",
                "1",
                "--request-count",
                "1",
                "--dry-run",
                "--reset-kv-cache",
                "--server-profiler",
                "--log-level",
                level,
                "--artifact-dir",
            ])
            .arg(out_dir.path())
            .output()
            .expect("spawn aiperf profile --dry-run --reset-kv-cache --server-profiler");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the dry run must still succeed: stdout={stdout}\nstderr={stderr}"
        );
        for notice in [
            "The dry-run transport suppresses the KV-cache reset hook",
            "The dry-run transport suppresses the server-profiler hooks",
        ] {
            assert_eq!(
                stdout.matches(notice).count(),
                usize::from(level == "warning"),
                "{notice} must use the common warning threshold; stdout={stdout}"
            );
            assert!(
                !stderr.contains(notice),
                "{notice} must not escape the console on stderr: {stderr}"
            );
        }
        let console = format!("{stdout}{stderr}");
        assert!(
            !console.contains("dry-run.invalid"),
            "a suppressed endpoint-control hook must not dial the reserved dry-run \
             endpoint; stdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }
}

/// `--dry-run` derives `network_latency.enabled: false` for the same reason it
/// disables the two scrape collectors: the analytic transport opens no socket,
/// so an active RTT probe could only dial the reserved `dry-run.invalid` name.
/// An enabled probe would write a `profile_export_network_latency.jsonl` full
/// of failed samples naming the reserved dial target and say nothing about it
/// — a network access inside a path documented as performing none.
///
/// The flag stays accepted (the run and its exit code are unchanged) and the
/// override is announced, matching the server-metrics and GPU-telemetry
/// precedent.
#[test]
fn dry_run_suppresses_and_announces_an_authored_network_latency_probe() {
    let out_dir = tempfile::tempdir().expect("tempdir");
    let output = Command::new(aiperf_bin())
        .args([
            "profile",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--url",
            "127.0.0.1:9",
            "--endpoint-type",
            "chat",
            "--streaming",
            "--concurrency",
            "1",
            "--request-count",
            "2",
            "--dry-run",
            "--network-latency-automatic",
            "--artifact-dir",
        ])
        .arg(out_dir.path())
        .env("AIPERF_LOG", "warning")
        .output()
        .expect("spawn aiperf profile --dry-run --network-latency-automatic");
    assert_dry_run_probe_suppressed(&output, out_dir.path());
}

/// The Config-v2 bypass: a document that selects the dry-run transport itself
/// (rather than the CLI flag) must be suppressed by the same rule, because the
/// suppression is keyed on the resolved transport.
#[test]
fn config_v2_dry_run_transport_suppresses_an_authored_network_latency_probe() {
    let out_dir = tempfile::tempdir().expect("tempdir");
    let config_path = out_dir.path().join("dry-run-probe.yaml");
    std::fs::write(
        &config_path,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  tokenizer: {{name: builtin}}\n  transport: {{type: dry_run}}\n  endpoint: {{type: chat, url: http://dry-run.invalid}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 2}}\n  networkLatency: {{enabled: true, pingInterval: 0.25}}\n  artifacts: {{dir: {}}}\n",
            out_dir.path().join("art").display()
        ),
    )
    .expect("write Config-v2 dry-run probe document");
    let output = Command::new(aiperf_bin())
        .args(["profile", "--config"])
        .arg(&config_path)
        .env("AIPERF_LOG", "warning")
        .output()
        .expect("spawn aiperf profile --config (Config-v2 dry-run probe)");
    assert_dry_run_probe_suppressed(&output, &out_dir.path().join("art"));
}

/// One tracing level controls all three collector notices, on one stream.
#[test]
fn dry_run_collector_notices_share_the_console_and_log_level() {
    for level in ["warning", "error"] {
        let out_dir = tempfile::tempdir().expect("tempdir");
        let output = run_sim_dry_run(
            out_dir.path(),
            &[
                "--concurrency",
                "1",
                "--request-count",
                "2",
                "--server-metrics",
                "http://127.0.0.1:9091/metrics",
                "--gpu-telemetry",
                "pynvml",
                "--network-latency-automatic",
                "--log-level",
                level,
            ],
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "stdout={stdout}\nstderr={stderr}");
        for notice in [
            "suppresses server-metrics collection",
            "suppresses GPU telemetry collection",
            "suppresses network-latency calibration",
        ] {
            assert_eq!(
                stdout.matches(notice).count(),
                usize::from(level == "warning"),
                "{notice} must use the common warning threshold; stdout={stdout}"
            );
            assert!(
                !stderr.contains(notice),
                "{notice} must not escape the console on stderr: {stderr}"
            );
        }
    }
}

/// A retained `aiconfigurator_polynomial` model does not consult the scalar
/// `--dry-run-ttft-ms` / `--dry-run-itl-ms` members, so the run announces the
/// inert values instead of accepting them in silence. A retained `linear` model
/// does consult them and owes no notice.
#[test]
fn dry_run_warns_when_the_retained_latency_model_ignores_scalar_timings() {
    for (model, warns) in [("aiconfigurator_polynomial", true), ("linear", false)] {
        let out_dir = tempfile::tempdir().expect("tempdir");
        let config_path = out_dir.path().join("latency-model.yaml");
        std::fs::write(
            &config_path,
            format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  tokenizer: {{name: builtin}}\n  transport: {{type: dry_run, clock: sim, latency_model: {model}, kv_utilization: 0.6, ttft_ms: 500}}\n  endpoint: {{type: chat, url: http://dry-run.invalid}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 2}}\n  artifacts: {{dir: {}}}\n",
                out_dir.path().join("art").display()
            ),
        )
        .expect("write latency-model dry-run document");
        let output = Command::new(aiperf_bin())
            .args(["profile", "--config"])
            .arg(&config_path)
            .args(["--dry-run", "--dry-run-itl-ms", "1"])
            .env("AIPERF_LOG", "warning")
            .output()
            .expect("spawn aiperf profile --config --dry-run (latency model)");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{model}: stdout={stdout}\nstderr={stderr}"
        );
        assert_eq!(
            stdout
                .matches("The resolved dry-run latency model is aiconfigurator_polynomial")
                .count(),
            usize::from(warns),
            "{model}: the inert scalar members must be announced exactly when the \
             retained model ignores them; stdout={stdout}\nstderr={stderr}"
        );
    }
}

/// Shared assertions for the two authoring surfaces.
fn assert_dry_run_probe_suppressed(output: &std::process::Output, artifact_dir: &std::path::Path) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "the dry run must still succeed: stdout={stdout}\nstderr={stderr}"
    );
    // All collector notices use the profile tracing console (stdout), with
    // the same level filtering, rather than a separate raw stderr write.
    assert_eq!(
        stdout
            .matches("dry-run transport suppresses network-latency calibration")
            .count(),
        1,
        "the suppressed probe must be announced once on the tracing console; \
         stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("resolved network-latency policy is disabled; no RTT probe will be sent"),
        "the warning must describe the disabled policy, not a recorded probe; \
         stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("suppresses network-latency calibration"),
        "the announcement must not bypass the tracing console on stderr; \
         stderr:\n{stderr}"
    );
    assert_no_network_latency_artifact(artifact_dir);
}

/// Absence is evidence only after the run wrote its expected output here.
fn assert_no_network_latency_artifact(artifact_dir: &std::path::Path) {
    assert!(
        artifact_dir.is_dir(),
        "artifact walk root must exist: {}",
        artifact_dir.display()
    );
    let summary_path = artifact_dir.join("profile_export_aiperf.json");
    assert!(
        summary_path.is_file(),
        "expected summary must exist under the artifact walk root: {}",
        summary_path.display()
    );
    let summary: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&summary_path).expect("read summary under artifact walk root"),
    )
    .expect("parse summary under artifact walk root");
    assert_eq!(
        summary["request_count"]["avg"].as_f64(),
        Some(2.0),
        "the walk root must contain this run's two-request summary"
    );
    // No network-latency artifact may exist: even an empty file indicates the
    // probe collector was lowered, though it need not have completed a dial.
    let mut offenders = Vec::new();
    for entry in walk(artifact_dir) {
        if entry
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.contains("network_latency"))
        {
            offenders.push(entry.display().to_string());
        }
    }
    assert!(
        offenders.is_empty(),
        "a socket-free dry run must write no network-latency artifact: {offenders:?}"
    );
}

#[test]
#[should_panic(expected = "artifact walk root must exist")]
fn probe_absence_check_rejects_a_missing_artifact_root() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert_no_network_latency_artifact(&dir.path().join("missing"));
}

#[test]
#[should_panic(expected = "expected summary must exist under the artifact walk root")]
fn probe_absence_check_rejects_an_empty_artifact_root() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert_no_network_latency_artifact(dir.path());
}

#[test]
#[should_panic(expected = "must write no network-latency artifact")]
fn probe_absence_check_rejects_a_nested_probe_artifact() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("profile_export_aiperf.json"),
        r#"{"request_count":{"avg":2.0}}"#,
    )
    .expect("write positive-control summary");
    let nested = dir.path().join("nested");
    std::fs::create_dir(&nested).expect("create nested artifact directory");
    std::fs::write(nested.join("profile_export_network_latency.jsonl"), b"")
        .expect("write probe artifact");
    assert_no_network_latency_artifact(dir.path());
}

#[test]
#[should_panic(expected = "cannot walk artifact root")]
fn artifact_walk_rejects_a_missing_directory() {
    let dir = tempfile::tempdir().expect("tempdir");
    let _ = walk(&dir.path().join("missing"));
}

/// Every file under `root`, depth-first; directory-read failures are test failures.
fn walk(root: &std::path::Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let entries = std::fs::read_dir(root)
        .unwrap_or_else(|error| panic!("cannot walk artifact root {}: {error}", root.display()));
    for entry in entries {
        let path = entry.expect("read artifact directory entry").path();
        if path.is_dir() {
            files.extend(walk(&path));
        } else {
            files.push(path);
        }
    }
    files
}
