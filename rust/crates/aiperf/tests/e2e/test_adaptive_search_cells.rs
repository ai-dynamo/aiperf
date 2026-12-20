// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Behavior-level e2e coverage for the adaptive-search multi-trial cell loop:
//! a protocol-v2 fixture planner (fake sibling `python` planner seam) drives
//! proposals through per-cell trial execution against the deterministic live
//! mock, and the artifact tree plus planner journal are asserted from disk.

// The fixture installs a unix-shell sibling `python` wrapper.
#![cfg(unix)]
#![allow(clippy::field_reassign_with_default)]

use crate::common;
use crate::pty::{PtyRun, tail};
use common::*;

use std::path::{Path, PathBuf};

use aiperf_mock_server::config::MockServerConfig;
use serde_json::Value;

/// Deterministic live mock: fixed TTFT/ITL with zero jitter gives every
/// request a ~35 ms floor (at `--output-tokens-mean 4`), so per-trial
/// `request_latency` avgs sit within a few percent of each other and CV
/// convergence fires exactly at the default `min_runs` = 2. NOT `fast` — that
/// zeroes the simulated latencies and flakes CV under parallel load.
fn deterministic_mock_config() -> MockServerConfig {
    let mut cfg = MockServerConfig::default();
    cfg.ttft = 20.0;
    cfg.itl = 5.0;
    cfg.ttft_jitter_cv = 0.0;
    cfg.itl_jitter_cv = 0.0;
    cfg.no_tokenizer = true;
    cfg
}

/// Two proposals (fixture suggestions cycle [3, 5] as
/// `phases.profiling.concurrency`), a three-run cell ceiling, and CV
/// convergence: every cell must stop after run_0002 and the loop must exhaust
/// `--search-max-iterations 2`.
fn adaptive_cell_args(mock_url: &str, vary_seed_per_trial: bool) -> String {
    let mut args = format!(
        "--model {DEFAULT_MODEL} --url {mock_url} --endpoint-type chat --streaming \
         --tokenizer builtin \
         --request-count 4 --concurrency 1 \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
         --extra-inputs ignore_eos:true --ui none \
         --random-seed 42 \
         --search-space phases.profiling.concurrency:1,8:int \
         --search-metric output_token_throughput --search-direction maximize \
         --search-max-iterations 2 --search-initial-points 1 \
         --num-profile-runs 3 \
         --convergence-metric request_latency --convergence-mode cv --convergence-threshold 0.9"
    );
    if vary_seed_per_trial {
        args.push_str(" --vary-seed-per-trial");
    }
    args
}

/// One successful benchmark that cannot satisfy its SLA: the fixture ends the
/// search after this point, so the CLI must aggregate the degraded singleton
/// instead of mistaking an infeasible search outcome for an execution failure.
fn single_infeasible_adaptive_args(mock_url: &str) -> String {
    format!(
        "--model {DEFAULT_MODEL} --url {mock_url} --endpoint-type chat --streaming \
         --tokenizer builtin \
         --request-count 4 --concurrency 1 \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
         --extra-inputs ignore_eos:true --ui none \
         --random-seed 42 \
         --search-planner smooth_isotonic \
         --search-space phases.profiling.concurrency:1,8:int \
         --search-metric output_token_throughput --search-direction maximize \
         --search-sla time_to_first_token:p95:lt:0 \
         --search-max-iterations 5 --search-initial-points 1 \
         --num-profile-runs 1"
    )
}

fn adaptive_args_with_ui_and_iterations(mock_url: &str, ui: &str, iterations: u32) -> String {
    single_infeasible_adaptive_args(mock_url)
        .replace(
            "--search-max-iterations 5",
            &format!("--search-max-iterations {iterations}"),
        )
        .replace("--ui none", &format!("--ui {ui}"))
}

fn strip_ansi_sequences(text: &str) -> String {
    let mut stripped = String::with_capacity(text.len());
    let mut characters = text.chars();
    while let Some(character) = characters.next() {
        if character != '\x1b' {
            stripped.push(character);
            continue;
        }
        if characters.next() == Some('[') {
            for control in characters.by_ref() {
                if control.is_ascii_alphabetic() {
                    break;
                }
            }
        }
    }
    stripped
}

fn proposal_dir(artifact_dir: &Path, iteration: u32) -> PathBuf {
    artifact_dir.join(format!("search_iter_{iteration:04}"))
}

/// The only run directory of a single-trial proposal (the oracle layout is
/// `search_iter_NNNN/profile_runs/run_NNNN` at every cell size).
fn single_trial_dir(artifact_dir: &Path, iteration: u32) -> PathBuf {
    proposal_dir(artifact_dir, iteration).join("profile_runs/run_0001")
}

fn read_summary(run_dir: &Path) -> Value {
    let bytes = std::fs::read(run_dir.join("profile_export_aiperf.json"))
        .expect("read per-trial profile export");
    serde_json::from_slice(&bytes).expect("parse per-trial profile export")
}

/// Assert the cell layout and per-trial identity contract both arms share:
/// run_0001 + run_0002 materialize with native reports, run_0003 is absent
/// (in-cell convergence early stop), every run carries `Trial(trial)` and the
/// `search_iter_XXXX` variation label with the fixture's planner parameter
/// values in `run_info`. Returns the four per-trial summaries in
/// deterministic order: [iter0 run1, iter0 run2, iter1 run1, iter1 run2].
fn assert_converged_cells(artifact_dir: &Path) -> Vec<Value> {
    let mut summaries = Vec::new();
    for (iteration, expected_concurrency) in [(0u32, 3u64), (1, 5)] {
        let dir = proposal_dir(artifact_dir, iteration);
        for (run, trial) in [(1u32, 0u64), (2, 1)] {
            let run_dir = dir.join("profile_runs").join(format!("run_{run:04}"));
            assert!(
                run_dir.join("aiperf-v2.json").is_file(),
                "missing native report under {}",
                run_dir.display()
            );
            let summary = read_summary(&run_dir);
            let run_info = &summary["run_info"];
            assert_eq!(
                run_info["trial"].as_u64(),
                Some(trial),
                "run_info.trial in {}",
                run_dir.display()
            );
            let variation = &run_info["variation"];
            assert_eq!(
                variation["label"],
                format!("search_iter_{iteration:04}"),
                "variation label in {}",
                run_dir.display()
            );
            assert_eq!(variation["index"].as_u64(), Some(u64::from(iteration)));
            assert_eq!(
                variation["values"]["phases.profiling.concurrency"].as_u64(),
                Some(expected_concurrency),
                "planner parameter value in {}",
                run_dir.display()
            );
            summaries.push(summary);
        }
        assert!(
            !dir.join("profile_runs/run_0003").exists(),
            "cell {iteration} must converge at min_runs=2, but run_0003 exists"
        );
    }
    assert!(
        !proposal_dir(artifact_dir, 2).exists(),
        "loop must terminate at --search-max-iterations 2"
    );
    for expected_concurrency in [3, 5] {
        let aggregate = artifact_dir.join(format!(
            "aggregate/concurrency_{expected_concurrency}/profile_export_aiperf_aggregate.json"
        ));
        assert!(aggregate.is_file(), "missing {}", aggregate.display());
        assert!(aggregate.with_extension("csv").is_file());
    }
    let sweep_path =
        artifact_dir.join("aggregate/sweep_aggregate/profile_export_aiperf_sweep.json");
    let sweep: Value = serde_json::from_slice(&std::fs::read(&sweep_path).unwrap()).unwrap();
    assert_eq!(sweep["num_successful_runs"], 4);
    assert_eq!(
        sweep["per_combination_metrics"].as_array().unwrap().len(),
        2
    );
    assert!(sweep_path.with_extension("csv").is_file());
    summaries
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_search_threads_recorded_secrets_to_blocking_trial_stderr_and_terminal() {
    use axum::{Router, http::StatusCode, routing::post};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    const SECRET: &str = "planted-a13-adaptive-credential";
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            seen.fetch_add(1, Ordering::SeqCst);
            async {
                (
                    StatusCode::UNAUTHORIZED,
                    format!("child says {SECRET} to stderr"),
                )
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let h = AIPerfHarness::new().await;
    let (fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3]);
    let config = fixture.path().join("credential.yaml");
    // Config-v2 is validated before CLI overlays; author a complete finite
    // base run rather than relying on CLI flags to fill a partial document.
    // Template expansion records credential leaves on the entry thread; this
    // case exercises their provenance across the parent/child boundary.
    std::fs::write(&config, format!("schemaVersion: \"2.0\"\nvariables:\n  api_key: {SECRET}\nbenchmark:\n  model: mock-model\n  endpoint:\n    url: http://{address}/v1/chat/completions\n    apiKey: '{{{{ variables.api_key }}}}'\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n      osl: 1\n  phases:\n    type: concurrency\n    concurrency: 1\n    requests: 4\n")).unwrap();
    let args = format!(
        "--config '{}' --model mock-model --tokenizer builtin \
         --url http://{address}/v1/chat/completions --endpoint-type chat \
         --request-count 4 --concurrency 1 --workers-max 2 --worker-groups 2 \
         --isl 8 --osl 1 --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry --ui none \
         --search-space phases.profiling.concurrency:1,8:int \
         --search-metric output_token_throughput --search-direction maximize \
         --search-max-iterations 2 --search-initial-points 1",
        config.display(),
    );
    let result = h.run_timeout_with_binary(&binary, &args, 120);
    server.abort();
    assert_eq!(result.exit_code, 1, "{}", result.stderr);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        8,
        "both actual adaptive trials must reach the provider; stdout={} stderr={}",
        result.stdout,
        result.stderr
    );
    for iteration in 0..2 {
        let trial_dir = single_trial_dir(&result.artifacts.dir, iteration);
        let native: Value =
            serde_json::from_slice(&std::fs::read(trial_dir.join("aiperf-v2.json")).unwrap())
                .unwrap();
        // This unlabelled provider value is intentionally outside the field
        // grammar: only the recorded exact values the parent hands the
        // execution child can redact it, so the marker in the persisted report
        // proves value-snapshot protection — a pattern rule would leave the
        // raw echo behind.
        let message = native["errors"][0]["message"].as_str().unwrap();
        assert!(
            !message.contains(SECRET),
            "native report leaked {SECRET}: {message}"
        );
        assert!(
            message.contains(
                format!(
                    "child says {}",
                    aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE
                )
                .as_str()
            ),
            "native report must retain the scrubbed provider cause: {message}"
        );
        let log = std::fs::read_to_string(trial_dir.join("logs/aiperf.log")).unwrap();
        assert!(
            log.contains("distributed run failed")
                && log.contains(
                    format!(
                        "child says {}",
                        aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE
                    )
                    .as_str()
                ),
            "{log}"
        );
        assert!(
            !log.contains(SECRET),
            "adaptive blocking-thread log leaked {SECRET}"
        );
    }
    // The primary is oracle-backed; provider-cause visibility is a native
    // console contract checked independently within each complete trial. This
    // does not distinguish per-request log records from exit-panel diagnostics.
    assert_eq!(
        result
            .stdout
            .matches("All 4 inference request(s) failed; no successful responses were collected.")
            .count(),
        2,
        "{}",
        result.stdout
    );
    for (trial, console) in failed_trial_console_segments(&result.stdout, 2)
        .into_iter()
        .enumerate()
    {
        assert!(
            console.contains(
                format!(
                    "child says {}",
                    aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE
                )
                .as_str()
            ),
            "trial {trial}: missing scrubbed provider cause:\n{console}"
        );
    }
    for output in [&result.stdout, &result.stderr] {
        assert!(!output.contains(SECRET), "adaptive output leaked {SECRET}");
    }
    let journal = journal_records(&result.artifacts.dir);
    assert!(
        journal
            .iter()
            .any(|row| row["event"]["event"] == "benchmark_started")
    );
    assert!(
        journal
            .iter()
            .any(|row| row["event"]["event"] == "outcome_recorded")
    );
    assert!(
        !result.artifacts.dir.join("sweep_aggregate").exists()
            && !result
                .artifacts
                .dir
                .join("aggregate/concurrency_3")
                .exists(),
        "an all-failed search must not publish confidence or sweep aggregates"
    );
    eprintln!(
        "A13_ADAPTIVE_SNAPSHOT_PASS calls=8 trials=2 file-log+whole-console scrubbed; each trial retains provider cause through real spawn_blocking trials"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plain_and_flag_api_keys_protect_static_and_adaptive_failure_sinks() {
    use axum::{
        Router,
        http::{HeaderMap, StatusCode},
        routing::post,
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    const SECRET: &str = "PLANTED-A14-RECORDING-CREDENTIAL";
    const BENIGN: &str = "application/json aiperf request-identifier";
    for from_cli in [false, true] {
        for adaptive in [false, true] {
            let calls = Arc::new(AtomicUsize::new(0));
            let seen = Arc::clone(&calls);
            let router = Router::new().route(
                "/v1/chat/completions",
                post(move |headers: HeaderMap| {
                    assert_eq!(
                        headers["authorization"].to_str().unwrap(),
                        format!("Bearer {SECRET}")
                    );
                    seen.fetch_add(1, Ordering::SeqCst);
                    async {
                        (
                            StatusCode::UNAUTHORIZED,
                            format!("child says {SECRET} to stderr; operational {BENIGN}"),
                        )
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
            let h = AIPerfHarness::new().await;
            let (fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3, 5]);
            let authoring = if from_cli {
                format!("--api-key {SECRET}")
            } else {
                let config = fixture.path().join("literal.yaml");
                std::fs::write(&config, format!("schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint:\n    url: http://{address}/v1/chat/completions\n    apiKey: {SECRET}\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n      osl: 1\n  phases:\n    type: concurrency\n    concurrency: 1\n    requests: 4\n")).unwrap();
                format!("--config '{}'", config.display())
            };
            let search = if adaptive {
                "--search-space phases.profiling.concurrency:1,8:int --search-metric output_token_throughput --search-direction maximize --search-max-iterations 2 --search-initial-points 1"
            } else {
                ""
            };
            let args = format!(
                "{authoring} --model mock-model --tokenizer builtin --url http://{address}/v1/chat/completions --endpoint-type chat --request-count 4 --concurrency 2 --workers-max 2 --worker-groups 2 --isl 8 --osl 1 --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry --ui none --header 'Content-Type:application/json,User-Agent:aiperf,X-Request-Id:request-identifier' {search}"
            );
            let result = h.run_timeout_with_binary(&binary, &args, 180);
            server.abort();
            assert_eq!(
                result.exit_code, 1,
                "stdout={} stderr={}",
                result.stdout, result.stderr
            );
            let trials = if adaptive { 2 } else { 1 };
            assert_eq!(
                calls.load(Ordering::SeqCst),
                4 * trials,
                "source CLI={from_cli}, adaptive={adaptive}: stdout={} stderr={}",
                result.stdout,
                result.stderr
            );
            for iteration in 0..trials {
                let trial_dir = if adaptive {
                    single_trial_dir(&result.artifacts.dir, iteration as u32)
                } else {
                    result.artifacts.dir.clone()
                };
                let native: Value = serde_json::from_slice(
                    &std::fs::read(trial_dir.join("aiperf-v2.json")).unwrap(),
                )
                .unwrap();
                // The provider really received and echoed the value unlabelled;
                // only exact recorded provenance redacts it, so the marker —
                // not a pattern — must replace every echo in the report.
                let message = native["errors"][0]["message"].as_str().unwrap();
                assert!(
                    !message.contains(SECRET),
                    "native report leaked {SECRET}: {message}"
                );
                assert!(
                    message.contains(aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE),
                    "native report must retain the scrubbed provider cause: {message}"
                );
                let log = std::fs::read_to_string(trial_dir.join("logs/aiperf.log")).unwrap();
                assert!(
                    log.contains("distributed run failed")
                        && log.contains(
                            format!(
                                "child says {}",
                                aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE
                            )
                            .as_str()
                        ),
                    "{log}"
                );
                assert!(
                    !log.contains(SECRET),
                    "CLI={from_cli} adaptive={adaptive}: {log}"
                );
                assert!(
                    log.contains(BENIGN),
                    "benign Content-Type/User-Agent/request-ID values lost: {log}"
                );
            }
            // The exit panel box-wraps long lines; compact stdout before
            // matching so a wrapped leak cannot hide.
            assert!(
                !compacted_to_token_alphabet(&result.stdout).contains(SECRET)
                    && !result.stderr.contains(SECRET)
            );
            let terminals: Vec<_> = result
                .stdout
                .lines()
                .filter(|line| line.contains("All 4 inference request(s) failed; no successful responses were collected."))
                .collect();
            assert_eq!(terminals.len(), trials);
            // Bound console visibility by complete serial trial outputs,
            // including any native exit-panel diagnostics after the primary.
            // A cause or benign header in one trial cannot satisfy another.
            for (trial, console) in failed_trial_console_segments(&result.stdout, trials)
                .into_iter()
                .enumerate()
            {
                assert!(
                    console.contains(
                        format!(
                            "child says {}",
                            aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE
                        )
                        .as_str()
                    ) && console.contains(BENIGN),
                    "trial {trial}: provider diagnostics retain scrubbed causes and benign headers:\n{console}"
                );
            }
            eprintln!(
                "A14_RECORDING_E2E_PASS cli={from_cli} adaptive={adaptive} trials={trials} calls={} file-log+whole-console scrubbed; each trial retains provider cause+benign headers",
                4 * trials
            );
        }
    }
}

/// A header-borne bearer credential. The provider REQUIRES
/// `Authorization: Bearer <TOKEN>` (every call proves the credential went on
/// the wire) and answers 401 with an unlabelled echo of either the bare token
/// or the full `<scheme> <credentials>` value. Both forms are recorded — the
/// whole header value and its RFC 9110 credentials part — so every sink,
/// including `aiperf-v2.json`, scrubs either echo. The provider's wire check
/// supplies the positive control. The bare-echo shapes distinguish recording
/// the credentials part from recording only the whole header value.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn header_bearer_credentials_protect_static_failure_sinks() {
    use axum::{
        Router,
        http::{HeaderMap, StatusCode},
        routing::post,
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Scenario {
        label: &'static str,
        token: &'static str,
        config_headers: bool,
        echo_full_value: bool,
    }
    for scenario in [
        Scenario {
            label: "cli-bare",
            token: "PLANTED-A14-BEARER-CLI-TOKEN",
            config_headers: false,
            echo_full_value: false,
        },
        Scenario {
            label: "cli-full",
            token: "PLANTED-A14-BEARER-FULL-TOKEN",
            config_headers: false,
            echo_full_value: true,
        },
        Scenario {
            label: "config-bare",
            token: "PLANTED-A14-BEARER-CFG-TOKEN",
            config_headers: true,
            echo_full_value: false,
        },
    ] {
        let token = scenario.token;
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let echo_full = scenario.echo_full_value;
        let router = Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap| {
                assert_eq!(
                    headers["authorization"].to_str().unwrap(),
                    format!("Bearer {token}"),
                    "the bearer credential must reach the provider on the wire"
                );
                seen.fetch_add(1, Ordering::SeqCst);
                async move {
                    let echo = if echo_full {
                        format!("provider says Bearer {token}")
                    } else {
                        format!("provider says {token}")
                    };
                    (StatusCode::UNAUTHORIZED, echo)
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let h = AIPerfHarness::new().await;
        let config_dir = tempfile::tempdir().unwrap();
        let authoring = if scenario.config_headers {
            let config = config_dir.path().join("bearer.yaml");
            std::fs::write(&config, format!("schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint:\n    url: http://{address}/v1/chat/completions\n    headers:\n      Authorization: Bearer {token}\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n      osl: 1\n  phases:\n    type: concurrency\n    concurrency: 2\n    requests: 4\n")).unwrap();
            format!("--config '{}'", config.display())
        } else {
            format!("--header 'Authorization:Bearer {token}'")
        };
        let args = format!(
            "{authoring} --model mock-model --tokenizer builtin --url http://{address}/v1/chat/completions --endpoint-type chat --request-count 4 --concurrency 2 --workers-max 2 --worker-groups 2 --isl 8 --osl 1 --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry --ui none"
        );
        let result = h.run_timeout(&args, 120);
        server.abort();
        let label = scenario.label;
        assert_eq!(
            result.exit_code, 1,
            "{label}: stdout={} stderr={}",
            result.stdout, result.stderr
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            4,
            "{label}: four real calls must reach the verifying provider: {}",
            result.stderr
        );
        let native: Value = serde_json::from_slice(
            &std::fs::read(result.artifacts.dir.join("aiperf-v2.json")).unwrap(),
        )
        .unwrap();
        // The provider verified the wire credential before echoing it; the
        // persisted cause must retain context without retaining the credential.
        let message = native["errors"][0]["message"].as_str().unwrap();
        assert!(
            !message.contains(token),
            "{label}: native report leaked the bearer credential"
        );
        let redacted_cause = format!(
            "provider says {}",
            aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE
        );
        assert!(
            message.contains(&redacted_cause),
            "{label}: native report must retain the scrubbed provider cause: {message}"
        );
        let log = std::fs::read_to_string(result.artifacts.dir.join("logs/aiperf.log")).unwrap();
        assert!(
            log.contains("distributed run failed") && log.contains(&redacted_cause),
            "{label}: {log}"
        );
        assert!(!log.contains(token), "{label}: log leaked {token}: {log}");
        assert!(
            !compacted_to_token_alphabet(&result.stdout).contains(token)
                && !result.stderr.contains(token),
            "{label}: console leaked {token}"
        );
        let terminals: Vec<_> = result
            .stdout
            .lines()
            .filter(|line| {
                line.contains(
                    "All 4 inference request(s) failed; no successful responses were collected.",
                )
            })
            .collect();
        assert_eq!(terminals.len(), 1, "{label}: one terminal failure line");
        assert!(
            result.stdout.contains(&redacted_cause),
            "{label}: redacted provider diagnostic missing: {}",
            result.stdout
        );
        eprintln!(
            "A14_BEARER_HEADER_E2E_PASS source={label} calls=4 wire-verified file-log+whole-console scrubbed; aiperf-v2.json retains scrubbed provider cause"
        );
    }
}

/// Complete native failed-trial output, ending after the exit panel at its
/// `Log File:` trailer. Trials execute serially; splitting at the primary
/// alone would let the preceding trial's panel satisfy the next trial's guard.
fn failed_trial_console_segments(stdout: &str, trials: usize) -> Vec<&str> {
    let primary = "All 4 inference request(s) failed; no successful responses were collected.";
    let segments: Vec<_> = stdout
        .split_inclusive("Log File:")
        .filter(|segment| segment.contains(primary))
        .collect();
    assert_eq!(segments.len(), trials, "{stdout}");
    for segment in &segments {
        assert!(
            segment.ends_with("Log File:"),
            "unfinished trial: {segment}"
        );
        assert_eq!(segment.matches(primary).count(), 1, "{segment}");
    }
    segments
}

#[test]
fn failed_trial_console_segments_do_not_share_panel_diagnostics() {
    let primary = "All 4 inference request(s) failed; no successful responses were collected.";
    let stdout = format!(
        "{primary}\nprovider says <redacted>; benign-header\nLog File: first.log\n\
         {primary}\nLog File: second.log\n"
    );
    let segments = failed_trial_console_segments(&stdout, 2);
    assert!(segments[0].contains("provider says <redacted>"));
    assert!(segments[0].contains("benign-header"));
    assert!(!segments[1].contains("provider says <redacted>"));
    assert!(!segments[1].contains("benign-header"));
}

/// The stdout exit panel box-wraps long lines mid-token, so a naive
/// `contains` is blind to a wrapped leak. Reduce a sink to the planted
/// token's alphabet (ASCII alphanumerics + hyphen) before matching; a
/// scrubbed sink carries no token fragments, so this cannot invent a leak.
fn compacted_to_token_alphabet(text: &str) -> String {
    text.chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || *ch == '-')
        .collect()
}

/// Generation parameters in `--extra-inputs` are not
/// credentials. The provider verifies `max_tokens: 4096` arrived in every
/// request body and answers with vLLM's verbatim context-length 400, which
/// names 4096 twice. The recording union (document segment rule + exact
/// query-parameter names) must leave the provider's context-limit diagnostic
/// readable in the file log and native stdout console diagnostics. The canonical
/// all-failed primary is checked separately and does not carry provider causes;
/// the substring artifact classifier would have blanked the diagnostic.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn extra_input_generation_parameters_stay_readable_in_failure_diagnostics() {
    use axum::{Router, body::Bytes, http::StatusCode, routing::post};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move |body: Bytes| {
            let text = String::from_utf8_lossy(&body).into_owned();
            assert!(
                text.contains("\"max_tokens\":4096") || text.contains("\"max_tokens\": 4096"),
                "max_tokens must reach the provider on the wire: {text}"
            );
            seen.fetch_add(1, Ordering::SeqCst);
            async {
                (
                    StatusCode::BAD_REQUEST,
                    // vLLM's verbatim context-length rejection.
                    "This model's maximum context length is 4096 tokens. However, you requested 4105 tokens (9 in the messages, 4096 in the completion).",
                )
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let h = AIPerfHarness::new().await;
    let args = format!(
        "--extra-inputs temperature:0 --extra-inputs max_tokens:4096 --model mock-model --tokenizer builtin --url http://{address}/v1/chat/completions --endpoint-type chat --request-count 4 --concurrency 2 --workers-max 2 --worker-groups 2 --isl 8 --osl 1 --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry --ui none"
    );
    let result = h.run_timeout(&args, 120);
    server.abort();
    assert_eq!(
        result.exit_code, 1,
        "stdout={} stderr={}",
        result.stdout, result.stderr
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        4,
        "four wire-verified calls: {}",
        result.stderr
    );
    let native: Value = serde_json::from_slice(
        &std::fs::read(result.artifacts.dir.join("aiperf-v2.json")).unwrap(),
    )
    .unwrap();
    assert!(
        native["errors"][0]["message"]
            .as_str()
            .unwrap()
            .contains("4096"),
        "native error must carry the diagnostic"
    );
    let log = std::fs::read_to_string(result.artifacts.dir.join("logs/aiperf.log")).unwrap();
    for (sink, text) in [("log", log.as_str()), ("stdout", result.stdout.as_str())] {
        assert!(
            text.contains("4096"),
            "{sink}: the context-length diagnostic must stay readable"
        );
        assert!(
            !text.contains("<redacted>")
                && !text.contains(aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE),
            "{sink}: no part of this run is a credential, nothing may blank"
        );
    }
    // The exit panel box-wraps long lines and may split "4096" mid-number;
    // compact before the presence check (and the blanking check).
    let panel = compacted_to_token_alphabet(&result.stdout);
    assert!(
        panel.contains("4096"),
        "stdout: the context-length diagnostic must stay readable"
    );
    assert!(
        !result.stdout.contains("<redacted>")
            && !result
                .stdout
                .contains(aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE),
        "stdout: no part of this run is a credential, nothing may blank"
    );
    let terminals: Vec<_> = result
        .stdout
        .lines()
        .filter(|line| {
            line.contains(
                "All 4 inference request(s) failed; no successful responses were collected.",
            )
        })
        .collect();
    assert_eq!(terminals.len(), 1);
    assert!(
        result
            .stdout
            .contains("maximum context length is 4096 tokens"),
        "per-request diagnostics keep the context limit: {}",
        result.stdout
    );
    eprintln!(
        "A14_EXTRA_GENERATION_PARAMS_PASS calls=4 4096 visible in file-log+stdout provider diagnostics; canonical primary checked separately; nothing blanked"
    );
}

fn journal_records(artifact_dir: &Path) -> Vec<Value> {
    let path = artifact_dir.join("adaptive_search/planner.journal");
    let text = std::fs::read_to_string(&path).expect("read planner journal");
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("parse journal record"))
        .collect()
}

/// Rewrite a completed fixture journal into an interrupted resume case. Every
/// record length and checksum is re-derived after the requested infrastructure
/// edit, preserving the native append-only lifecycle encoding.
fn rewrite_journal_for_resume(
    artifact_dir: &Path,
    infrastructure_failure: bool,
    resume_before_proposal: Option<u32>,
) {
    let path = artifact_dir.join("adaptive_search/planner.journal");
    let mut records = journal_records(artifact_dir);
    if let Some(proposal) = resume_before_proposal {
        // Keep the authored search budget unchanged while restoring a genuine
        // prefix. Removing the discarded trial's artifacts makes its resumed
        // execution observable rather than accepting the setup run's output.
        let trial_id = format!("native-trial-{proposal:08}");
        let cutoff = records
            .iter()
            .position(|record| record["event"]["trial_id"] == trial_id)
            .expect("setup reached the proposal to interrupt");
        records.truncate(cutoff);
        std::fs::remove_dir_all(proposal_dir(artifact_dir, proposal))
            .expect("discard interrupted setup proposal artifacts");
    }
    records.retain(|record| record["event"]["event"] != "search_completed");
    for record in &mut records {
        if record["event"]["event"] == "outcome_recorded" {
            let event = record["event"].as_object_mut().unwrap();
            if infrastructure_failure {
                event.insert("has_infrastructure_error".to_owned(), Value::from(true));
            }
        }
        // Journal integrity covers the typed event encoding, not map insertion
        // order. Inserting a newly true infrastructure flag must preserve it.
        let event: aiperf_workloads::resolve::planner::JournalEvent =
            serde_json::from_value(record["event"].clone()).expect("decode edited journal event");
        record["length"] = Value::from(serde_json::to_vec(&event).unwrap().len());
        let sequence = record["sequence"].as_u64().expect("journal sequence");
        let checksum =
            blake3::hash(&serde_json::to_vec(&(sequence, &event)).expect("encode checksum input"))
                .to_hex()
                .to_string();
        record["checksum"] = Value::from(checksum);
    }
    let mut encoded = records
        .iter()
        .map(|record| serde_json::to_string(record).expect("encode journal record"))
        .collect::<Vec<_>>()
        .join("\n");
    encoded.push('\n');
    std::fs::write(path, encoded).expect("write resume journal");
}

fn event_trial_ids<'a>(records: &'a [Value], event: &str) -> Vec<&'a str> {
    records
        .iter()
        .filter(|record| record["event"]["event"] == event)
        .map(|record| {
            record["event"]["trial_id"]
                .as_str()
                .expect("journal trial_id")
        })
        .collect()
}

/// Assert the planner journal contract: the fixture served the session, every
/// proposal ran its full lifecycle, and each proposal produced exactly one
/// pooled tell — never one per trial.
fn assert_journal(artifact_dir: &Path) {
    let records = journal_records(artifact_dir);
    let count = |event: &str| {
        records
            .iter()
            .filter(|record| record["event"]["event"] == event)
            .count()
    };
    for (event, expected) in [
        ("session_contract_persisted", 1),
        ("session_initialized", 1),
        ("ask_issued", 2),
        ("suggestion_accepted", 2),
        ("benchmark_started", 2),
        ("outcome_recorded", 2),
        ("tell_dispatched", 2),
        ("tell_acknowledged", 2),
        ("search_completed", 1),
    ] {
        assert_eq!(count(event), expected, "journal event {event} count");
    }

    // Planner traffic really went through the protocol-v2 fixture.
    let initialized = records
        .iter()
        .find(|record| record["event"]["event"] == "session_initialized")
        .expect("session_initialized record");
    assert_eq!(
        initialized["event"]["helper_identity"].as_str(),
        Some("adaptive-fixture")
    );

    // The durable session identity records the *resolved* wire
    // planner, which is what the resume identity check compares against. This
    // run authors no `--search-planner`, so the authored default is `bayesian`
    // and the resolved planner is `optuna`; journaling the authored name would
    // make the run fail its own resume check. This is the append call site, not
    // the helper it calls.
    assert_eq!(
        initialized["event"]["planner"].as_str(),
        Some("optuna"),
        "the session identity records the resolved wire planner, not the authored name"
    );

    // One pooled tell per proposal, in proposal order, each acknowledged.
    let expected_trials = ["native-trial-00000000", "native-trial-00000001"];
    assert_eq!(
        event_trial_ids(&records, "tell_dispatched"),
        expected_trials
    );
    assert_eq!(
        event_trial_ids(&records, "tell_acknowledged"),
        expected_trials
    );
    assert_eq!(
        event_trial_ids(&records, "outcome_recorded"),
        expected_trials
    );
    for record in records
        .iter()
        .filter(|record| record["event"]["event"] == "outcome_recorded")
    {
        assert_eq!(record["event"]["state"].as_str(), Some("complete"));
        assert_eq!(record["event"]["exit_code"].as_i64(), Some(0));
    }

    // Convergence stops cells; it never stops the search — the loop ran to
    // its iteration budget.
    let completed = records
        .iter()
        .find(|record| record["event"]["event"] == "search_completed")
        .expect("search_completed record");
    assert_eq!(
        completed["event"]["reason"].as_str(),
        Some("budget_exhausted")
    );
    assert_eq!(completed["event"]["exit_code"].as_i64(), Some(0));
}

/// The helper owns result-dependent policy: when it answers `search_complete`
/// the loop must end through its normal completion path and journal the
/// helper's own reason. `budget_exhausted` is a native verdict and must never
/// overwrite a helper-decided completion (`aiperf::profile`).
#[tokio::test]
async fn adaptive_search_journals_helper_search_complete_reason() {
    const REASON: &str = "SciPy planner exhausted its bounded candidate grid";
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) =
        crate::adaptive_fixture::installed_adaptive_fixture_completing(&[3], 1, REASON);
    // The iteration budget is deliberately larger than the number of proposals
    // the fixture serves, so the helper's completion is unambiguously the stop.
    let args = adaptive_cell_args(&h.mock.url, false)
        .replace("--search-max-iterations 2", "--search-max-iterations 5");
    let r = h.run_timeout_with_binary(&binary, &args, 300);
    assert_eq!(
        r.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );

    let records = journal_records(h.artifact_path());
    let count = |event: &str| {
        records
            .iter()
            .filter(|record| record["event"]["event"] == event)
            .count()
    };
    // One proposal ran its full lifecycle; the second ask ended the search.
    for (event, expected) in [
        ("ask_issued", 2),
        ("suggestion_accepted", 1),
        ("benchmark_started", 1),
        ("outcome_recorded", 1),
        ("tell_dispatched", 1),
        ("tell_acknowledged", 1),
        ("search_completed", 1),
    ] {
        assert_eq!(count(event), expected, "journal event {event} count");
    }

    let completed = records
        .iter()
        .find(|record| record["event"]["event"] == "search_completed")
        .expect("search_completed record");
    assert_eq!(completed["event"]["reason"].as_str(), Some(REASON));
    assert_eq!(completed["event"]["exit_code"].as_i64(), Some(0));
    // The stop reason must reach the console too, not only the journal: a
    // scripted (`--ui none`) run would otherwise end with no indication of why
    // the search stopped.
    assert!(
        r.stdout.contains(&format!("Search ended: {REASON}")),
        "the console must report the helper's stop reason; stdout:\n{}",
        r.stdout
    );
    assert!(
        !records
            .iter()
            .any(|record| record["event"]["reason"] == "budget_exhausted"),
        "a helper-decided completion must not be relabelled as a native budget verdict"
    );
    assert!(
        !proposal_dir(h.artifact_path(), 1).exists(),
        "the loop must stop at the helper's search_complete"
    );
}

#[tokio::test]
async fn one_point_sla_infeasible_search_publishes_single_run_aggregates() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture_completing(
        &[3],
        1,
        "smooth_isotonic_no_pass_in_range",
    );
    let result =
        h.run_timeout_with_binary(&binary, &single_infeasible_adaptive_args(&h.mock.url), 300);
    assert_eq!(
        result.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        result.stdout, result.stderr
    );

    let confidence_path = h
        .artifact_path()
        .join("aggregate/concurrency_3/profile_export_aiperf_aggregate.json");
    let confidence: Value = serde_json::from_slice(
        &std::fs::read(&confidence_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", confidence_path.display())),
    )
    .expect("decode one-point confidence aggregate");
    assert_eq!(confidence["metadata"]["num_successful_runs"], 1);
    assert_eq!(confidence["metadata"]["single_run"], true);
    assert!(confidence_path.with_extension("csv").is_file());

    let sweep_path = h
        .artifact_path()
        .join("sweep_aggregate/profile_export_aiperf_sweep.json");
    let sweep: Value = serde_json::from_slice(
        &std::fs::read(&sweep_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", sweep_path.display())),
    )
    .expect("decode one-point sweep aggregate");
    assert_eq!(sweep["num_successful_runs"], 1);
    assert_eq!(
        sweep["per_combination_metrics"].as_array().unwrap().len(),
        1
    );
    assert_eq!(sweep["metadata"]["sla_constraints"]["feasible_count"], 0);
    assert_eq!(sweep["metadata"]["sla_constraints"]["infeasible_count"], 1);
    let metrics = sweep["per_combination_metrics"][0]["metrics"]
        .as_object()
        .expect("single-trial metric map");
    assert!(metrics.contains_key("time_to_first_token"));
    assert!(metrics["time_to_first_token"]["p95"].is_number());
    assert!(!metrics.contains_key("time_to_first_token_p95"));
    let sweep_csv = std::fs::read_to_string(sweep_path.with_extension("csv")).unwrap();
    assert!(sweep_csv.contains("time_to_first_token"));
    assert!(!sweep_csv.contains("time_to_first_token_p95"));
}

// No --ui or runtime.ui is authored: only the real stdout capability changes.
async fn config_v2_default_ui_resume(terminal_first: bool) {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("default-ui.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint: {{url: {}, type: chat, streaming: true}}\n  dataset: {{type: synthetic, prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n",
            h.mock.url
        ),
    )
    .unwrap();
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture_completing(
        &[3],
        2,
        "fixture candidates exhausted",
    );
    let args = format!(
        "--config {} --tokenizer builtin --random-seed 42 --workers-max 1 \
         --search-space phases.profiling.concurrency:1,8:int \
         --search-metric output_token_throughput --search-direction maximize \
         --search-max-iterations 3 --search-initial-points 1 --num-profile-runs 1",
        config.display()
    );
    let run = |terminal| {
        if terminal {
            let (code, text) = PtyRun::spawn_binary(
                &binary,
                &format!(
                    "profile {args} --artifact-dir {}",
                    h.artifact_path().display()
                ),
            )
            .finish();
            assert_eq!(code, Some(0), "{}", tail(&text));
            assert!(
                text.contains("\x1b[?1049h") && text.contains("\x1b[?1049l"),
                "the default dashboard must acquire and release the PTY: {}",
                tail(&text)
            );
        } else {
            let result = h.run_timeout_with_binary(&binary, &args, 300);
            assert_eq!(
                result.exit_code, 0,
                "stdout:\n{}\nstderr:\n{}",
                result.stdout, result.stderr
            );
            assert!(!result.stdout.contains("\x1b[?1049h"));
        }
    };
    run(terminal_first);
    assert_eq!(
        read_summary(&single_trial_dir(h.artifact_path(), 0))["input_config"]["runtime"]["ui"],
        // The authored projection omits the unauthored dashboard default;
        // the PTY acquire/release assertion above establishes the actual UI.
        if terminal_first {
            Value::Null
        } else {
            Value::from("none")
        }
    );
    let before = journal_records(h.artifact_path());
    let contract = before
        .iter()
        .find(|record| record["event"]["event"] == "session_contract_persisted")
        .unwrap()["event"]
        .clone();
    rewrite_journal_for_resume(h.artifact_path(), false, Some(1));
    for directory in ["aggregate", "sweep_aggregate"] {
        std::fs::remove_dir_all(h.artifact_path().join(directory)).unwrap();
    }
    run(!terminal_first);
    assert_eq!(
        read_summary(&single_trial_dir(h.artifact_path(), 1))["input_config"]["runtime"]["ui"],
        if terminal_first {
            Value::from("none")
        } else {
            Value::Null
        }
    );
    let after = journal_records(h.artifact_path());
    assert_eq!(
        after
            .iter()
            .find(|record| record["event"]["event"] == "session_contract_persisted")
            .unwrap()["event"],
        contract,
        "resume never migrates the stored v1 binding"
    );
    for (event, expected) in [
        ("benchmark_started", 2),
        ("outcome_recorded", 2),
        ("search_completed", 1),
    ] {
        assert_eq!(
            after
                .iter()
                .filter(|record| record["event"]["event"] == event)
                .count(),
            expected,
            "the restored first cell is not rerun: {event}"
        );
    }
}

#[tokio::test]
async fn config_v2_default_ui_resume_headless_to_terminal() {
    config_v2_default_ui_resume(false).await;
}

#[tokio::test]
async fn config_v2_default_ui_resume_terminal_to_headless() {
    config_v2_default_ui_resume(true).await;
}

#[tokio::test]
async fn replayed_infrastructure_failure_explains_the_aggregation_veto() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture_completing(
        &[3],
        1,
        "smooth_isotonic_no_pass_in_range",
    );
    let first =
        h.run_timeout_with_binary(&binary, &single_infeasible_adaptive_args(&h.mock.url), 300);
    assert_eq!(first.exit_code, 0);
    rewrite_journal_for_resume(h.artifact_path(), true, None);
    for directory in ["aggregate", "sweep_aggregate"] {
        std::fs::remove_dir_all(h.artifact_path().join(directory)).unwrap();
    }

    let resumed =
        h.run_timeout_with_binary(&binary, &single_infeasible_adaptive_args(&h.mock.url), 300);
    assert_eq!(
        resumed.exit_code, 1,
        "stdout:\n{}\nstderr:\n{}",
        resumed.stdout, resumed.stderr
    );
    assert!(
        resumed.stdout.contains("infrastructure execution failure"),
        "the veto reason must be visible: {}",
        resumed.stdout
    );
    assert!(
        resumed.stdout.contains("native-trial-00000000"),
        "the veto must name the recorded trial: {}",
        resumed.stdout
    );
    assert!(
        !h.artifact_path()
            .join("aggregate/concurrency_3/profile_export_aiperf_aggregate.json")
            .exists()
    );
    assert!(
        !h.artifact_path()
            .join("sweep_aggregate/profile_export_aiperf_sweep.json")
            .exists()
    );
}

#[tokio::test]
async fn infrastructure_dashboard_resume_prints_the_veto_after_release() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture_completing(
        &[3],
        3,
        "smooth_isotonic_no_pass_in_range",
    );
    let first = h.run_timeout_with_binary(
        &binary,
        &adaptive_args_with_ui_and_iterations(&h.mock.url, "none", 3),
        300,
    );
    assert_eq!(
        first.exit_code, 0,
        "setup run failed: stdout:\n{}\nstderr:\n{}",
        first.stdout, first.stderr
    );
    rewrite_journal_for_resume(h.artifact_path(), true, Some(2));
    for directory in ["aggregate", "sweep_aggregate"] {
        std::fs::remove_dir_all(h.artifact_path().join(directory)).unwrap();
    }

    let run = PtyRun::spawn_binary(
        &binary,
        &format!(
            "profile {} --artifact-dir {}",
            adaptive_args_with_ui_and_iterations(&h.mock.url, "dashboard", 3),
            h.artifact_path().display()
        ),
    );
    let (code, text) = run.finish();
    assert!(
        proposal_dir(h.artifact_path(), 2).exists(),
        "the dashboard run resumes the edited root and executes its third proposal: {text}"
    );
    assert!(
        journal_records(h.artifact_path()).iter().any(|record| {
            record["event"]["event"] == "outcome_recorded"
                && record["event"]["trial_id"] == "native-trial-00000002"
                && record["event"]["state"] == "complete"
        }),
        "the resumed third proposal must complete: {text}"
    );
    assert_eq!(code, Some(1), "output tail: {}", tail(&text));
    assert!(text.contains("\x1b[?1049l"), "dashboard released: {text}");
    let after_screen = strip_ansi_sequences(text.rsplit("\x1b[?1049l").next().unwrap_or_default());
    assert!(
        after_screen.contains("infrastructure execution failure")
            && after_screen.contains("native-trial-00000000"),
        "the trial-scoped veto must follow dashboard release: {after_screen}"
    );
}

#[tokio::test]
async fn repeated_successful_coordinate_aggregates_without_collision() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture_completing(
        &[3],
        2,
        "smooth_isotonic_no_pass_in_range",
    );
    let result =
        h.run_timeout_with_binary(&binary, &single_infeasible_adaptive_args(&h.mock.url), 300);
    assert_eq!(
        result.exit_code, 0,
        "a repeated successful coordinate must aggregate, not collide: stdout:\n{}\nstderr:\n{}",
        result.stdout, result.stderr
    );
    for iteration in 0..2 {
        assert!(
            single_trial_dir(h.artifact_path(), iteration)
                .join("profile_export_aiperf.json")
                .is_file(),
            "proposal {iteration} completed before aggregation"
        );
    }
    assert!(!proposal_dir(h.artifact_path(), 2).exists());

    let confidence_path = h
        .artifact_path()
        .join("aggregate/concurrency_3/profile_export_aiperf_aggregate.json");
    let confidence: Value = serde_json::from_slice(
        &std::fs::read(&confidence_path).expect("read repeated-coordinate confidence aggregate"),
    )
    .expect("decode repeated-coordinate confidence aggregate");
    assert_eq!(confidence["metadata"]["num_profile_runs"], 1);
    assert_eq!(confidence["metadata"]["num_successful_runs"], 1);
    assert_eq!(confidence["metadata"]["single_run"], true);
    assert!(confidence_path.with_extension("csv").is_file());

    let sweep_path = h
        .artifact_path()
        .join("sweep_aggregate/profile_export_aiperf_sweep.json");
    let sweep: Value = serde_json::from_slice(
        &std::fs::read(&sweep_path).expect("read repeated-coordinate sweep aggregate"),
    )
    .expect("decode repeated-coordinate sweep aggregate");
    assert_eq!(sweep["num_profile_runs"], 2);
    assert_eq!(sweep["num_successful_runs"], 2);
    assert_eq!(
        sweep["per_combination_metrics"].as_array().unwrap().len(),
        1,
        "the last successful proposal supplies the single coordinate row"
    );
    assert_eq!(sweep["metadata"]["sla_constraints"]["feasible_count"], 0);
    assert_eq!(sweep["metadata"]["sla_constraints"]["infeasible_count"], 1);
    let journal = journal_records(h.artifact_path());
    assert_eq!(
        journal
            .iter()
            .filter(|record| record["event"]["event"] == "outcome_recorded")
            .count(),
        2
    );
    assert_eq!(
        journal
            .iter()
            .filter(|record| record["event"]["event"] == "search_completed")
            .count(),
        1
    );
}

#[tokio::test]
async fn one_point_adaptive_aggregation_failure_propagates() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let collision = h
        .artifact_path()
        .join("aggregate/concurrency_3/profile_export_aiperf_aggregate.json");
    let (_fixture, binary) =
        crate::adaptive_fixture::installed_adaptive_fixture_completing_with_collision(
            &[3],
            1,
            "smooth_isotonic_no_pass_in_range",
            &collision,
            &h.artifact_path()
                .join(".aip-test-aggregate-collision-injected"),
            b"do not overwrite",
        );
    let result =
        h.run_timeout_with_binary(&binary, &single_infeasible_adaptive_args(&h.mock.url), 300);
    assert_eq!(
        result.exit_code, 1,
        "stdout:\n{}\nstderr:\n{}",
        result.stdout, result.stderr
    );
    assert!(
        result
            .stderr
            .contains("publish confidence aggregate for search_iter_0000"),
        "aggregation failure must retain its owning context: {}",
        result.stderr
    );
    assert_eq!(std::fs::read(&collision).unwrap(), b"do not overwrite");
    assert!(
        single_trial_dir(h.artifact_path(), 0)
            .join("profile_export_aiperf.json")
            .is_file(),
        "the benchmark succeeded before aggregate publication failed"
    );
    assert!(
        !journal_records(h.artifact_path())
            .iter()
            .any(|record| record["event"]["event"] == "search_completed"),
        "a failed aggregate generation is not a completed search"
    );

    std::fs::remove_dir_all(collision.parent().unwrap()).unwrap();
    let recovered =
        h.run_timeout_with_binary(&binary, &single_infeasible_adaptive_args(&h.mock.url), 300);
    assert_eq!(
        recovered.exit_code, 0,
        "removing the foreign collision must permit aggregate recovery; stdout:\n{}\nstderr:\n{}",
        recovered.stdout, recovered.stderr
    );
    assert!(collision.is_file());
    let journal = journal_records(h.artifact_path());
    for (event, expected) in [
        ("benchmark_started", 1),
        ("outcome_recorded", 1),
        ("search_completed", 1),
    ] {
        assert_eq!(
            journal
                .iter()
                .filter(|record| record["event"]["event"] == event)
                .count(),
            expected,
            "recovery replays the completed cell without rerunning it: {event}"
        );
    }
}

#[tokio::test]
async fn adaptive_sweep_export_failure_recovers_the_published_cell() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let sweep_collision = h
        .artifact_path()
        .join("sweep_aggregate/profile_export_aiperf_sweep.json");
    let (_fixture, binary) =
        crate::adaptive_fixture::installed_adaptive_fixture_completing_with_collision(
            &[3],
            1,
            "smooth_isotonic_no_pass_in_range",
            &sweep_collision,
            &h.artifact_path().join(".aip-test-sweep-collision-injected"),
            b"foreign sweep output",
        );
    let first =
        h.run_timeout_with_binary(&binary, &single_infeasible_adaptive_args(&h.mock.url), 300);
    assert_eq!(
        first.exit_code, 1,
        "stdout:\n{}\nstderr:\n{}",
        first.stdout, first.stderr
    );
    let confidence = h
        .artifact_path()
        .join("aggregate/concurrency_3/profile_export_aiperf_aggregate.json");
    assert!(
        confidence.is_file(),
        "the per-cell pair commits before the sweep writer fails"
    );
    assert!(
        !journal_records(h.artifact_path())
            .iter()
            .any(|record| record["event"]["event"] == "search_completed")
    );

    std::fs::remove_dir_all(sweep_collision.parent().unwrap()).unwrap();
    let recovered =
        h.run_timeout_with_binary(&binary, &single_infeasible_adaptive_args(&h.mock.url), 300);
    assert_eq!(
        recovered.exit_code, 0,
        "identical per-cell output must admit retry; stdout:\n{}\nstderr:\n{}",
        recovered.stdout, recovered.stderr
    );
    assert!(confidence.with_extension("csv").is_file());
    assert!(sweep_collision.is_file());
    assert!(sweep_collision.with_extension("csv").is_file());
}

#[tokio::test]
async fn fresh_adaptive_search_rotates_prior_aggregate_generation() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let static_args = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --tokenizer builtin --request-count 1 --concurrency 1,2 --ui none",
        h.mock.url
    );
    let static_result = h.run_timeout(&static_args, 180);
    assert_eq!(
        static_result.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        static_result.stdout, static_result.stderr
    );
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture_completing(
        &[3],
        1,
        "smooth_isotonic_no_pass_in_range",
    );
    let result =
        h.run_timeout_with_binary(&binary, &single_infeasible_adaptive_args(&h.mock.url), 300);
    assert_eq!(
        result.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        result.stdout, result.stderr
    );
    assert!(
        h.artifact_path()
            .join(".aiperf-history/run-0001/sweep_aggregate/profile_export_aiperf_sweep.json")
            .is_file(),
        "the static sweep generation must be archived before adaptive trials"
    );
    assert!(
        h.artifact_path()
            .join("aggregate/concurrency_3/profile_export_aiperf_aggregate.json")
            .is_file()
    );
    assert!(
        h.artifact_path()
            .join("sweep_aggregate/profile_export_aiperf_sweep.json")
            .is_file()
    );
}

#[tokio::test]
async fn adaptive_post_process_publishes_derived_artifact() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture_completing(
        &[3],
        1,
        "smooth_isotonic_no_pass_in_range",
    );
    let config = h.artifact_path().join("adaptive-post-process.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    url: {}\n    streaming: true\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n      osl: 4\n  phases:\n    type: concurrency\n    concurrency: 1\n    requests: 4\nsweep:\n  type: adaptive_search\n  planner: smooth_isotonic\n  maxIterations: 5\n  nInitialPoints: 1\n  searchSpace:\n    - {{path: phases.profiling.concurrency, lo: 1, hi: 8, kind: int}}\n  objectives:\n    - {{metric: output_token_throughput, stat: avg, direction: maximize}}\n  postProcess:\n    handler: degradation_knee_detect\n    params: {{metric_tag: request_latency, stat: p99, threshold_pct: 0.2}}\n    outputFilename: degradation_knee.json\n",
            h.mock.url
        ),
    )
    .unwrap();
    let args = format!(
        "--config '{}' --tokenizer builtin --random-seed 42 --ui none",
        config.display()
    );
    let result = h.run_timeout_with_binary(&binary, &args, 300);
    assert_eq!(
        result.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        result.stdout, result.stderr
    );
    assert!(
        h.artifact_path()
            .join("sweep_aggregate/degradation_knee.json")
            .is_file(),
        "adaptive postProcess must publish its derived artifact"
    );
    assert!(
        !h.artifact_path()
            .join("sweep_aggregate/post_process_errors.json")
            .exists()
    );
}

/// Vary arm: under `--vary-seed-per-trial` every trial derives its own seed
/// via `derive_trial_seed(root, label, trial)` = SHA-256 of
/// "{root}:variation:{label}:trial:{trial}", first 8 bytes big-endian, masked
/// to 63 bits — the oracle algebra (ai-dynamo/aiperf @ 62510dc2b;
/// implementation `aiperf::profile` `derive_trial_seed`). The pinned
/// vectors below
/// were computed by replicating that algebra against the in-tree pins
/// (`derive_trial_seed(42, "base", 0)` = 6858774025263032934 and the
/// non-vary `search_iter_0001..3` vectors) and then applied to this test's
/// labels.
#[tokio::test]
async fn adaptive_cells_vary_seed_per_trial_converge_and_pool_tells() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3, 5]);
    let r = h.run_timeout_with_binary(&binary, &adaptive_cell_args(&h.mock.url, true), 300);
    assert_eq!(
        r.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );

    let summaries = assert_converged_cells(h.artifact_path());
    assert_journal(h.artifact_path());

    let seeds: Vec<u64> = summaries
        .iter()
        .map(|summary| {
            summary["run_info"]["random_seed"]
                .as_u64()
                .expect("run random_seed")
        })
        .collect();
    assert_eq!(
        seeds,
        vec![
            1_515_683_629_333_995_574, // derive_trial_seed(42, "search_iter_0000", 0)
            4_480_105_207_310_977_497, // derive_trial_seed(42, "search_iter_0000", 1)
            8_800_493_168_100_303_552, // derive_trial_seed(42, "search_iter_0001", 0)
            1_462_390_908_036_278_655, // derive_trial_seed(42, "search_iter_0001", 1)
        ]
    );
}

/// Non-vary arm: iteration 0 keeps the base seed on every trial; later
/// iterations derive one seed per variation shared across the cell. The exact
/// derivation vectors are pinned by the dry-run tests in
/// `native_profile_search_options.rs`; this arm asserts the live relations
/// without duplicating them.
#[tokio::test]
async fn adaptive_cells_share_variation_seed_without_vary() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3, 5]);
    let r = h.run_timeout_with_binary(&binary, &adaptive_cell_args(&h.mock.url, false), 300);
    assert_eq!(
        r.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );

    let summaries = assert_converged_cells(h.artifact_path());
    assert_journal(h.artifact_path());

    let seeds: Vec<u64> = summaries
        .iter()
        .map(|summary| {
            summary["run_info"]["random_seed"]
                .as_u64()
                .expect("run random_seed")
        })
        .collect();
    assert_eq!(seeds[0], 42, "iteration 0 keeps the base seed");
    assert_eq!(
        seeds[1], 42,
        "iteration 0 keeps the base seed on every trial"
    );
    assert_eq!(
        seeds[2], seeds[3],
        "a non-vary cell shares one variation seed across trials"
    );
    assert_ne!(seeds[2], 42, "iteration 1 derives its variation seed");
}

/// The local adaptive path must publish the oracle-shaped
/// `search_history.json` at the artifact root, exactly as the Kubernetes sweep
/// controller does. The trajectory is rewritten
/// after every recorded iteration and once more with the terminal reason, so a
/// partial search survives a crash or cancellation.
#[tokio::test]
async fn adaptive_search_publishes_search_history_at_the_artifact_root() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3, 5]);
    let r = h.run_timeout_with_binary(&binary, &adaptive_cell_args(&h.mock.url, false), 300);
    assert_eq!(
        r.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );

    // The artifact sits beside `sweep_aggregate/`, NOT inside it, and never
    // under the per-iteration proposal directories.
    let path = h.artifact_path().join("search_history.json");
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let history: Value = serde_json::from_slice(&bytes).expect("parse search_history.json");

    assert_eq!(history["recipe"], Value::Null, "ad-hoc sweep has no recipe");
    assert_eq!(
        history["convergence_reason"], "max_iterations",
        "the terminal rewrite records why the loop stopped in the oracle's own \
         vocabulary: {history}"
    );

    let iterations = history["iterations"]
        .as_array()
        .unwrap_or_else(|| panic!("iterations array: {history}"));
    assert_eq!(iterations.len(), 2, "one row per proposal: {history}");
    // The fixture cycles [3, 5] as `phases.profiling.concurrency`; no SLA
    // filters are configured, so every iteration is feasible by definition.
    for (position, expected) in [(0usize, 3.0f64), (1, 5.0)] {
        let row = &iterations[position];
        assert_eq!(row["iteration_idx"].as_u64(), Some(position as u64));
        assert_eq!(
            row["variation_values"]["phases.profiling.concurrency"].as_f64(),
            Some(expected),
            "proposed concurrency at iteration {position}"
        );
        assert_eq!(row["feasible"], true, "iteration {position}");
        assert!(
            row["objective_values"][0].as_f64().is_some(),
            "iteration {position} carries a scored objective: {row}"
        );
        assert_eq!(row["non_monotonic_warning"], false);
    }

    let best = history["best_trials"]
        .as_array()
        .unwrap_or_else(|| panic!("best_trials array: {history}"));
    assert_eq!(best.len(), 1, "single-objective argmax: {history}");
    assert_eq!(best[0]["feasible_count"].as_u64(), Some(2));
    assert_eq!(best[0]["pareto_rank"].as_u64(), Some(0));
    assert_eq!(
        best[0]["variation_values"]["phases.profiling.concurrency"].as_f64(),
        Some(5.0),
        "maximize output_token_throughput picks the winning proposal"
    );

    // A 1-D search space over one swept axis reports the empirical boundary:
    // the highest feasible swept value, with no infeasible bracket because no
    // SLA filter was configured.
    let boundary = &history["boundary_summary"];
    assert_eq!(boundary["swept_dim_path"], "phases.profiling.concurrency");
    assert_eq!(boundary["feasible_max"]["value"].as_f64(), Some(5.0));
    assert_eq!(boundary["infeasible_min"], Value::Null);
}

/// The smooth-isotonic planner latches `boundary_type` / `binding_constraint`
/// inside the helper process, so the only route to the artifact is the terminal
/// `search_complete` response. This asserts the whole boundary: a smooth
/// sweep's raw `search_history.json` carries both extras, populated, inside the
/// `boundary_summary` block the oracle's planner-precomputed summary writes.
#[tokio::test]
async fn smooth_isotonic_search_history_projects_the_planner_latched_boundary() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) =
        crate::adaptive_fixture::installed_adaptive_fixture_completing_with_boundary(
            &[3, 5],
            2,
            "smooth_isotonic_precision_reached",
            "smooth",
            "time_to_first_token:p95",
        );
    let args = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --tokenizer builtin \
         --request-count 4 --concurrency 1 \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
         --extra-inputs ignore_eos:true --ui none \
         --random-seed 42 \
         --search-planner smooth_isotonic \
         --search-space phases.profiling.concurrency:1,8:int \
         --search-metric output_token_throughput --search-direction maximize \
         --search-sla time_to_first_token:p95:lt:200 \
         --search-max-iterations 4 --search-initial-points 1 \
         --num-profile-runs 1",
        h.mock.url
    );
    let r = h.run_timeout_with_binary(&binary, &args, 300);
    assert_eq!(
        r.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );

    let path = h.artifact_path().join("search_history.json");
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let history: Value = serde_json::from_slice(&bytes).expect("parse search_history.json");
    assert_eq!(
        history["convergence_reason"], "smooth_isotonic_precision_reached",
        "the terminal rewrite records the helper's reason: {history}"
    );
    let boundary = &history["boundary_summary"];
    assert_eq!(
        boundary["swept_dim_path"], "phases.profiling.concurrency",
        "raw artifact: {history}"
    );
    assert_eq!(
        boundary["boundary_type"], "smooth",
        "the planner-latched boundary classification must reach the raw artifact: {history}"
    );
    assert_eq!(
        boundary["binding_constraint"], "time_to_first_token:p95",
        "the planner-latched binding SLO key must reach the raw artifact: {history}"
    );
}

/// Non-default SLA knobs reach executable per-probe artifacts: three candidate
/// rows, coarse's 300-request profiling bound, and excluded first/replicate
/// warmup phases. A nonzero 0.25s override is observable on repeats because it
/// selects the 15s floor rather than the unset default's 30s floor. The helper
/// `init` carries the replicate budget the smooth-isotonic policy consumes
/// (`tests/unit/test_planner_shim.py` pins that policy's replicate sequence).
#[tokio::test]
async fn smooth_isotonic_sla_knobs_shape_probe_runs_and_artifacts() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let init_log = h.artifact_path().join("planner-init.json");
    let (_fixture, binary) =
        crate::adaptive_fixture::installed_adaptive_fixture_recording_init(&[2, 2, 2], &init_log);
    let config = h.artifact_path().join("adaptive-sla-knobs.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    url: {}\n    streaming: true\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n      osl: 4\n  phases:\n    type: concurrency\n    concurrency: 1\n    duration: 120\nsweep:\n  type: adaptive_search\n  planner: smooth_isotonic\n  maxIterations: 3\n  nInitialPoints: 1\n  slaReplicates: 3\n  slaPrecision: coarse\n  slaWarmupSeconds: 0.25\n  searchSpace:\n    - {{path: phases.profiling.concurrency, lo: 1, hi: 8, kind: int}}\n  objectives:\n    - {{metric: output_token_throughput, stat: avg, direction: maximize}}\n  slaFilters:\n    - {{metric_tag: time_to_first_token, stat: p95, op: lt, threshold: 200.0}}\n",
            h.mock.url
        ),
    )
    .unwrap();
    let args = format!(
        "--config '{}' --tokenizer builtin --random-seed 42 --ui none",
        config.display()
    );
    let result = h.run_timeout_with_binary(&binary, &args, 300);
    assert_eq!(
        result.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        result.stdout, result.stderr
    );

    let init: Value = serde_json::from_slice(
        &std::fs::read(&init_log).expect("fixture recorded the planner init request"),
    )
    .expect("parse planner init request");
    assert_eq!(init["planner"], "smooth_isotonic", "{init}");
    assert_eq!(
        init["planner_config"],
        serde_json::json!({
            "target": 0.0,
            "replicates": 3,
            "precision": "coarse",
            "warmup_seconds": 0.25,
        }),
        "the SLA knobs must cross the helper wire unchanged: {init}"
    );

    for (iteration, warmup_seconds) in [(0_u32, 60.0), (1, 15.0), (2, 15.0)] {
        let summary = read_summary(&single_trial_dir(h.artifact_path(), iteration));
        let phases = summary["input_config"]["phases"]
            .as_array()
            .unwrap_or_else(|| panic!("input phases: {summary}"));
        assert_eq!(phases.len(), 2, "warmup plus profiling: {summary}");
        assert_eq!(phases[0]["name"], "warmup");
        assert_eq!(phases[0]["kind"], "warmup");
        assert_eq!(phases[0]["exclude_from_results"], true);
        assert_eq!(phases[0]["concurrency"], 2);
        assert_eq!(phases[0]["duration"], warmup_seconds);
        assert_eq!(phases[1]["kind"], "profiling");
        assert_eq!(phases[1]["requests"], 300);
        assert_eq!(phases[1]["concurrency"], 2);
    }

    let bytes = std::fs::read(h.artifact_path().join("search_history.json"))
        .expect("read SLA search history");
    let history: Value = serde_json::from_slice(&bytes).expect("parse SLA search history");
    let iterations = history["iterations"]
        .as_array()
        .unwrap_or_else(|| panic!("iterations array: {history}"));
    assert_eq!(iterations.len(), 3, "three replicate proposals: {history}");
    for (index, row) in iterations.iter().enumerate() {
        assert_eq!(row["iteration_idx"], index as u64);
        assert_eq!(
            row["variation_values"]["phases.profiling.concurrency"], 2,
            "candidate replicate row: {row}"
        );
    }
}

/// An agent workload must survive an SLA adaptive search end to end.
///
/// The config gate and the Kubernetes materializer are covered elsewhere; this
/// is the CLI/engine boundary. Before the gate existed, a default
/// `smooth_isotonic` search over an agent config passed `config validate` and
/// then aborted on its very first proposal, because `validate_agent` refuses any
/// warmup-role phase. Warmup injection is skipped for agent runs, so this needs
/// no `slaWarmupSeconds` override and pays no warmup cost.
#[tokio::test]
async fn agent_workload_completes_an_sla_adaptive_search() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let init_log = h.artifact_path().join("planner-init.json");
    let (_fixture, binary) =
        crate::adaptive_fixture::installed_adaptive_fixture_recording_init(&[2, 2], &init_log);
    let tasks = h.artifact_path().join("agent-tasks.jsonl");
    std::fs::write(
        &tasks,
        "{\"task_id\": \"t1\", \"instruction\": \"say hello\"}\n",
    )
    .expect("write agent tasks");
    let config = h.artifact_path().join("agent-adaptive.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  models:\n    strategy: round_robin\n    items:\n      - name: {DEFAULT_MODEL}\n  endpoint:\n    url: {}\n    streaming: true\n  dataset:\n    type: agent_tasks\n    path: {}\n  phases:\n    type: concurrency\n    concurrency: 1\n    duration: 30\n  agent:\n    kind: native\n    preset: echo\n    sampling: {{temperature: 0.0, max_output_tokens: 8}}\n    limits: {{model_calls: 2}}\n    environment: {{kind: none, allow_docker: false}}\n    trajectory: off\n    delegation: null\nsweep:\n  type: adaptive_search\n  planner: smooth_isotonic\n  maxIterations: 2\n  nInitialPoints: 1\n  slaReplicates: 2\n  searchSpace:\n    - {{path: phases.profiling.concurrency, lo: 1, hi: 3, kind: int}}\n  objectives:\n    - {{metric: output_token_throughput, stat: avg, direction: maximize}}\n  slaFilters:\n    - {{metric_tag: time_to_first_token, stat: p95, op: lt, threshold: 60000.0}}\n",
            h.mock.url,
            tasks.display()
        ),
    )
    .expect("write agent adaptive config");
    let args = format!(
        "--config '{}' --tokenizer builtin --random-seed 42 --ui none",
        config.display()
    );
    let result = h.run_timeout_with_binary(&binary, &args, 300);
    assert_eq!(
        result.exit_code, 0,
        "an agent SLA sweep must not abort on its first proposal:\nstdout:\n{}\nstderr:\n{}",
        result.stdout, result.stderr
    );
    assert!(
        !result.stderr.contains("agent phases refuse"),
        "the SLA mutation must not inject an agent-refused phase: {}",
        result.stderr
    );

    // Artifact evidence, not just a clean exit: the planner must have run the
    // canned proposals, and it must have been asked for NO warmup, which is what
    // the agent gate does.
    let init: Value = serde_json::from_slice(
        &std::fs::read(&init_log).expect("fixture recorded the planner init request"),
    )
    .expect("parse planner init request");
    assert_eq!(init["planner"], "smooth_isotonic", "{init}");

    // The artifact is the proof, not the init request: `warmup_seconds` there
    // only echoes the authored knob, so it is null with or without the gate.
    // Read a proposal's emitted phases and assert no warmup phase reached the
    // run.
    let summary = read_summary(&single_trial_dir(result.artifacts.dir.as_path(), 0));
    let phases = summary["input_config"]["phases"]
        .as_array()
        .unwrap_or_else(|| panic!("input phases: {summary}"));
    // Positive shape first: a lone profiling phase at the proposed concurrency
    // keeping the `normal` preset. `!any(warmup)` alone would pass on an empty
    // array, and this also proves the fixture's proposal reached the run rather
    // than only the planner's record of it.
    assert_eq!(phases.len(), 1, "profiling only: {summary}");
    assert_eq!(phases[0]["kind"], "profiling", "{summary}");
    assert_eq!(
        phases[0]["concurrency"], 2,
        "the canned proposal was applied to the run: {summary}"
    );
    assert_eq!(
        phases[0]["requests"], 1000,
        "a single-group agent run keeps the normal preset: {summary}"
    );
    assert!(
        !phases.iter().any(|phase| phase["name"] == "warmup"),
        "the agent gate must keep the warmup phase out of the run: {summary}"
    );

    let history: Value = serde_json::from_slice(
        &std::fs::read(result.artifacts.dir.join("search_history.json"))
            .expect("read agent search history"),
    )
    .expect("parse agent search history");
    let iterations = history["iterations"]
        .as_array()
        .unwrap_or_else(|| panic!("iterations array: {history}"));
    assert_eq!(
        iterations.len(),
        2,
        "both canned proposals must be recorded, not merely a successful exit: {history}"
    );
    let swept: Vec<i64> = iterations
        .iter()
        .map(|iteration| {
            iteration["variation_values"]["phases.profiling.concurrency"]
                .as_i64()
                .expect("swept concurrency")
        })
        .collect();
    assert_eq!(
        swept,
        vec![2, 2],
        "the fixture's proposals drove the sweep: {history}"
    );
}

/// The local adaptive loop must retire the warmup phase the SLA mutation
/// re-injects, on trials after the first. Nothing covered the local call site:
/// the Kubernetes wiring test covers its own path and the shared helper covers
/// the decision, so deleting the `profile.rs` call would have failed no test.
///
/// A real warmup is required here — `slaWarmupSeconds: 0` injects nothing, so
/// there would be no phase to retire and the test would pass vacuously. The
/// 0.25s override is raised by the probe floors, so the run pays a 60s warmup on
/// the first proposal and 15s on repeats; `maxIterations` is 2 because the
/// config validator refuses fewer ("must be between 2 and 200") before the
/// planner is ever constructed.
#[tokio::test]
async fn smooth_isotonic_multi_run_retires_warmup_after_the_first_trial() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let init_log = h.artifact_path().join("planner-init.json");
    let (_fixture, binary) =
        crate::adaptive_fixture::installed_adaptive_fixture_recording_init(&[2], &init_log);
    let config = h.artifact_path().join("adaptive-multirun-warmup.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    url: {}\n    streaming: true\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n      osl: 4\n  phases:\n    type: concurrency\n    concurrency: 1\n    duration: 120\nmultiRun:\n  numRuns: 2\nsweep:\n  type: adaptive_search\n  planner: smooth_isotonic\n  maxIterations: 2\n  nInitialPoints: 1\n  slaReplicates: 1\n  slaPrecision: coarse\n  slaWarmupSeconds: 0.25\n  searchSpace:\n    - {{path: phases.profiling.concurrency, lo: 1, hi: 8, kind: int}}\n  objectives:\n    - {{metric: output_token_throughput, stat: avg, direction: maximize}}\n  slaFilters:\n    - {{metric_tag: time_to_first_token, stat: p95, op: lt, threshold: 200.0}}\n",
            h.mock.url
        ),
    )
    .expect("write multi-run SLA config");
    let args = format!(
        "--config '{}' --tokenizer builtin --random-seed 42 --ui none",
        config.display()
    );
    let result = h.run_timeout_with_binary(&binary, &args, 300);
    assert_eq!(
        result.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        result.stdout, result.stderr
    );

    let phase_names = |run: &str| -> Vec<String> {
        let run_dir = proposal_dir(result.artifacts.dir.as_path(), 0)
            .join("profile_runs")
            .join(run);
        let summary = read_summary(&run_dir);
        summary["input_config"]["phases"]
            .as_array()
            .unwrap_or_else(|| panic!("input phases for {run}: {summary}"))
            .iter()
            .map(|phase| phase["name"].as_str().unwrap_or_default().to_owned())
            .collect()
    };

    assert!(
        phase_names("run_0001").iter().any(|name| name == "warmup"),
        "the first trial keeps the SLA probe warmup: {:?}",
        phase_names("run_0001")
    );
    let later = phase_names("run_0002");
    assert!(
        !later.iter().any(|name| name == "warmup"),
        "a later trial retires the warmup the SLA mutation re-injected: {later:?}"
    );
}

/// Raw export temporarily implies the metric-records JSONL that distribution
/// convergence consumes. The real proposal loop must reject raw=0 before a
/// later cell dispatches, without losing the valid raw=1 cell's artifacts.
#[tokio::test]
async fn adaptive_distribution_raw_proposals_gate_dispatch_and_emit_records() {
    for (suggestions, rejected_iteration) in [(&[1, 0][..], 1u32), (&[0][..], 0u32)] {
        let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
        let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture_with_path(
            suggestions,
            "artifacts.raw",
        );
        let config = _fixture.path().join("raw-convergence.yaml");
        std::fs::write(
            &config,
            format!(
                concat!(
                    "schemaVersion: \"2.0\"\n",
                    "benchmark:\n",
                    "  model: mock-model\n",
                    "  endpoint:\n",
                    "    url: {}\n",
                    "    type: chat\n",
                    "    streaming: true\n",
                    "  tokenizer: {{name: builtin}}\n",
                    "  artifacts:\n",
                    "    records: false\n",
                    "    raw: true\n",
                    "  dataset:\n",
                    "    type: synthetic\n",
                    "    entries: 4\n",
                    "    prompts: {{isl: 8, osl: 4}}\n",
                    "  phases:\n",
                    "    type: concurrency\n",
                    "    concurrency: 1\n",
                    "    requests: 4\n",
                    "multiRun:\n",
                    "  numRuns: 2\n",
                    "  convergence:\n",
                    "    metric: request_latency\n",
                    "    mode: distribution\n",
                    "sweep:\n",
                    "  type: adaptive_search\n",
                    "  planner: optuna\n",
                    "  maxIterations: 2\n",
                    "  nInitialPoints: 1\n",
                    "  searchSpace:\n",
                    "    - path: artifacts.raw\n",
                    "      lo: 0\n",
                    "      hi: 1\n",
                    "      kind: int\n",
                    "  objectives:\n",
                    "    - metric: output_token_throughput\n",
                    "      direction: maximize\n",
                ),
                h.mock.url
            ),
        )
        .expect("write raw convergence config");
        let args = format!(
            "--config '{}' --extra-inputs ignore_eos:true --ui none \
             --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry \
             --random-seed 42",
            config.display()
        );
        let result = h.run_timeout_with_binary(&binary, &args, 300);
        assert_eq!(
            result.exit_code, 1,
            "raw=0 must reject search iteration {rejected_iteration}: stdout={} stderr={}",
            result.stdout, result.stderr
        );
        let output = format!("{}{}", result.stdout, result.stderr);
        assert!(
            output.contains(&format!(
                "search iteration {rejected_iteration} has export level 'summary'"
            )),
            "missing labelled rejection: {output}"
        );

        for completed_iteration in 0..rejected_iteration {
            for run in [1u32, 2] {
                let run_dir = proposal_dir(h.artifact_path(), completed_iteration)
                    .join("profile_runs")
                    .join(format!("run_{run:04}"));
                assert!(
                    run_dir.join("aiperf-v2.json").is_file(),
                    "valid raw iteration {completed_iteration} run {run} did not dispatch"
                );
                assert!(
                    run_dir.join("profile_export_raw.jsonl").is_file(),
                    "raw payload artifact missing under {}",
                    run_dir.display()
                );
                let records = std::fs::read_to_string(run_dir.join("profile_export.jsonl"))
                    .expect("read raw-implied metric records");
                assert!(
                    records.lines().any(|line| !line.trim().is_empty()),
                    "raw-implied records JSONL is empty under {}",
                    run_dir.display()
                );
            }
        }
        let rejected_run = proposal_dir(h.artifact_path(), rejected_iteration)
            .join("profile_runs/run_0001/aiperf-v2.json");
        assert!(
            !rejected_run.exists(),
            "summary proposal iteration {rejected_iteration} dispatched a native trial: {}",
            rejected_run.display()
        );
    }
}

// ---------------------------------------------------------------------------
// Oracle layout, identity and continuation controls (distributed topology).
// ---------------------------------------------------------------------------

/// The cell arguments with a single trial per proposal and no convergence
/// (convergence needs at least two runs).
fn single_trial_adaptive_args(mock_url: &str) -> String {
    adaptive_cell_args(mock_url, false)
        .replace(" --num-profile-runs 3", " --num-profile-runs 1")
        .replace(
            " --convergence-metric request_latency --convergence-mode cv --convergence-threshold 0.9",
            "",
        )
}

/// Python `str(uuid.uuid4())`.
fn is_uuid4(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 36
        && bytes.iter().enumerate().all(|(index, byte)| {
            if [8, 13, 18, 23].contains(&index) {
                *byte == b'-'
            } else {
                matches!(byte, b'0'..=b'9' | b'a'..=b'f')
            }
        })
        && bytes[14] == b'4'
        && matches!(bytes[19], b'8' | b'9' | b'a' | b'b')
}

/// Python `uuid.uuid4().hex`.
fn is_full_benchmark_id(text: &str) -> bool {
    text.len() == 32
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// The per-trial summary of one proposal, located under either layout (the
/// current `adaptive_search/trial_NNNNNNNN` or the oracle `search_iter_NNNN`)
/// so a metadata control fails on the metadata, not on the directory name.
fn iteration_summary(root: &Path, iteration: u32) -> (PathBuf, Value) {
    fn walk(directory: &Path, files: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(directory).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, files);
            } else if path
                .file_name()
                .is_some_and(|name| name == "profile_export_aiperf.json")
            {
                files.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(root, &mut files);
    files.sort();
    let markers = [
        format!("trial_{iteration:08}"),
        format!("search_iter_{iteration:04}"),
    ];
    let path = files
        .into_iter()
        .find(|path| {
            let text = path.to_string_lossy();
            !text.contains("/aggregate")
                && markers.iter().any(|marker| text.contains(marker.as_str()))
        })
        .unwrap_or_else(|| panic!("no per-trial summary for iteration {iteration}"));
    let document = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    (path, document)
}

/// Oracle `_resolve_artifact_dir`: every adaptive proposal lands under
/// `<base>/search_iter_NNNN/profile_runs/run_NNNN/`, never under a
/// proposal-numbered `adaptive_search/trial_NNNNNNNN` tree.
#[tokio::test]
async fn adaptive_cells_land_under_the_oracle_search_iter_directories() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3, 5]);
    let r = h.run_timeout_with_binary(&binary, &adaptive_cell_args(&h.mock.url, false), 300);
    assert_eq!(
        r.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    for iteration in 0..2u32 {
        for run in 1..=2u32 {
            let summary = h
                .artifact_path()
                .join(format!(
                    "search_iter_{iteration:04}/profile_runs/run_{run:04}"
                ))
                .join("profile_export_aiperf.json");
            assert!(summary.is_file(), "missing {}", summary.display());
        }
        assert!(
            !h.artifact_path()
                .join(format!("adaptive_search/trial_{iteration:08}"))
                .exists(),
            "proposal {iteration} must not use the adaptive_search/trial_* tree"
        );
    }
}

/// The single-trial cell uses the same oracle layout and carries the same
/// variation identity as a multi-trial one (the oracle always stamps the
/// variation; it never switches to a bare iteration-numbered trial).
#[tokio::test]
async fn single_trial_adaptive_proposals_use_the_oracle_layout_and_stamp_variation_metadata() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3, 5]);
    let r = h.run_timeout_with_binary(&binary, &single_trial_adaptive_args(&h.mock.url), 300);
    assert_eq!(
        r.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );

    for (iteration, concurrency) in [(0u32, 3u64), (1, 5)] {
        let (path, summary) = iteration_summary(h.artifact_path(), iteration);
        let run_info = &summary["run_info"];
        assert_eq!(
            run_info["variation_label"],
            format!("search_iter_{iteration:04}"),
            "{}",
            path.display()
        );
        assert_eq!(
            run_info["variation_index"].as_u64(),
            Some(u64::from(iteration))
        );
        assert_eq!(
            run_info["variation_values"]["phases.profiling.concurrency"].as_u64(),
            Some(concurrency)
        );
        assert_eq!(
            run_info["trial"].as_u64(),
            Some(0),
            "trial is the in-variation index, not the proposal number"
        );
        let oracle_layout = h
            .artifact_path()
            .join(format!("search_iter_{iteration:04}/profile_runs/run_0001"))
            .join("profile_export_aiperf.json");
        assert!(
            oracle_layout.is_file(),
            "missing {}",
            oracle_layout.display()
        );
    }
}

/// Oracle `BenchmarkPlan.sweep_id` is a fresh uuid4 per plan, shared by every
/// run of that plan. Adaptive runs stamp none today.
#[tokio::test]
async fn adaptive_trials_share_one_fresh_uuid_sweep_id() {
    let mut sweep_ids = Vec::new();
    for _ in 0..2 {
        let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
        let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3, 5]);
        let r = h.run_timeout_with_binary(&binary, &single_trial_adaptive_args(&h.mock.url), 300);
        assert_eq!(
            r.exit_code, 0,
            "stdout:\n{}\nstderr:\n{}",
            r.stdout, r.stderr
        );
        let ids = (0..2u32)
            .map(|iteration| {
                iteration_summary(h.artifact_path(), iteration).1["run_info"]["sweep_id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned()
            })
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(ids.len(), 1, "one plan, one sweep_id: {ids:?}");
        let sweep_id = ids.into_iter().next().unwrap();
        assert!(
            is_uuid4(&sweep_id),
            "sweep_id must be a uuid4: {sweep_id:?}"
        );
        sweep_ids.push(sweep_id);
    }
    assert_ne!(
        sweep_ids[0], sweep_ids[1],
        "each invocation mints a fresh id"
    );
}

/// Oracle `LocalSubprocessExecutor.derive_id` is `uuid4().hex` per run: the
/// full 32 hex characters, distinct for every trial.
#[tokio::test]
async fn adaptive_trials_carry_full_distinct_benchmark_ids() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3, 5]);
    let r = h.run_timeout_with_binary(&binary, &single_trial_adaptive_args(&h.mock.url), 300);
    assert_eq!(
        r.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    let ids = (0..2u32)
        .map(|iteration| {
            let summary = iteration_summary(h.artifact_path(), iteration).1;
            assert_eq!(summary["benchmark_id"], summary["run_info"]["benchmark_id"]);
            summary["run_info"]["benchmark_id"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        })
        .collect::<Vec<_>>();
    for id in &ids {
        assert!(is_full_benchmark_id(id), "full 32-hex benchmark_id: {id:?}");
    }
    assert_ne!(ids[0], ids[1], "every trial has its own benchmark_id");
}

/// Oracle `LocalSubprocessExecutor._execute_sync` turns any per-run exception
/// into a failed `RunResult`; the cell reports it, the planner is told, and the
/// search proposes the next point. A trial whose artifact directory cannot be
/// created is such a per-run failure. Today the native loop propagates it,
/// stops after the terminal tell and never runs the next proposal.
///
/// Which infrastructure errors stay fatal (credentials, unsafe paths) is a
/// product decision; this control pins only the per-trial filesystem case the
/// oracle continues past. The blockers cover both layouts: a file where the
/// first proposal's directory belongs.
#[tokio::test]
async fn adaptive_per_trial_infrastructure_failure_continues_to_the_next_proposal() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3, 5]);
    std::fs::create_dir_all(h.artifact_path().join("adaptive_search")).unwrap();
    std::fs::write(
        h.artifact_path().join("adaptive_search/trial_00000000"),
        b"blocker",
    )
    .unwrap();
    std::fs::write(h.artifact_path().join("search_iter_0000"), b"blocker").unwrap();

    let r = h.run_timeout_with_binary(&binary, &single_trial_adaptive_args(&h.mock.url), 300);

    let records = journal_records(h.artifact_path());
    let outcomes: Vec<&str> = records
        .iter()
        .filter(|record| record["event"]["event"] == "outcome_recorded")
        .map(|record| record["event"]["state"].as_str().unwrap())
        .collect();
    assert_eq!(
        outcomes,
        ["failed", "complete"],
        "the failed first proposal must not end the search\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    let (path, _) = iteration_summary(h.artifact_path(), 1);
    assert!(path.is_file());
}
