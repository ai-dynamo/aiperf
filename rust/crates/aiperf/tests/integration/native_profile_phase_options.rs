// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase and warmup CLI flags must lower into the closed native run.
//! Cancellation defaults are consumed across the native CLI/engine boundary.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::{Value, json};

fn run_profile(artifact_dir: &Path, extra: &[&str]) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .env_remove("AIPERF_DISABLE_FLATGRAPH")
    .args([
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--output-artifact-dir",
        artifact_dir.to_str().expect("UTF-8 artifact path"),
    ])
    .args(extra)
    .output()
    .expect("spawn native profile")
}

fn resolved_inputs(artifact_dir: &Path) -> Vec<Value> {
    let mut inputs = Vec::new();
    fn walk(path: &Path, inputs: &mut Vec<Value>) {
        let Ok(entries) = fs::read_dir(path) else {
            return;
        };
        for entry in entries.filter_map(Result::ok) {
            if entry.path().is_dir() {
                walk(&entry.path(), inputs);
            } else if let Ok(bytes) = fs::read(entry.path())
                && let Ok(document) = serde_json::from_slice::<Value>(&bytes)
                && let Some(input) = document.get("input_config")
            {
                inputs.push(input.clone());
            }
        }
    }
    walk(artifact_dir, &mut inputs);
    inputs
}

fn one_input(artifact_dir: &Path) -> Value {
    let mut inputs = resolved_inputs(artifact_dir);
    assert!(!inputs.is_empty(), "expected one native run");
    inputs.pop().unwrap()
}

fn assert_user_centric_arrival_enum_accepted(pattern: &str) {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--user-centric-rate",
            "5",
            "--num-users",
            "2",
            "--session-turns-mean",
            "3",
            "--session-turns-stddev",
            "0",
            "--request-count",
            "6",
            "--arrival-pattern",
            pattern,
        ],
    );
    assert!(
        output.status.success(),
        "user-centric pattern {pattern}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        one_input(artifacts.path())["phases"][0]["type"],
        "user_centric"
    );
}

#[test]
fn arrival_enum_user_centric_accepts_concurrency_burst() {
    assert_user_centric_arrival_enum_accepted("concurrency_burst");
}

#[test]
fn arrival_enum_user_centric_accepts_hyphenated_concurrency_burst() {
    assert_user_centric_arrival_enum_accepted("concurrency-burst");
}

#[test]
fn arrival_enum_user_centric_accepts_case_variant() {
    assert_user_centric_arrival_enum_accepted("Constant");
}

fn raw_records(path: &Path) -> Vec<Value> {
    let mut records = Vec::new();
    for entry in fs::read_dir(path).unwrap().map(Result::unwrap) {
        let path = entry.path();
        if path.is_dir() {
            records.extend(raw_records(&path));
        } else if path
            .extension()
            .is_some_and(|extension| extension == "jsonl")
        {
            for line in fs::read_to_string(path).unwrap().lines() {
                let row: Value = serde_json::from_str(line).unwrap();
                if row["metadata"]["phase_name"].is_string() && row["metrics"].is_object() {
                    records.push(row);
                }
            }
        }
    }
    records
}

fn cancellation_phase_records(phases: &str) -> Vec<Value> {
    cancellation_phase_records_with_dataset(phases, "{prompts: {isl: 8, osl: 4}}")
}

fn cancellation_phase_records_with_dataset(phases: &str, dataset: &str) -> Vec<Value> {
    let fixture = tempfile::tempdir().unwrap();
    let config = fixture.path().join("profile.yaml");
    fs::write(
        &config,
        format!(
            concat!(
                "schemaVersion: \"2.0\"\n",
                "randomSeed: 42\n",
                "benchmark:\n",
                "  model: mock-model\n",
                "  endpoint: {{url: http://localhost:8000, type: chat, streaming: true}}\n",
                "  tokenizer: {{name: builtin}}\n",
                "  dataset: {}\n",
                "  phases:\n{}",
            ),
            dataset, phases
        ),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--workers-max",
            "1",
            "--dry-run-ttft-ms",
            "1000",
            "--dry-run-itl-ms",
            "0",
            "--export-level",
            "raw",
        ],
    );
    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    raw_records(artifacts.path())
}

#[test]
fn graph_profiling_inherits_cancellation_and_preserves_overrides_and_warmup() {
    assert_graph_cancellation_policies(
        "{type: file, format: dag_jsonl, records: [{session_id: root, turns: [{messages: [{role: user, content: cancel me}], max_tokens: 4}]}]}",
    );
}

#[test]
fn general_graph_profiling_inherits_cancellation_and_preserves_overrides_and_warmup() {
    assert_graph_cancellation_policies(
        "{type: file, format: dag_jsonl, records: [{session_id: root, turns: [{messages: [{role: user, content: cancel me}], max_tokens: 4}, {messages: [{role: user, content: continue}], max_tokens: 4}]}]}",
    );
}

#[test]
fn named_graph_warmup_cancellation_is_disabled_independently() {
    let records = cancellation_phase_records_with_dataset(
        concat!(
            "    - {name: named-primer, kind: warmup, type: concurrency, concurrency: 1, requests: 2, cancellation: {rate: 100, delay: 0.125}}\n",
            "    - {name: profiling-control, kind: profiling, type: concurrency, concurrency: 1, requests: 2, cancellation: {rate: 0, delay: 0.5}}\n",
        ),
        "{type: file, format: dag_jsonl, records: [{session_id: root, turns: [{messages: [{role: user, content: warm me}], max_tokens: 4}, {messages: [{role: user, content: continue}], max_tokens: 4}]}]}",
    );
    for phase in ["named-primer", "profiling-control"] {
        let rows: Vec<_> = records
            .iter()
            .filter(|row| row["metadata"]["phase_name"] == phase)
            .collect();
        assert_eq!(rows.len(), 2, "{phase}: {records:?}");
        for row in rows {
            assert_eq!(row["metadata"]["was_cancelled"], false, "{phase}: {row}");
            assert!(row["error"].is_null(), "{phase}: {row}");
        }
    }
}

fn assert_graph_cancellation_policies(dataset: &str) {
    let records = cancellation_phase_records_with_dataset(
        concat!(
            "    - {name: warm, kind: warmup, type: concurrency, concurrency: 1, requests: 2, cancellation: {rate: 100, delay: 0.125}}\n",
            "    - {name: before-author, kind: profiling, type: concurrency, concurrency: 1, requests: 4}\n",
            "    - {name: author, kind: profiling, type: concurrency, concurrency: 1, requests: 4, cancellation: {rate: 100, delay: 0.25}}\n",
            "    - {name: explicit-disabled, kind: profiling, type: concurrency, concurrency: 1, requests: 2, cancellation: {rate: 0, delay: 0.5}}\n",
            "    - {name: explicit-enabled, kind: profiling, type: concurrency, concurrency: 1, requests: 2, cancellation: {rate: 100, delay: 0.5}}\n",
            "    - {name: later-warm, kind: warmup, type: concurrency, concurrency: 1, requests: 2}\n",
            "    - {name: after-override, kind: profiling, type: concurrency, concurrency: 1, requests: 4}\n",
        ),
        dataset,
    );
    for (phase, expected, cancelled, delay_ns) in [
        ("author", 4, true, 250_000_000),
        ("before-author", 4, true, 250_000_000),
        ("warm", 2, false, 0),
        ("explicit-disabled", 2, false, 0),
        ("explicit-enabled", 2, true, 500_000_000),
        ("later-warm", 2, false, 0),
        ("after-override", 4, true, 250_000_000),
    ] {
        let rows: Vec<_> = records
            .iter()
            .filter(|row| row["metadata"]["phase_name"] == phase)
            .collect();
        assert_eq!(rows.len(), expected, "{phase}: {records:?}");
        for row in rows {
            assert_eq!(
                row["metadata"]["was_cancelled"], cancelled,
                "{phase}: {row}"
            );
            if cancelled {
                assert_eq!(row["error"]["code"], 499, "{row}");
                let start = row["metadata"]["request_start_monotonic_ns"]
                    .as_i64()
                    .unwrap();
                let end = row["metadata"]["cancellation_time_monotonic_ns"]
                    .as_i64()
                    .unwrap();
                assert_eq!(end - start, delay_ns, "{row}");
            } else {
                assert!(row["error"].is_null(), "{phase}: {row}");
            }
        }
    }
}

#[test]
fn profiling_without_cancellation_inherits_first_authored_policy() {
    let records = cancellation_phase_records(concat!(
        "    - {name: P1, kind: profiling, type: concurrency, concurrency: 1, requests: 32, cancellation: {rate: 50, delay: 0.25}}\n",
        "    - {name: P2, kind: profiling, type: concurrency, concurrency: 1, requests: 32}\n",
    ));
    for phase in ["P1", "P2"] {
        let rows: Vec<_> = records
            .iter()
            .filter(|row| row["metadata"]["phase_name"] == phase)
            .collect();
        assert_eq!(rows.len(), 32, "{phase}: {records:?}");
        let cancelled = rows
            .iter()
            .filter(|row| row["metadata"]["was_cancelled"] == true)
            .count();
        assert!(
            cancelled > 0 && cancelled < rows.len(),
            "{phase} must sample the 50% cancellation policy: {cancelled}/{}",
            rows.len()
        );
        for row in rows {
            if row["metadata"]["was_cancelled"] == true {
                assert_eq!(row["error"]["code"], 499);
                let sent = row["metadata"]["request_start_monotonic_ns"]
                    .as_i64()
                    .unwrap();
                let cancelled = row["metadata"]["cancellation_time_monotonic_ns"]
                    .as_i64()
                    .unwrap();
                assert_eq!(cancelled - sent, 250_000_000, "{row}");
            }
        }
    }
}

#[test]
fn profiling_cancellation_override_and_named_warmup_keep_their_policies() {
    let records = cancellation_phase_records(concat!(
        "    - {name: warm, kind: warmup, type: concurrency, concurrency: 1, requests: 4, cancellation: {rate: 100, delay: 0.125}}\n",
        "    - {name: before-author, kind: profiling, type: concurrency, concurrency: 1, requests: 32}\n",
        "    - {name: author, kind: profiling, type: concurrency, concurrency: 1, requests: 32, cancellation: {rate: 50, delay: 0.25}}\n",
        "    - {name: explicit, kind: profiling, type: concurrency, concurrency: 1, requests: 4, cancellation: {rate: 100, delay: 0.5}}\n",
        "    - {name: later-warm, kind: warmup, type: concurrency, concurrency: 1, requests: 4}\n",
        "    - {name: after-override, kind: profiling, type: concurrency, concurrency: 1, requests: 32}\n",
    ));
    for phase in ["warm", "later-warm"] {
        let rows: Vec<_> = records
            .iter()
            .filter(|row| row["metadata"]["phase_name"] == phase)
            .collect();
        assert_eq!(rows.len(), 4, "{phase}");
        assert!(
            rows.iter()
                .all(|row| row["metadata"]["was_cancelled"] == false),
            "{phase}: {rows:?}"
        );
    }
    for phase in ["before-author", "author", "after-override"] {
        let rows: Vec<_> = records
            .iter()
            .filter(|row| row["metadata"]["phase_name"] == phase)
            .collect();
        assert_eq!(rows.len(), 32, "{phase}");
        let cancelled = rows
            .iter()
            .filter(|row| row["metadata"]["was_cancelled"] == true)
            .count();
        assert!(cancelled > 0 && cancelled < 32, "{phase}: {cancelled}/32");
        for row in rows
            .into_iter()
            .filter(|row| row["metadata"]["was_cancelled"] == true)
        {
            assert_eq!(row["error"]["code"], 499);
            assert_eq!(
                row["metadata"]["cancellation_time_monotonic_ns"]
                    .as_i64()
                    .unwrap()
                    - row["metadata"]["request_start_monotonic_ns"]
                        .as_i64()
                        .unwrap(),
                250_000_000,
                "{row}"
            );
        }
    }
    let rows: Vec<_> = records
        .iter()
        .filter(|row| row["metadata"]["phase_name"] == "explicit")
        .collect();
    assert_eq!(rows.len(), 4);
    for row in rows {
        assert_eq!(row["metadata"]["was_cancelled"], true);
        assert_eq!(row["error"]["code"], 499);
        assert_eq!(
            row["metadata"]["cancellation_time_monotonic_ns"]
                .as_i64()
                .unwrap()
                - row["metadata"]["request_start_monotonic_ns"]
                    .as_i64()
                    .unwrap(),
            500_000_000,
            "{row}"
        );
    }
}

#[test]
fn profiling_and_warmup_fields_survive_native_preparation() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--streaming",
            "--request-count",
            "12",
            "--benchmark-duration",
            "9",
            "--benchmark-grace-period",
            "4",
            "--concurrency",
            "6",
            "--prefill-concurrency",
            "3",
            "--concurrency-ramp-duration",
            "1.5",
            "--prefill-concurrency-ramp-duration",
            "2.5",
            "--failed-request-threshold",
            "0.2",
            "--warmup-request-count",
            "5",
            "--warmup-duration",
            "3",
            "--num-warmup-sessions",
            "2",
            "--warmup-concurrency",
            "4",
            "--warmup-prefill-concurrency",
            "2",
            "--warmup-grace-period",
            "1",
            "--warmup-concurrency-ramp-duration",
            "0.5",
            "--trajectory-start-min-ratio",
            "0.1",
            "--trajectory-start-max-ratio",
            "0.9",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let input = one_input(artifacts.path());
    assert_eq!(input["trajectory_start_min_ratio"], 0.1);
    assert_eq!(input["trajectory_start_max_ratio"], 0.9);
    assert_eq!(
        input["phases"],
        json!([
            {
                "name":"warmup", "kind":"warmup", "exclude_from_results":true,
                "requests":5, "sessions":2, "duration":3.0, "prefill_concurrency":2,
                "grace_period":1.0,
                "concurrency_ramp":{"duration":0.5,"strategy":"linear"},
                "prefill_ramp":{"duration":2.5,"strategy":"linear"},
                "type":"concurrency", "concurrency":4
            },
            {
                "name":"profiling", "kind":"profiling",
                "requests":12, "duration":9.0, "prefill_concurrency":3,
                "grace_period":4.0,
                "concurrency_ramp":{"duration":1.5,"strategy":"linear"},
                "prefill_ramp":{"duration":2.5,"strategy":"linear"},
                "failed_request_threshold":0.2,
                "type":"concurrency", "concurrency":6
            }
        ])
    );
}

#[test]
fn warmup_rate_ramp_inherits_scalar_profiling_rate() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--warmup-request-count",
            "3",
            "--request-rate",
            "10",
            "--request-count",
            "10",
            "--warmup-request-rate-ramp-duration",
            "5",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let phases = one_input(artifacts.path())["phases"].clone();
    assert_eq!(phases.as_array().unwrap().len(), 2);
    assert_eq!(phases[0]["kind"], "warmup");
    assert_eq!(phases[0]["type"], "poisson");
    assert_eq!(phases[0]["rate"], 10.0);
    assert_eq!(phases[0]["requests"], 3);
    assert_eq!(
        phases[0]["rate_ramp"],
        json!({"duration": 5.0, "strategy": "linear"})
    );
    assert_eq!(phases[1]["rate"], 10.0);
    assert_eq!(phases[1]["requests"], 10);
    assert!(phases[1]["rate_ramp"].is_null());
}

#[test]
fn warmup_rate_ramp_keeps_explicit_rate_precedence() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--warmup-request-count",
            "3",
            "--warmup-request-rate",
            "4",
            "--request-rate",
            "10",
            "--request-count",
            "10",
            "--warmup-request-rate-ramp-duration",
            "5",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let phases = one_input(artifacts.path())["phases"].clone();
    assert_eq!(phases[0]["rate"], 4.0);
    assert_eq!(phases[0]["rate_ramp"]["duration"], 5.0);
    assert_eq!(phases[1]["rate"], 10.0);
}

#[test]
fn warmup_rate_ramp_inherits_profiling_ramp_without_override() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--warmup-request-count",
            "3",
            "--request-rate",
            "10",
            "--request-count",
            "10",
            "--request-rate-ramp-duration",
            "5",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let phases = one_input(artifacts.path())["phases"].clone();
    assert_eq!(phases[0]["rate"], 10.0);
    assert_eq!(phases[0]["rate_ramp"]["duration"], 5.0);
    assert_eq!(phases[1]["rate_ramp"]["duration"], 5.0);
}

#[test]
fn warmup_rate_ramp_rejects_missing_rate_and_orphan_options() {
    for extra in [
        vec![
            "--warmup-request-count",
            "3",
            "--request-count",
            "10",
            "--warmup-request-rate-ramp-duration",
            "5",
        ],
        vec![
            "--request-rate",
            "10",
            "--request-count",
            "10",
            "--warmup-request-rate-ramp-duration",
            "5",
        ],
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(artifacts.path(), &extra);
        assert!(!output.status.success(), "unexpected success for {extra:?}");
        assert!(resolved_inputs(artifacts.path()).is_empty());
    }
}

#[test]
fn warmup_rate_ramp_does_not_reshape_configured_concurrency_warmup() {
    let fixture = tempfile::tempdir().unwrap();
    let config = fixture.path().join("profile.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint: {url: http://localhost:8000, type: chat, streaming: true}\n",
            "  tokenizer: {name: builtin}\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases:\n",
            "    - {name: warm, kind: warmup, type: concurrency, concurrency: 1, requests: 2}\n",
            "    - {name: measure, kind: profiling, type: concurrency, concurrency: 1, requests: 2}\n",
        ),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--warmup-request-count",
            "3",
            "--request-rate",
            "10",
            "--request-count",
            "10",
            "--warmup-request-rate-ramp-duration",
            "5",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("warmup-request-rate-ramp-duration"));
    assert!(resolved_inputs(artifacts.path()).is_empty());
}

#[test]
fn warmup_rate_ramp_configured_equivalent_survives_preparation() {
    let fixture = tempfile::tempdir().unwrap();
    let config = fixture.path().join("profile.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint: {url: http://localhost:8000, type: chat, streaming: true}\n",
            "  tokenizer: {name: builtin}\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases:\n",
            "    - {name: warm, kind: warmup, type: poisson, rate: 10, requests: 3, rateRamp: 5, excludeFromResults: true}\n",
            "    - {name: measure, kind: profiling, type: poisson, rate: 10, requests: 10}\n",
        ),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let phases = one_input(artifacts.path())["phases"].clone();
    assert_eq!(phases[0]["rate"], 10.0);
    assert_eq!(phases[0]["rate_ramp"]["duration"], 5.0);
    assert_eq!(phases[0]["requests"], 3);
    assert_eq!(phases[1]["requests"], 10);
}

#[test]
fn request_rate_series_is_loaded_and_rate_controls_validate() {
    let fixture = tempfile::tempdir().unwrap();
    let series = fixture.path().join("series.json");
    fs::write(&series, r#"[{"time_s":0,"qps":2},{"time_s":5,"qps":7}]"#).unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-rate-series",
            series.to_str().unwrap(),
            "--request-rate-ramp-duration",
            "2",
            "--request-count",
            "2",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let phase = one_input(artifacts.path())["phases"][0].clone();
    assert_eq!(phase["type"], "constant");
    assert_eq!(phase["rate"], 2.0);
    assert_eq!(
        phase["rate_series"]["points"][1],
        json!({"time_s":5.0,"qps":7.0})
    );
    assert_eq!(
        phase["rate_ramp"],
        json!({"duration":2.0,"strategy":"linear"})
    );

    for extra in [
        vec![
            "--request-rate",
            "1",
            "--arrival-pattern",
            "poisson",
            "--arrival-smoothness",
            "2",
        ],
        vec!["--request-rate-ramp-duration", "1"],
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(artifacts.path(), &extra);
        assert!(!output.status.success(), "unexpected success for {extra:?}");
    }

    // `--request-cancellation-rate 0` is the documented lower bound
    // (`docs/cli-options.md`: "Percentage (0-100) of requests to cancel for
    // testing cancellation handling") and Config-v2's `CancellationConfig.rate`
    // declares `minimum: 0.0`, so the flag must resolve rather than be refused.
    // Assert the resolved policy keeps the zero instead of silently dropping
    // it — a compile that accepted the flag and discarded the value would
    // still produce a successful dry run.
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &["--request-count", "2", "--request-cancellation-rate", "0"],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        one_input(artifacts.path())["phases"][0]["cancellation"],
        json!({"rate": 0.0, "delay": 0.0})
    );

    for (name, document, point, rule) in [
        (
            "negative-time",
            r#"[{"time_s":-1,"qps":2},{"time_s":5,"qps":7}]"#,
            "point 0",
            "time_s must be non-negative",
        ),
        (
            "zero-qps",
            r#"[{"time_s":0,"qps":2},{"time_s":5,"qps":0}]"#,
            "point 1",
            "qps must be greater than 0",
        ),
        (
            "negative-qps",
            r#"[{"time_s":0,"qps":2},{"time_s":5,"qps":-3}]"#,
            "point 1",
            "qps must be greater than 0",
        ),
    ] {
        let invalid = fixture.path().join(format!("invalid-{name}.json"));
        fs::write(&invalid, document).unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &["--request-rate-series", invalid.to_str().unwrap()],
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success(),
            "{name} unexpectedly succeeded:\nstdout:\n{}\nstderr:\n{stderr}",
            String::from_utf8_lossy(&output.stdout),
        );
        for expected in ["request-rate series", point, rule] {
            assert!(
                stderr.contains(expected),
                "{name} stderr must contain {expected:?}:\n{stderr}"
            );
        }
    }
}

/// The two-token form
/// `--goodput a:1 b:2` is refused on BOTH engines — the oracle with
/// "Unused Tokens" (exit 1, locked-runner witness), the native with the
/// Single-occurrence refusal (usage class exit 2). The
/// accepted form is the single space-separated token, pinned by the
/// sibling `goodput_accepts_one_quoted_space_separated_mapping` (which
/// also carries this test's original SLO-projection assertion).
#[test]
fn goodput_two_token_form_is_refused_like_the_oracle() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-count",
            "2",
            "--concurrency",
            "1",
            "--goodput",
            "request_latency:100",
            "time_to_first_token:50",
        ],
    );
    assert_eq!(
        output.status.code(),
        Some(2),
        "two tokens after one --goodput must refuse (usage class):\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("single occurrence"),
        "the refusal names the single-occurrence contract:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn goodput_accepts_one_quoted_space_separated_mapping() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-count",
            "2",
            "--goodput",
            "request_latency:100 time_to_first_token:50",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        one_input(artifacts.path())["metrics"]["slos"],
        json!({"request_latency":100.0,"time_to_first_token":50.0})
    );
}

#[test]
fn fixed_schedule_offset_dependencies_fail_before_execution() {
    for extra in [
        vec![
            "--fixed-schedule",
            "--fixed-schedule-auto-offset",
            "true",
            "--fixed-schedule-start-offset",
            "10",
        ],
        vec![
            "--fixed-schedule",
            "--fixed-schedule-start-offset",
            "20",
            "--fixed-schedule-end-offset",
            "10",
        ],
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(artifacts.path(), &extra);
        assert!(!output.status.success(), "unexpected success for {extra:?}");
    }
}

#[test]
fn configured_warmup_is_not_reshaped_by_profiling_flags() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("profile.yaml");
    fs::write(&config, concat!(
        "schemaVersion: \"2.0\"\n",
        "benchmark:\n",
        "  model: mock-model\n",
        "  endpoint: {url: http://localhost:8000, type: chat, streaming: true}\n",
        "  tokenizer: {name: builtin}\n",
        "  dataset: {prompts: {isl: 8, osl: 4}}\n",
        "  phases:\n",
        "    - {name: warm, kind: warmup, type: constant, rate: 2, requests: 2, exclude_from_results: true}\n",
        "    - {name: measure, kind: profiling, type: concurrency, concurrency: 1, requests: 2}\n",
    )).unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().unwrap(),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--request-rate",
        "9",
        "--warmup-request-count",
        "4",
        "--warmup-duration",
        "3",
        "--output-artifact-dir",
        artifacts.path().to_str().unwrap(),
    ])
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let phases = one_input(artifacts.path())["phases"].clone();
    assert_eq!(phases[0]["type"], "constant");
    assert_eq!(phases[0]["rate"], 2.0);
    assert_eq!(phases[0]["requests"], 4);
    assert_eq!(phases[0]["duration"], 3.0);
    assert_eq!(phases[1]["type"], "poisson");
    assert_eq!(phases[1]["rate"], 9.0);
}

#[test]
fn warmup_does_not_inherit_a_profiling_concurrency_list() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--concurrency",
            "2,8",
            "--request-count",
            "2",
            "--warmup-request-count",
            "1",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let inputs = resolved_inputs(artifacts.path());
    assert!(!inputs.is_empty());
    for input in inputs {
        assert_eq!(input["phases"][0]["kind"], "warmup");
        assert_eq!(input["phases"][0]["concurrency"], 1);
    }
}

#[test]
fn warmup_arrival_pattern_requires_effective_rate_scheduling() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--warmup-request-count",
            "1",
            "--warmup-arrival-pattern",
            "gamma",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("warmup-arrival-pattern"));
}

#[test]
fn rate_warmup_inherits_only_a_scalar_profiling_concurrency_cap() {
    for (concurrency, expected) in [("6", Some(6_u64)), ("2,8", None)] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &[
                "--concurrency",
                concurrency,
                "--request-rate",
                "3",
                "--warmup-request-count",
                "1",
            ],
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        for input in resolved_inputs(artifacts.path()) {
            assert_eq!(input["phases"][0]["type"], "poisson");
            assert_eq!(input["phases"][0]["concurrency"].as_u64(), expected);
        }
    }
}

#[test]
fn configured_warmup_rate_overrides_preserve_unrelated_fields() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("profile.yaml");
    fs::write(&config, concat!(
        "schemaVersion: \"2.0\"\n",
        "benchmark:\n",
        "  model: mock-model\n",
        "  endpoint: {url: http://localhost:8000, type: chat, streaming: true}\n",
        "  tokenizer: {name: builtin}\n",
        "  dataset: {prompts: {isl: 8, osl: 4}}\n",
        "  phases:\n",
        "    - {name: warm, kind: warmup, type: gamma, rate: 2, concurrency: 7, smoothness: 0.4, requests: 2, exclude_from_results: true}\n",
        "    - {name: measure, kind: profiling, type: concurrency, concurrency: 1, requests: 2}\n",
    )).unwrap();
    // Configured warmup overrides merge fields before strict phase validation:
    // gamma preserves shape; other discriminators cannot own smoothness.
    for (rate, profiling_smoothness) in [
        (None, false),
        (Some("9"), false),
        (None, true),
        (Some("9"), true),
    ] {
        for pattern in [
            None,
            Some("gamma"),
            Some("poisson"),
            Some("constant"),
            Some("concurrency_burst"),
        ] {
            let artifacts = tempfile::tempdir().unwrap();
            let mut command = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )));
            command.args([
                "profile",
                "--config",
                config.to_str().unwrap(),
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--output-artifact-dir",
                artifacts.path().to_str().unwrap(),
            ]);
            if profiling_smoothness {
                command.args(["--request-rate", "3", "--arrival-smoothness", "1.7"]);
            }
            if let Some(rate) = rate {
                command.args(["--warmup-request-rate", rate]);
            }
            if let Some(pattern) = pattern {
                command.args(["--warmup-arrival-pattern", pattern]);
            }
            let output = command.output().unwrap();
            if pattern.is_none() || pattern == Some("gamma") {
                assert!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                let input = one_input(artifacts.path());
                if profiling_smoothness {
                    assert_eq!(input["phases"][1]["smoothness"], 1.7);
                }
                let warmup = input["phases"][0].clone();
                assert_eq!(warmup["type"], "gamma");
                assert_eq!(warmup["smoothness"], 0.4);
                assert_eq!(warmup["rate"], if rate.is_some() { 9.0 } else { 2.0 });
                assert_eq!(warmup["concurrency"], 7);
                assert_eq!(warmup["requests"], 2);
            } else {
                assert!(!output.status.success(), "accepted {pattern:?}");
                assert!(String::from_utf8_lossy(&output.stderr).contains("phase[0] --warmup-arrival-pattern cannot retain configured smoothness outside gamma; use gamma or remove the phase smoothness field"));
                assert!(resolved_inputs(artifacts.path()).is_empty());
            }
        }
    }
}

#[test]
fn configured_warmup_scalar_rate_replaces_only_its_rate_series() {
    for pattern in ["poisson", "gamma", "constant"] {
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("profile.yaml");
        let smoothness = if pattern == "gamma" {
            ", smoothness: 0.4"
        } else {
            ""
        };
        fs::write(&config, format!(concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint: {{url: http://localhost:8000, type: chat, streaming: true}}\n",
            "  tokenizer: {{name: builtin}}\n",
            "  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n",
            "  phases:\n",
            "    - {{name: warm, kind: warmup, type: {pattern}, concurrency: 7{smoothness}, requests: 2, exclude_from_results: true, rate_series: {{points: [{{time_s: 0, qps: 2}}, {{time_s: 1, qps: 4}}]}}}}\n",
            "    - {{name: measure, kind: profiling, type: constant, requests: 2, rate_series: {{points: [{{time_s: 0, qps: 2}}, {{time_s: 1, qps: 4}}]}}}}\n",
        ), pattern = pattern, smoothness = smoothness)).unwrap();
        for (explicit_rate, explicit_pattern) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let artifacts = tempfile::tempdir().unwrap();
            let mut command = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )));
            command.args([
                "profile",
                "--config",
                config.to_str().unwrap(),
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--output-artifact-dir",
                artifacts.path().to_str().unwrap(),
            ]);
            if explicit_rate {
                command.args(["--warmup-request-rate", "9"]);
            }
            if explicit_pattern {
                command.args(["--warmup-arrival-pattern", pattern]);
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "{pattern}/{explicit_rate}/{explicit_pattern}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let input = one_input(artifacts.path());
            let warmup = &input["phases"][0];
            let profiling = &input["phases"][1];
            assert_eq!(warmup["type"], pattern);
            if explicit_rate {
                assert_eq!(warmup["rate"], 9.0);
            } else {
                assert!(warmup.get("rate").is_none());
            }
            assert_eq!(warmup["rate_series"].is_null(), explicit_rate);
            assert_eq!(warmup["concurrency"], 7);
            assert_eq!(warmup["requests"], 2);
            assert_eq!(warmup["exclude_from_results"], true);
            if pattern == "gamma" {
                assert_eq!(warmup["smoothness"], 0.4);
            }
            assert_eq!(profiling["type"], "constant");
            assert!(profiling.get("rate").is_none());
            assert_eq!(
                profiling["rate_series"],
                json!({"points": [
                    {"time_s": 0.0, "qps": 2.0}, {"time_s": 1.0, "qps": 4.0}
                ]})
            );
            if !explicit_rate {
                assert_eq!(warmup["rate_series"], profiling["rate_series"]);
            }
        }
    }
}

#[test]
fn explicit_warmup_arrival_pattern_config_overlays_accept_oracle_spellings() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("profile.yaml");
    fs::write(&config, concat!(
        "schemaVersion: \"2.0\"\n",
        "benchmark:\n",
        "  model: mock-model\n",
        "  endpoint: {url: http://localhost:8000, type: chat, streaming: true}\n",
        "  tokenizer: {name: builtin}\n",
        "  dataset: {prompts: {isl: 8, osl: 4}}\n",
        "  phases:\n",
        "    - {name: warm, kind: warmup, type: gamma, rate: 2, concurrency: 7, requests: 2, exclude_from_results: true}\n",
        "    - {name: measure, kind: profiling, type: concurrency, concurrency: 1, requests: 2}\n",
    )).unwrap();
    for (spelling, expected) in [
        ("POISSON", "poisson"),
        ("GaMmA", "gamma"),
        ("CoNsTaNt", "constant"),
        ("concurrency_burst", "poisson"),
        ("CONCURRENCY-BURST", "poisson"),
        ("neyman_scott", "neyman_scott"),
        ("NEYMAN-SCOTT", "neyman_scott"),
        ("bartlett_lewis", "bartlett_lewis"),
        ("BARTLETT-LEWIS", "bartlett_lewis"),
        ("cox", "cox"),
        ("CoX", "cox"),
    ] {
        for explicit_rate in [false, true] {
            let artifacts = tempfile::tempdir().unwrap();
            let mut command = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )));
            command.args([
                "profile",
                "--config",
                config.to_str().unwrap(),
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--warmup-arrival-pattern",
                spelling,
                "--output-artifact-dir",
                artifacts.path().to_str().unwrap(),
            ]);
            if explicit_rate {
                command.args(["--warmup-request-rate", "9"]);
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "{spelling}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let input = one_input(artifacts.path());
            let warmup = &input["phases"][0];
            assert_eq!(warmup["type"], expected, "{spelling}");
            assert_eq!(warmup["rate"], if explicit_rate { 9.0 } else { 2.0 });
            assert_eq!(warmup["concurrency"], 7);
            assert_eq!(warmup["requests"], 2);
            assert_eq!(warmup["exclude_from_results"], true);
            assert_eq!(input["phases"][1]["type"], "concurrency");
        }
    }
}

#[test]
fn clustered_configured_phases_accept_cli_rate_ramp_overlays() {
    for pattern in ["neyman_scott", "bartlett_lewis", "cox"] {
        for rate_source in ["rate: 12", "rate_series: [[0, 12], [1, 20]]"] {
            let config_dir = tempfile::tempdir().unwrap();
            let config = config_dir.path().join("profile.yaml");
            fs::write(
                &config,
                format!(
                    r#"schemaVersion: "2.0"
benchmark:
  model: mock-model
  endpoint: {{url: http://localhost:8000, type: chat}}
  tokenizer: {{name: builtin}}
  dataset: {{prompts: {{isl: 8, osl: 4}}}}
  profiling: {{type: {pattern}, {rate_source}, requests: 2}}
"#
                ),
            )
            .unwrap();
            let artifacts = tempfile::tempdir().unwrap();
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args([
                "profile",
                "--config",
                config.to_str().unwrap(),
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--request-rate-ramp-duration",
                "0.5",
                "--output-artifact-dir",
                artifacts.path().to_str().unwrap(),
            ])
            .output()
            .unwrap();
            assert!(
                output.status.success(),
                "{pattern} / {rate_source}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let input = one_input(artifacts.path());
            let phase = &input["phases"][0];
            assert_eq!(phase["type"], pattern);
            assert_eq!(phase["rate_ramp"]["duration"], 0.5);
            assert_eq!(
                phase["rate_series"].is_object(),
                rate_source.starts_with("rate_series")
            );
        }
    }
}

#[test]
fn clustered_pattern_transitions_validate_after_explicit_shape_overrides() {
    for role in ["profiling", "warmup"] {
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("profile.yaml");
        let phases = if role == "warmup" {
            "    - {name: warmup, kind: warmup, type: neyman_scott, rate: 12, cluster_size: 0.5, cluster_span: 0.25, concurrency: 7, requests: 2}\n    - {name: profiling, type: concurrency, requests: 2}\n"
        } else {
            "    - {name: profiling, type: neyman_scott, rate: 12, cluster_size: 0.5, cluster_span: 0.25, concurrency: 7, requests: 2}\n"
        };
        fs::write(&config, format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, type: chat}}\n  tokenizer: {{name: builtin}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases:\n{phases}"
        )).unwrap();
        let (pattern_flag, size_flag, rate_flag) = if role == "warmup" {
            (
                "--warmup-arrival-pattern",
                "--warmup-arrival-cluster-size",
                "--warmup-request-rate",
            )
        } else {
            (
                "--arrival-pattern",
                "--arrival-cluster-size",
                "--request-rate",
            )
        };
        for explicit_rate in [false, true] {
            for size in [None, Some("2"), Some("0.5")] {
                let artifacts = tempfile::tempdir().unwrap();
                let mut command = Command::new(crate::native_executable::binary(env!(
                    "CARGO_BIN_EXE_aiperf"
                )));
                command.args([
                    "profile",
                    "--config",
                    config.to_str().unwrap(),
                    "--dry-run",
                    "--dry-run-clock",
                    "sim",
                    "--output-artifact-dir",
                    artifacts.path().to_str().unwrap(),
                    pattern_flag,
                    "bartlett_lewis",
                ]);
                if explicit_rate {
                    command.args([rate_flag, "24"]);
                }
                if let Some(size) = size {
                    command.args([size_flag, size]);
                }
                let output = command.output().unwrap();
                if size != Some("2") {
                    assert!(
                        !output.status.success(),
                        "{role} rate={explicit_rate} size={size:?}"
                    );
                    assert!(
                        String::from_utf8_lossy(&output.stderr)
                            .contains("cluster_size must be at least 1")
                    );
                    assert!(resolved_inputs(artifacts.path()).is_empty());
                    continue;
                }
                assert!(
                    output.status.success(),
                    "{role} rate={explicit_rate}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                let input = one_input(artifacts.path());
                let phase = input["phases"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|phase| phase["kind"] == role)
                    .unwrap();
                assert_eq!(phase["type"], "bartlett_lewis");
                assert_eq!(phase["cluster_size"], 2.0);
                assert_eq!(phase["cluster_span"], 0.25);
                assert_eq!(phase["concurrency"], 7);
                assert_eq!(phase["requests"], 2);
                assert_eq!(phase["rate"], if explicit_rate { 24.0 } else { 12.0 });
            }
        }
    }
}

#[test]
fn configured_concurrency_warmup_requires_explicit_pattern_for_rate_promotion() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("profile.yaml");
    fs::write(&config, concat!(
        "schemaVersion: \"2.0\"\n",
        "benchmark:\n",
        "  model: mock-model\n",
        "  endpoint: {url: http://localhost:8000, type: chat}\n",
        "  tokenizer: {name: builtin}\n",
        "  dataset: {prompts: {isl: 8, osl: 4}}\n",
        "  phases:\n",
        "    - {name: warm, kind: warmup, type: concurrency, concurrency: 7, requests: 2, exclude_from_results: true}\n",
        "    - {name: measure, kind: profiling, type: concurrency, concurrency: 1, requests: 2}\n",
    )).unwrap();
    let refused_artifacts = tempfile::tempdir().unwrap();
    let refused = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().unwrap(),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--warmup-request-rate",
        "9",
        "--output-artifact-dir",
        refused_artifacts.path().to_str().unwrap(),
    ])
    .output()
    .unwrap();
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains(
        "--warmup-request-rate has no effect: the warmup phase is type: concurrency, which has no rate field. Pass --warmup-arrival-pattern too to switch it to a rate-controlled phase, or drop --warmup-request-rate."
    ));
    assert_eq!(fs::read_dir(refused_artifacts.path()).unwrap().count(), 0);

    let artifacts = tempfile::tempdir().unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().unwrap(),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--warmup-request-rate",
        "9",
        "--warmup-arrival-pattern",
        "constant",
        "--output-artifact-dir",
        artifacts.path().to_str().unwrap(),
    ])
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let warmup = one_input(artifacts.path())["phases"][0].clone();
    assert_eq!(warmup["type"], "constant");
    assert_eq!(warmup["rate"], 9.0);
    assert_eq!(warmup["concurrency"], 7);
    assert_eq!(warmup["requests"], 2);
}

#[test]
fn prefill_concurrency_cannot_exceed_effective_concurrency() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--streaming",
            "--concurrency",
            "1",
            "--prefill-concurrency",
            "2",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("prefill_concurrency"));
}

#[test]
fn config_v2_ramp_shorthand_and_detailed_forms_lower_to_typed_ramps() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("profile.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint: {url: http://localhost:8000, type: chat, streaming: true}\n",
            "  tokenizer: {name: builtin}\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases:\n",
            "    type: constant\n",
            "    rate: 2\n",
            "    concurrency: 4\n",
            "    prefillConcurrency: 2\n",
            "    requests: 4\n",
            "    concurrencyRamp: 1.5\n",
            "    prefillRamp: {duration: 2, strategy: exponential}\n",
            "    rateRamp: 3s\n",
        ),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().unwrap(),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--output-artifact-dir",
        artifacts.path().to_str().unwrap(),
    ])
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let phase = one_input(artifacts.path())["phases"][0].clone();
    assert_eq!(
        phase["concurrency_ramp"],
        json!({"duration": 1.5, "strategy": "linear"})
    );
    assert_eq!(
        phase["prefill_ramp"],
        json!({"duration": 2.0, "strategy": "exponential"})
    );
    assert_eq!(
        phase["rate_ramp"],
        json!({"duration": 3.0, "strategy": "linear"})
    );
}

#[test]
fn config_v2_authored_seamless_survives_native_preparation() {
    // The oracle authors `seamless` per phase in Config v2 and the
    // native projection must carry it into the resolved run. The runtime
    // consumes the incoming flag.
    //
    // The receiving phase is rate-typed on purpose: a concurrency-typed
    // seamless receiver never issues its first credit in the full engine
    // (warmup drains, receiver waits on a slot that never wakes) — an engine
    // admission bug, independent of this projection.
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("profile.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint: {url: http://localhost:8000, type: chat, streaming: true}\n",
            "  tokenizer: {name: builtin}\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases:\n",
            "    - {name: warmup, type: concurrency, requests: 2}\n",
            "    - {name: profiling, type: constant, rate: 5, requests: 2, seamless: true}\n",
        ),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().unwrap(),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--output-artifact-dir",
        artifacts.path().to_str().unwrap(),
    ])
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let phases = one_input(artifacts.path())["phases"].clone();
    // Resolved defaults are not authored input_config fields. The explicitly
    // authored true flag survives; unauthored optional false flags remain absent.
    // Warmup exclude_from_results:true is stamped by the Config v2 phase after-validator.
    assert!(phases[0].get("seamless").is_none());
    assert_eq!(phases[1]["seamless"], true);
    assert_eq!(phases[0]["exclude_from_results"], true);
    assert!(phases[1].get("exclude_from_results").is_none());
}

#[test]
fn config_v2_seamless_on_first_phase_is_rejected() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("profile.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint: {url: http://localhost:8000, type: chat, streaming: true}\n",
            "  tokenizer: {name: builtin}\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases:\n",
            "    - {name: profiling, type: concurrency, requests: 2, seamless: true}\n",
        ),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().unwrap(),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--output-artifact-dir",
        artifacts.path().to_str().unwrap(),
    ])
    .output()
    .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("cannot author seamless on the first phase"),
        "{stderr}"
    );
}
