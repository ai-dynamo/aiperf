// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native config-run rate and arrival selectors preserve authored load models,
//! honor explicit scalar schedules, and refuse unsupported overrides before execution.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::process::Output;

use serde_json::Value;

/// A dry-run config whose profiling phase is authored in list form, so it
/// survives into `phases_override` instead of being mirrored onto the scalar
/// axes. Two turns per conversation so a `user_centric` phase is
/// runnable against the same dataset.
fn write_config(path: &Path, artifact_dir: &Path, phase: &str) {
    fs::write(
        path,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: mock-model\n\
             \x20 tokenizer:\n\
             \x20   name: cl100k_base\n\
             \x20 endpoint:\n\
             \x20   type: chat\n\
             \x20   url: http://127.0.0.1:9\n\
             \x20   streaming: true\n\
             \x20 transport:\n\
             \x20   type: dry_run\n\
             \x20   ttft_ms: 1\n\
             \x20   itl_ms: 1\n\
             \x20 dataset:\n\
             \x20   type: synthetic\n\
             \x20   entries: 8\n\
             \x20   turns:\n\
             \x20     mean: 2\n\
             \x20   prompts:\n\
             \x20     isl: 32\n\
             \x20     osl: 8\n\
             \x20 phases:\n\
             \x20   - name: profiling\n\
             {phase}\
             \x20 artifacts:\n\
             \x20   dir: {artifacts}\n",
            artifacts = artifact_dir.display(),
        ),
    )
    .expect("write config fixture");
}

/// Run the config with `extra` and return the phase list the run resolved.
fn projected_phases(phase: &str, extra: &[&str]) -> Value {
    projected_config(phase, extra, &[])["phases"].clone()
}

fn projected_config(phase: &str, extra: &[&str], replacements: &[(&str, &str)]) -> Value {
    let scratch = tempfile::tempdir().expect("tempdir");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_config(&config, &artifact_dir, phase);
    let mut text = fs::read_to_string(&config).expect("read config fixture");
    for (old, new) in replacements {
        assert!(text.contains(old), "fixture replacement missing: {old}");
        text = text.replace(old, new);
    }
    fs::write(&config, text).expect("rewrite config fixture");

    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
    ]);
    command.args(extra);
    let output = command.output().expect("spawn aiperf profile --config");
    assert!(
        output.status.success(),
        "config dry run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let summary: Value = serde_json::from_slice(
        &fs::read(artifact_dir.join("profile_export_aiperf.json")).expect("read summary export"),
    )
    .expect("summary export is valid JSON");
    summary["input_config"].clone()
}

#[test]
fn shorthand_rate_series_exports_exact_points() {
    for series in [
        "rate_series: [[0, 1000], [1, 2000]]",
        "rate_series: [{time_s: 0, qps: 1000}, {time_s: 1, qps: 2000}]",
        "rateSeries: [{timeS: 0, qps: 1000}, {timeS: 1, qps: 2000}]",
        "rate_series: {points: [[0, 1000], [1, 2000]]}",
        "rateSeries: {points: [{timeS: 0, qps: 1000}, {timeS: 1, qps: 2000}]}",
    ] {
        let phase = format!("\x20     type: poisson\n\x20     {series}\n\x20     requests: 4\n");
        let phases = projected_phases(&phase, &[]);
        assert_eq!(
            phases[0]["rate_series"],
            serde_json::json!({"points": [
                {"time_s": 0.0, "qps": 1000.0},
                {"time_s": 1.0, "qps": 2000.0}
            ]}),
            "{series}; raw input_config phases: {phases}"
        );
    }
}

#[test]
fn config_rate_series_files_export_exact_points() {
    let scratch = tempfile::tempdir().expect("series tempdir");
    let series = scratch.path().join("series.json");
    fs::write(&series, "[[0,1000],[1,2000]]").expect("write series fixture");
    for source in [
        format!("rate_series: {}", series.display()),
        format!("rateSeries: {{path: {}}}", series.display()),
    ] {
        let phase = format!("\x20     type: poisson\n\x20     {source}\n\x20     requests: 4\n");
        let phases = projected_phases(&phase, &[]);
        assert_eq!(
            phases[0]["rate_series"],
            serde_json::json!({"points": [
                {"time_s": 0.0, "qps": 1000.0},
                {"time_s": 1.0, "qps": 2000.0}
            ]}),
            "{source}; raw input_config phases: {phases}"
        );
    }
}

#[test]
fn phase_duration_and_ramp_shorthands_export_resolved_values() {
    for ramp in ["0.1", "100ms", "{duration: 100ms, strategy: linear}"] {
        let phase = format!(
            "\x20     type: poisson\n\x20     rate: 1000\n\x20     requests: 4\n\x20     duration: 2s\n\x20     rate_ramp: {ramp}\n"
        );
        let phases = projected_phases(&phase, &[]);
        assert_eq!(phases[0]["duration"], 2.0, "{phases}");
        assert_eq!(
            phases[0]["rate_ramp"],
            serde_json::json!({"duration": 0.1, "strategy": "linear"}),
            "{ramp}; {phases}"
        );
    }
}

#[test]
fn shorthand_series_keeps_sparse_projection_and_credential_redaction() {
    let phase = "\x20     type: poisson\n\x20     rateSeries: [[0, 1000], [1, 2000]]\n\x20     requests: 4\n";
    let input = projected_config(
        phase,
        &[],
        &[(
            "    streaming: true\n",
            "    streaming: true\n    apiKey: projection-secret\n    headers: {Authorization: projection-header-secret}\n    extra: {camelKey: null, nested: {api_key: projection-extra-secret}}\n",
        )],
    );
    let raw = input.to_string();
    for secret in [
        "projection-secret",
        "projection-header-secret",
        "projection-extra-secret",
    ] {
        assert!(!raw.contains(secret), "credential persisted: {raw}");
    }
    assert!(input["endpoint"]["extra"]["camelKey"].is_null());
    assert!(input["endpoint"]["extra"].get("camelKey").is_some());
    assert!(input["endpoint"]["extra"].get("camel_key").is_none());
    assert!(input["phases"][0].get("concurrency").is_none(), "{input}");
    assert!(input["phases"][0].get("smoothness").is_none(), "{input}");
    assert_eq!(
        input["phases"][0]["rate_series"]["points"][1]["qps"],
        2000.0
    );
}

#[test]
fn artifact_summary_and_trace_aliases_export_typed_owners() {
    let input = projected_config(
        CONCURRENCY_PHASE,
        &[],
        &[("  artifacts:\n", "  artifacts:\n    summary: [json]\n")],
    );
    assert_eq!(
        input["export"],
        serde_json::json!({"genai_perf": {"json": true}}),
        "{input}"
    );
    for name in ["show_trace_timing", "showTraceTiming"] {
        for trace in [false, true] {
            let replacement = format!("  artifacts:\n    {name}: {trace}\n");
            let input =
                projected_config(CONCURRENCY_PHASE, &[], &[("  artifacts:\n", &replacement)]);
            assert_eq!(input["artifacts"]["trace"], trace, "{input}");
            let mut keys = input["artifacts"]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>();
            keys.sort_unstable();
            assert_eq!(keys, ["dir", "trace"], "{input}");
        }
    }
}

#[test]
fn yaml_and_cli_export_levels_export_resolved_paths() {
    for level in ["summary", "records", "raw"] {
        for cli in [false, true] {
            let replacement = format!("  artifacts:\n    exportLevel: {level}\n");
            let input = if cli {
                projected_config(CONCURRENCY_PHASE, &["--export-level", level], &[])
            } else {
                projected_config(CONCURRENCY_PHASE, &[], &[("  artifacts:\n", &replacement)])
            };
            let artifacts = input["artifacts"].as_object().expect("artifact policy");
            let expected_keys: &[&str] = match level {
                "raw" => &["dir", "records_path", "raw_path"],
                "records" => &["dir", "records_path"],
                _ => &["dir"],
            };
            let mut actual_keys = artifacts.keys().map(String::as_str).collect::<Vec<_>>();
            let mut expected_keys = expected_keys.to_vec();
            actual_keys.sort_unstable();
            expected_keys.sort_unstable();
            assert_eq!(actual_keys, expected_keys, "{level}; cli={cli}; {input}");
            for (key, filename, enabled) in [
                ("records_path", "profile_export.jsonl", level != "summary"),
                ("raw_path", "profile_export_raw.jsonl", level == "raw"),
            ] {
                if enabled {
                    let path = Path::new(artifacts[key].as_str().expect("resolved path string"));
                    assert_eq!(path.file_name().unwrap(), filename, "{input}");
                }
            }
            assert!(artifacts.get("export_outputs_json").is_none(), "{input}");
        }
    }
}

#[test]
fn cli_summary_level_removes_authored_csv_records() {
    let input = projected_config(
        CONCURRENCY_PHASE,
        &["--export-level", "summary"],
        &[("  artifacts:\n", "  artifacts:\n    records: [csv]\n")],
    );
    assert!(
        input["artifacts"].get("records_csv_path").is_none(),
        "{input}"
    );
    assert_eq!(input["artifacts"].as_object().unwrap().len(), 1, "{input}");
}

#[test]
fn config_rejects_authored_benchmark_export_root() {
    let scratch = tempfile::tempdir().unwrap();
    let config = scratch.path().join("config.yaml");
    write_config(
        &config,
        &scratch.path().join("artifacts"),
        CONCURRENCY_PHASE,
    );
    let text = fs::read_to_string(&config).unwrap().replace(
        "  artifacts:\n",
        "  export:\n    genai_perf: {json: false}\n  artifacts:\n    summary: [json]\n",
    );
    fs::write(&config, text).unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["profile", "--config", config.to_str().unwrap()])
    .output()
    .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unknown field `export`"), "{stderr}");
}

#[test]
fn model_scalar_and_list_shorthands_do_not_export_default_strategy() {
    for models in [
        "model: mock-model",
        "models: mock-model",
        "models: [mock-model]",
    ] {
        let replacement = format!("  {models}\n");
        let input = projected_config(
            CONCURRENCY_PHASE,
            &[],
            &[("  model: mock-model\n", &replacement)],
        );
        assert_eq!(
            input["models"],
            serde_json::json!({"items": [{"name": "mock-model"}]}),
            "{input}"
        );
    }
}

#[test]
fn template_body_credentials_are_absent_from_raw_input_config() {
    for body in [
        r#"{"api_key":"template-secret","safe":1}"#,
        r#"{"api_key":"template-secret","api_key":null,"safe":1}"#,
        r#"{"api_key":"template-secret","prompt":{{ prompt }}}"#,
    ] {
        let replacement = format!(
            "    streaming: true\n    template:\n      body: '{body}'\n      response_field: answer\n"
        );
        let input = projected_config(
            CONCURRENCY_PHASE,
            &[],
            &[("    streaming: true\n", &replacement)],
        );
        let raw = input.to_string();
        assert!(!raw.contains("template-secret"), "{raw}");
        assert!(input["endpoint"]["template"].is_string(), "{input}");
        assert_eq!(input["endpoint"]["response_field"], "answer", "{input}");
    }
}

#[test]
fn profiling_object_shorthand_exports_exact_series() {
    let phase = "\x20     type: poisson\n\x20     rate_series: [[0, 1000], [1, 2000]]\n\x20     requests: 4\n";
    let input = projected_config(
        phase,
        &[],
        &[(
            "  phases:\n    - name: profiling\n",
            "  profiling:\n      name: profiling\n",
        )],
    );
    assert_eq!(input["phases"][0]["requests"], 4, "{input}");
    assert_eq!(
        input["phases"][0]["rate_series"]["points"],
        serde_json::json!([{"time_s": 0.0, "qps": 1000.0}, {"time_s": 1.0, "qps": 2000.0}]),
        "{input}"
    );
}

#[test]
fn random_range_pair_exports_named_ratios() {
    let input = projected_config(
        CONCURRENCY_PHASE,
        &[],
        &[(
            "      isl: 32\n",
            "      isl: 32\n      randomRangeRatio: [0.5, 0.75]\n",
        )],
    );
    assert_eq!(
        input["datasets"][0]["prompts"]["random_range_ratio"],
        serde_json::json!({"input": 0.5, "output": 0.75}),
        "{input}"
    );
}

#[test]
fn dataset_batch_and_inline_peak_shorthands_export_typed_paths() {
    let input = projected_config(
        CONCURRENCY_PHASE,
        &[],
        &[
            (
                "    entries: 8\n",
                "    entries: 8\n    promptBatchSize: 1\n    blockSize: 4\n    turnDelay: 0\n",
            ),
            (
                "      isl: 32\n",
                "      isl: {type: multimodal, peaks: [{mean: 32, stddev: 0, weight: 1}, {mean: 64, stddev: 0, weight: 1}]}\n",
            ),
        ],
    );
    assert_eq!(input["datasets"][0]["prompts"]["batch_size"], 1, "{input}");
    assert_eq!(input["datasets"][0]["prompts"]["block_size"], 4, "{input}");
    assert_eq!(
        input["datasets"][0]["turn_delay_ms"],
        serde_json::json!({"value": 0.0}),
        "{input}"
    );
    assert_eq!(
        input["datasets"][0]["prompts"]["isl"]["peaks"],
        serde_json::json!([
            {"distribution": {"mean": 32.0, "stddev": 0.0}, "weight": 1.0},
            {"distribution": {"mean": 64.0, "stddev": 0.0}, "weight": 1.0}
        ]),
        "{input}"
    );
}

const CONCURRENCY_PHASE: &str =
    "\x20     type: concurrency\n\x20     concurrency: 2\n\x20     requests: 4\n";
const USER_CENTRIC_PHASE: &str =
    "\x20     type: user_centric\n\x20     rate: 1.0\n\x20     users: 3\n\x20     requests: 4\n";
const POISSON_PHASE: &str = "\x20     type: poisson\n\x20     rate: 1.0\n\x20     requests: 4\n";

const NO_FIXED_SCHEDULE_CONFIG_REJECTION: &str = "These CLI flags cannot be combined with --config and would otherwise be ignored: --no-fixed-schedule. Set the equivalent values in the YAML config file, or drop --config and pass the run entirely on the command line.";
const ARRIVAL_SMOOTHNESS_SERIES_REJECTION: &str = "--arrival-smoothness cannot be applied to a rate-series-only profiling phase; author gamma and smoothness in the config file or provide --request-rate-series to replace the phase explicitly";

fn assert_config_authoring_rejection(phase: &str, extra: &[&str], message: &str) {
    assert_named_config_authoring_rejection("profiling", phase, extra, message);
}

fn assert_named_config_authoring_rejection(name: &str, phase: &str, extra: &[&str], message: &str) {
    let scratch = tempfile::tempdir().expect("tempdir");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_config(&config, &artifact_dir, phase);
    let authored = fs::read_to_string(&config).expect("read config fixture");
    fs::write(
        &config,
        authored.replace("- name: profiling", &format!("- name: {name}")),
    )
    .expect("name config fixture phase");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
    ])
    .args(extra)
    .output()
    .expect("spawn aiperf profile --config");
    assert_eq!(
        output.status.code(),
        Some(1),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains(message),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !artifact_dir.exists(),
        "authoring refusal created execution artifacts"
    );
}

#[test]
fn arrival_pattern_alone_rejects_rate_series_only_config() {
    let shorthand = "rate_series: [[0, 1000], [1, 2000]]";
    let alias = "rateSeries: {points: [{time_s: 0, qps: 1000}, {time_s: 1, qps: 2000}]}";
    for (kind, series, pattern, no_fixed_schedule) in [
        ("poisson", shorthand, "constant", false),
        ("poisson", shorthand, "poisson", false),
        ("gamma", alias, "gamma", false),
        ("constant", shorthand, "gamma", false),
        ("constant", alias, "concurrency_burst", false),
        ("poisson", shorthand, "constant", true),
    ] {
        let phase = format!("\x20     type: {kind}\n\x20     {series}\n\x20     requests: 4\n");
        let mut extra = vec!["--arrival-pattern", pattern];
        if no_fixed_schedule {
            extra.push("--no-fixed-schedule");
        }
        assert_config_authoring_rejection(
            &phase,
            &extra,
            if no_fixed_schedule {
                NO_FIXED_SCHEDULE_CONFIG_REJECTION
            } else {
                "--arrival-pattern conflicts with the config profiling phase's rate_series: the series defines the arrival schedule. Remove --arrival-pattern or use a scalar rate instead of rate_series."
            },
        );
    }
}

#[test]
fn rate_series_only_config_without_pattern_preserves_raw_schedule() {
    let phase = "\x20     type: poisson\n\x20     rate_series: {points: [{time_s: 0, qps: 1000}, {time_s: 1, qps: 2000}]}\n\x20     requests: 4\n";
    let phases = projected_phases(phase, &[]);
    assert_eq!(phases[0]["type"], "poisson");
    assert_eq!(
        phases[0]["rate_series"]["points"],
        serde_json::json!([{"time_s": 0.0, "qps": 1000.0}, {"time_s": 1.0, "qps": 2000.0}]),
        "phases: {phases}"
    );
}

#[test]
fn config_scalar_rate_replaces_authored_series() {
    for kind in ["constant", "poisson", "gamma"] {
        for series in [
            "rate_series: [[0, 1000], [1, 2000]]",
            "rateSeries: {points: [{time_s: 0, qps: 1000}, {time_s: 1, qps: 2000}]}",
        ] {
            let phase = format!(
                "\x20     type: {kind}\n\x20     {series}\n\x20     concurrency: 2\n\x20     requests: 4\n"
            );
            for extra in [
                vec!["--request-rate", "7"],
                vec!["--request-rate", "7", "--arrival-pattern", "constant"],
                vec!["--request-rate", "7", "--arrival-smoothness", "3"],
            ] {
                let phases = projected_phases(&phase, &extra);
                let expected_kind = if extra.contains(&"--arrival-smoothness") {
                    assert_eq!(phases[0]["smoothness"], 3.0, "phases: {phases}");
                    "gamma"
                } else if extra.contains(&"--arrival-pattern") {
                    "constant"
                } else {
                    kind
                };
                assert_eq!(
                    phases[0]["type"], expected_kind,
                    "flags: {extra:?}, phases: {phases}"
                );
                assert_eq!(phases[0]["rate"], 7.0, "flags: {extra:?}, phases: {phases}");
                assert!(
                    phases[0]["rate_series"].is_null(),
                    "flags: {extra:?}, phases: {phases}"
                );
                assert_eq!(phases[0]["concurrency"], 2, "phases: {phases}");
                assert_eq!(phases[0]["requests"], 4, "phases: {phases}");
            }
        }
    }
}

#[test]
fn config_scalar_rate_series_replacement_controls_raw_issue_timing() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let config = scratch.path().join("config.yaml");
    let artifacts = scratch.path().join("artifacts");
    write_config(
        &config,
        &artifacts,
        "\x20     type: constant\n\x20     rate_series: {points: [{time_s: 0, qps: 1000}, {time_s: 1, qps: 2000}]}\n\x20     requests: 4\n",
    );
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["profile", "--config", config.to_str().expect("UTF-8 path")])
    .args([
        "--request-rate",
        "7",
        "--dry-run-clock",
        "sim",
        "--random-seed",
        "42",
        "--ui",
        "none",
    ])
    .output()
    .expect("spawn native timing run");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let records = fs::read_to_string(artifacts.join("profile_export.jsonl")).expect("raw records");
    let mut issued: Vec<_> = records
        .lines()
        .map(|line| {
            let record: Value = serde_json::from_str(line).expect("raw JSON record");
            record["metadata"]["credit_issued_monotonic_ns"]
                .as_i64()
                .expect("raw issued timestamp")
        })
        .collect();
    issued.sort_unstable();
    assert_eq!(issued.len(), 4, "issued: {issued:?}");
    // A 7 QPS constant phase has a 1/7 s period, which is not a whole number of
    // nanoseconds. The interval generator carries each draw's sub-nanosecond
    // remainder forward, so the emitted grid telescopes to
    // `round(sum of exact intervals)` (`NsQuantizer` in
    // `aiperf_workloads::adaptive::intervals`): the first arrival sits at
    // `round(1e9 / 7)` = 142_857_143 ns and the n-th at `round((n + 1) * 1e9 / 7)`,
    // so the offsets from the first are 0, 142_857_143, 285_714_286, 428_571_428.
    // Demanding a 142_857_143 ns gap between every pair would put four periods at
    // 571_428_572 ns where 4 * (1e9 / 7) is 571_428_571.43 ns — the last gap
    // absorbs the rounding.
    let grid_ns = |intervals: usize| ((intervals as f64) * 1_000_000_000.0 / 7.0).round() as i64;
    let first = issued[0];
    for (index, issued_ns) in issued.iter().enumerate() {
        let expected_offset_ns = grid_ns(index + 1) - grid_ns(1);
        assert_eq!(
            issued_ns - first,
            expected_offset_ns,
            "scalar 7 QPS must replace the authored 1000 QPS series: {issued:?}"
        );
    }
}

#[test]
fn explicit_cli_rate_series_honors_arrival_pattern() {
    let scratch = tempfile::tempdir().expect("series tempdir");
    let series = scratch.path().join("series.json");
    fs::write(
        &series,
        r#"[{"time_s":0,"qps":1000},{"time_s":1,"qps":2000}]"#,
    )
    .expect("write series fixture");
    let phases = projected_phases(
        POISSON_PHASE,
        &[
            "--request-rate-series",
            series.to_str().expect("series path utf8"),
            "--arrival-pattern",
            "gamma",
        ],
    );
    assert_eq!(phases[0]["type"], "gamma");
    assert_eq!(
        phases[0]["rate_series"]["points"],
        serde_json::json!([{"time_s": 0.0, "qps": 1000.0}, {"time_s": 1.0, "qps": 2000.0}]),
        "phases: {phases}"
    );
}

#[test]
fn config_no_fixed_schedule_refuses_instead_of_rewriting_authored_kind() {
    for phase in [
        POISSON_PHASE,
        USER_CENTRIC_PHASE,
        "\x20     type: gamma\n\x20     rate: 1.0\n\x20     smoothness: 2.0\n\x20     concurrency: 2\n\x20     requests: 4\n",
        "\x20     type: constant\n\x20     rate: 1.0\n\x20     concurrency: 2\n\x20     requests: 4\n",
        CONCURRENCY_PHASE,
        "\x20     type: fixed_schedule\n\x20     requests: 4\n",
        "\x20     type: poisson\n\x20     rate_series: [[0, 1000], [1, 2000]]\n\x20     requests: 4\n",
    ] {
        assert_config_authoring_rejection(
            phase,
            &["--no-fixed-schedule"],
            NO_FIXED_SCHEDULE_CONFIG_REJECTION,
        );
    }
}

#[test]
fn config_arrival_smoothness_alone_switches_scalar_rate_to_gamma() {
    for phase in [
        POISSON_PHASE,
        "\x20     type: gamma\n\x20     rate: 1.0\n\x20     smoothness: 2.0\n\x20     concurrency: 2\n\x20     requests: 4\n",
        "\x20     type: constant\n\x20     rate: 1.0\n\x20     concurrency: 2\n\x20     requests: 4\n",
    ] {
        let phase = format!(
            "{phase}\x20     duration: 60\n\x20     grace_period: 2\n\x20     cancellation: {{rate: 0.25, delay: 0.01}}\n\x20     rate_ramp: {{duration: 1, strategy: linear}}\n"
        );
        let mut expected = projected_phases(&phase, &[]);
        expected[0]["type"] = "gamma".into();
        expected[0]["smoothness"] = 3.0.into();
        for extra in [
            vec!["--arrival-smoothness", "3"],
            vec!["--arrival-pattern", "gamma", "--arrival-smoothness", "3"],
        ] {
            let phases = projected_phases(&phase, &extra);
            assert_eq!(phases, expected, "flags: {extra:?}");
        }
    }
}

#[test]
fn config_arrival_smoothness_alone_refuses_without_scalar_rate() {
    for phase in [
        CONCURRENCY_PHASE,
        "\x20     type: fixed_schedule\n\x20     requests: 4\n",
    ] {
        assert_config_authoring_rejection(
            phase,
            &["--arrival-smoothness", "3"],
            "--arrival-smoothness requires a rate-controlled profiling phase",
        );
    }
    for kind in ["poisson", "gamma", "constant"] {
        for series in [
            "rate_series: [[0, 1000], [1, 2000]]",
            "rateSeries: {points: [{time_s: 0, qps: 1000}, {time_s: 1, qps: 2000}]}",
        ] {
            let phase = format!("\x20     type: {kind}\n\x20     {series}\n\x20     requests: 4\n");
            assert_config_authoring_rejection(
                &phase,
                &["--arrival-smoothness", "3"],
                ARRIVAL_SMOOTHNESS_SERIES_REJECTION,
            );
        }
    }
}

#[test]
fn config_selector_refusals_do_not_depend_on_profiling_role_presence() {
    for (name, phase) in [
        ("main", POISSON_PHASE),
        ("main", CONCURRENCY_PHASE),
        ("warmup", POISSON_PHASE),
    ] {
        assert_named_config_authoring_rejection(
            name,
            phase,
            &["--arrival-smoothness", "3"],
            "--arrival-smoothness requires a rate-controlled profiling phase",
        );
        assert_named_config_authoring_rejection(
            name,
            phase,
            &["--no-fixed-schedule"],
            NO_FIXED_SCHEDULE_CONFIG_REJECTION,
        );
    }
}

#[test]
fn config_no_fixed_schedule_refuses_with_explicit_rate_selectors() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let series = scratch.path().join("series.json");
    fs::write(&series, r#"[{"time_s":0,"qps":5},{"time_s":1,"qps":9}]"#)
        .expect("write rate series");
    for extra in [
        vec!["--no-fixed-schedule", "--request-rate", "9"],
        vec![
            "--no-fixed-schedule",
            "--user-centric-rate",
            "5",
            "--num-users",
            "2",
        ],
        vec![
            "--no-fixed-schedule",
            "--request-rate-series",
            series.to_str().expect("series path utf8"),
        ],
        vec!["--no-fixed-schedule", "--arrival-smoothness", "3"],
    ] {
        assert_config_authoring_rejection(
            POISSON_PHASE,
            &extra,
            NO_FIXED_SCHEDULE_CONFIG_REJECTION,
        );
    }
}

#[test]
fn config_explicit_rate_series_supports_gamma_smoothness_escape_hatch() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let series = scratch.path().join("series.json");
    fs::write(&series, r#"[{"time_s":0,"qps":5},{"time_s":1,"qps":9}]"#)
        .expect("write rate series");
    let phase = "\x20     type: poisson\n\x20     rate_series: [[0, 1000], [1, 2000]]\n\x20     concurrency: 2\n\x20     requests: 4\n";
    let phases = projected_phases(
        phase,
        &[
            "--request-rate-series",
            series.to_str().expect("series path utf8"),
            "--arrival-pattern",
            "gamma",
            "--arrival-smoothness",
            "3",
        ],
    );
    assert_eq!(phases[0]["type"], "gamma", "phases: {phases}");
    assert_eq!(phases[0]["smoothness"], 3.0, "phases: {phases}");
    assert_eq!(phases[0]["concurrency"], 2, "phases: {phases}");
    assert_eq!(phases[0]["requests"], 4, "phases: {phases}");
    assert_eq!(
        phases[0]["rate_series"]["points"][0]["qps"], 5.0,
        "phases: {phases}"
    );
    assert_eq!(
        phases[0]["rate_series"]["points"][1]["qps"], 9.0,
        "phases: {phases}"
    );
}

#[test]
fn arrival_pattern_alone_switches_config_rate_phase() {
    for pattern in ["poisson", "gamma", "constant", "concurrency_burst"] {
        let phase = "\x20     type: gamma\n\x20     rate: 1.0\n\x20     smoothness: 2.0\n\x20     concurrency: 2\n\x20     requests: 4\n";
        let phases = projected_phases(phase, &["--arrival-pattern", pattern]);
        let expected = if pattern == "concurrency_burst" {
            "poisson"
        } else {
            pattern
        };
        assert_eq!(phases[0]["type"], expected, "phases: {phases}");
        assert_eq!(phases[0]["rate"], 1.0, "phases: {phases}");
        assert_eq!(phases[0]["requests"], 4, "phases: {phases}");
        assert_eq!(phases[0]["concurrency"], 2, "phases: {phases}");
        if pattern == "gamma" {
            assert_eq!(phases[0]["smoothness"], 2.0, "phases: {phases}");
        } else {
            assert!(phases[0].get("smoothness").is_none(), "phases: {phases}");
        }
    }
}

#[test]
fn arrival_pattern_alone_rejects_config_without_profiling_role() {
    for (name, phase) in [
        ("main", POISSON_PHASE),
        ("main", CONCURRENCY_PHASE),
        ("warmup", POISSON_PHASE),
    ] {
        assert_named_config_authoring_rejection(
            name,
            phase,
            &["--arrival-pattern", "constant"],
            "--arrival-pattern requires a rate-controlled profiling phase",
        );
    }
}

#[test]
fn arrival_pattern_alone_rejects_config_without_rate() {
    for phase in [
        CONCURRENCY_PHASE,
        "\x20     type: fixed_schedule\n\x20     requests: 4\n",
    ] {
        for pattern in ["poisson", "gamma", "constant", "concurrency_burst"] {
            assert_config_authoring_rejection(
                phase,
                &["--arrival-pattern", pattern],
                "--arrival-pattern requires a rate-controlled profiling phase",
            );
        }
    }
}

/// Oracle `ConfigurationError` text for `--arrival-pattern` on a config-file
/// `user_centric` phase (pinned ai-dynamo/aiperf @ 62510dc2b,
/// `_preserve_user_centric_phase`).
const ARRIVAL_PATTERN_USER_CENTRIC_REJECTION: &str = "--arrival-pattern cannot be applied to the 'user_centric' profiling phase from the config file: user-centric phases have no arrival distribution. Change the phase type in YAML to poisson/gamma/constant.";

/// Oracle `ConfigurationError` text for `--arrival-smoothness` on a config-file
/// `user_centric` phase (pinned ai-dynamo/aiperf @ 62510dc2b,
/// `_apply_arrival_smoothness_override`). Note the differing hyphenation:
/// "arrival-distribution shape", not "arrival distribution".
const ARRIVAL_SMOOTHNESS_USER_CENTRIC_REJECTION: &str = "--arrival-smoothness cannot be applied to the 'user_centric' profiling phase from the config file: user-centric phases have no arrival-distribution shape. Change the phase type in YAML to 'gamma' to use --arrival-smoothness.";

/// Run the user_centric config with `extra` and return the raw process output.
fn user_centric_output(extra: &[&str]) -> Output {
    let scratch = tempfile::tempdir().expect("tempdir");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_config(&config, &artifact_dir, USER_CENTRIC_PHASE);
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
    ])
    .args(extra)
    .output()
    .expect("spawn aiperf profile --config")
}

/// The run must fail closed with the oracle's exact `ConfigurationError` text.
fn assert_user_centric_rejection(extra: &[&str], message: &str) {
    let output = user_centric_output(extra);
    assert!(
        !output.status.success(),
        "config user_centric run unexpectedly succeeded with {extra:?}:\nstdout:\n{}",
        String::from_utf8_lossy(&output.stdout),
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(message),
        "stderr is missing the oracle message {message:?}:\n{stderr}",
    );
}

/// The concurrency ceiling carries across the transition: it is a real bound on
/// a rate-driven phase, and Python's `_transition_phase_type` keeps it.
#[test]
fn a_scalar_request_rate_reshapes_a_concurrency_phase_to_poisson() {
    let phases = projected_phases(CONCURRENCY_PHASE, &["--request-rate", "9"]);
    assert_eq!(phases[0]["type"], "poisson", "phases: {phases}");
    assert_eq!(phases[0]["rate"], 9.0, "phases: {phases}");
    assert_eq!(phases[0]["concurrency"], 2, "phases: {phases}");
    assert_eq!(phases[0]["requests"], 4, "phases: {phases}");
}

/// A `user_centric` phase already owns a `rate` field, so the flag edits it in
/// place rather than dropping `users` and swapping the load model
/// (`_preserve_user_centric_phase`).
#[test]
fn a_scalar_request_rate_edits_a_user_centric_phase_in_place() {
    let phases = projected_phases(USER_CENTRIC_PHASE, &["--request-rate", "9"]);
    assert_eq!(phases[0]["type"], "user_centric", "phases: {phases}");
    assert_eq!(phases[0]["rate"], 9.0, "phases: {phases}");
    assert_eq!(phases[0]["users"], 3, "phases: {phases}");
}

/// The comma-list spelling promotes into a sweep and reshapes there; the scalar
/// must land on the same shape, one cell at a time.
#[test]
fn the_comma_list_and_scalar_spellings_agree_on_the_reshaped_phase() {
    let scalar = projected_phases(CONCURRENCY_PHASE, &["--request-rate", "5"]);

    let scratch = tempfile::tempdir().expect("tempdir");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_config(&config, &artifact_dir, CONCURRENCY_PHASE);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
        "--request-rate",
        "5,10",
    ])
    .output()
    .expect("spawn aiperf profile --config");
    assert!(
        output.status.success(),
        "sweep dry run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let summary: Value = serde_json::from_slice(
        &fs::read(artifact_dir.join("rate_5.0/profile_export_aiperf.json"))
            .expect("read swept cell summary"),
    )
    .expect("summary export is valid JSON");
    assert_eq!(summary["input_config"]["phases"], scalar);
}

/// `--arrival-pattern` combined with a rate flag would replace the config
/// `user_centric` phase; the oracle rejects it instead of dropping `users`
/// (`_preserve_user_centric_phase`, reached through
/// `_apply_request_rate_type_override`).
#[test]
fn arrival_pattern_with_a_rate_flag_fails_closed_on_user_centric() {
    assert_user_centric_rejection(
        &["--request-rate", "9", "--arrival-pattern", "gamma"],
        ARRIVAL_PATTERN_USER_CENTRIC_REJECTION,
    );
}

/// The config phase already owns the rate, so a bare `--arrival-pattern`
/// reaches the same oracle guard through its arrival-pattern branch,
/// so no rate flag is needed for the rejection.
#[test]
fn arrival_pattern_alone_fails_closed_on_user_centric() {
    assert_user_centric_rejection(
        &["--arrival-pattern", "gamma"],
        ARRIVAL_PATTERN_USER_CENTRIC_REJECTION,
    );
}

/// `--arrival-smoothness` cannot be preserved in place: `UserCentricPhase`
/// has no `smoothness` field, so the oracle rejects it rather than rewriting
/// the load model (`_apply_arrival_smoothness_override`).
#[test]
fn arrival_smoothness_with_a_rate_flag_fails_closed_on_user_centric() {
    assert_user_centric_rejection(
        &["--request-rate", "9", "--arrival-smoothness", "0.5"],
        ARRIVAL_SMOOTHNESS_USER_CENTRIC_REJECTION,
    );
}

/// A bare `--arrival-smoothness` lands on the same guard: the oracle's
/// smoothness override validates the config phase directly.
#[test]
fn arrival_smoothness_alone_fails_closed_on_user_centric() {
    assert_user_centric_rejection(
        &["--arrival-smoothness", "0.5"],
        ARRIVAL_SMOOTHNESS_USER_CENTRIC_REJECTION,
    );
}

/// `--user-centric-rate` does not exempt the smoothness guard: the oracle's
/// kind dispatch resolves the phase to `user_centric` first, and that kind
/// has no `smoothness` field to overlay.
#[test]
fn user_centric_rate_with_arrival_smoothness_fails_closed() {
    assert_user_centric_rejection(
        &[
            "--user-centric-rate",
            "5",
            "--num-users",
            "2",
            "--arrival-smoothness",
            "0.5",
        ],
        ARRIVAL_SMOOTHNESS_USER_CENTRIC_REJECTION,
    );
}

/// Scoping control: the same flags keep their replacement semantics on a
/// rate-controlled config phase — only `user_centric` is guarded.
#[test]
fn arrival_flags_still_reshape_a_config_rate_controlled_phase() {
    let phases = projected_phases(
        POISSON_PHASE,
        &[
            "--request-rate",
            "9",
            "--arrival-pattern",
            "gamma",
            "--arrival-smoothness",
            "0.5",
        ],
    );
    assert_eq!(phases[0]["type"], "gamma", "phases: {phases}");
    assert_eq!(phases[0]["rate"], 9.0, "phases: {phases}");
    assert_eq!(phases[0]["smoothness"], 0.5, "phases: {phases}");
    assert_eq!(phases[0]["requests"], 4, "phases: {phases}");
}

/// The oracle's kind dispatch short-circuits before the arrival-pattern
/// guard when `--user-centric-rate` selects the kind, so that combination
/// keeps its replacement semantics even against a config `user_centric`
/// phase.
#[test]
fn user_centric_rate_keeps_replacement_semantics_with_arrival_pattern() {
    let phases = projected_phases(
        USER_CENTRIC_PHASE,
        &[
            "--user-centric-rate",
            "5",
            "--num-users",
            "2",
            "--arrival-pattern",
            "gamma",
        ],
    );
    assert_eq!(phases[0]["type"], "user_centric", "phases: {phases}");
    assert_eq!(phases[0]["rate"], 5.0, "phases: {phases}");
    assert_eq!(phases[0]["users"], 2, "phases: {phases}");
}

fn cli_only_user_centric_output(artifact_dir: &Path, extra: &[&str]) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--request-count",
        "10",
        "--session-turns-mean",
        "3",
        "--session-turns-stddev",
        "0",
        "--user-centric-rate",
        "5",
        "--num-users",
        "2",
        "--workers-max",
        "1",
        "--worker-groups",
        "1",
        "--ui",
        "none",
        "--artifact-dir",
        artifact_dir.to_str().expect("UTF-8 artifact path"),
    ])
    .args(extra)
    .output()
    .expect("spawn CLI-only user-centric profile")
}

#[test]
fn uc_authoring_rejects_cli_smoothness() {
    let artifact_dir = tempfile::tempdir().expect("artifact dir");
    let output = cli_only_user_centric_output(
        artifact_dir.path(),
        &["--arrival-pattern", "gamma", "--arrival-smoothness", "2"],
    );
    assert!(
        !output.status.success(),
        "user-centric smoothness must be refused, not ignored"
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("--arrival-smoothness"));
    assert!(
        !artifact_dir
            .path()
            .join("profile_export_aiperf.json")
            .exists()
    );
}

#[test]
fn uc_authoring_rejects_cli_bogus_pattern() {
    let artifact_dir = tempfile::tempdir().expect("artifact dir");
    let output = cli_only_user_centric_output(artifact_dir.path(), &["--arrival-pattern", "bogus"]);
    assert!(
        !output.status.success(),
        "an invalid arrival pattern must be refused, not ignored"
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("--arrival-pattern"));
    assert!(
        !artifact_dir
            .path()
            .join("profile_export_aiperf.json")
            .exists()
    );
}

#[test]
fn uc_authoring_keeps_valid_cli_pattern_controls() {
    for pattern in ["constant", "gamma"] {
        let artifact_dir = tempfile::tempdir().expect("artifact dir");
        let output =
            cli_only_user_centric_output(artifact_dir.path(), &["--arrival-pattern", pattern]);
        assert!(
            output.status.success(),
            "{pattern}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let summary: Value = serde_json::from_slice(
            &fs::read(artifact_dir.path().join("profile_export_aiperf.json"))
                .expect("read summary export"),
        )
        .expect("summary export is valid JSON");
        let phase = &summary["input_config"]["phases"][0];
        assert_eq!(phase["type"], "user_centric");
        assert_eq!(phase["rate"], 5.0);
        assert_eq!(phase["users"], 2);
        assert_eq!(phase["requests"], 10);
        assert!(phase["smoothness"].is_null());
    }
}

#[test]
fn uc_authoring_rejects_configured_smoothness_in_profile() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_config(
        &config,
        &artifact_dir,
        &format!("{USER_CENTRIC_PHASE}\x20     smoothness: 2\n"),
    );
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("UTF-8 config path"),
    ])
    .output()
    .expect("spawn configured user-centric profile");
    assert!(
        !output.status.success(),
        "configured smoothness must be refused, not ignored"
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("smoothness"));
    assert!(!artifact_dir.join("profile_export_aiperf.json").exists());
}

#[test]
fn nonfinite_arrival_smoothness_names_flag_and_field() {
    for flag in ["--arrival-smoothness", "--vllm-burstiness"] {
        for value in ["NaN", "inf", "-inf", "Infinity", "-Infinity"] {
            for configured in [false, true] {
                let scratch = tempfile::tempdir().expect("tempdir");
                let artifact_dir = scratch.path().join("artifacts");
                let config = scratch.path().join("config.yaml");
                let mut command = Command::new(crate::native_executable::binary(env!(
                    "CARGO_BIN_EXE_aiperf"
                )));
                command.args(["profile", "--dry-run", "--ui", "none"]);
                if configured {
                    write_config(&config, &artifact_dir, POISSON_PHASE);
                    let text = fs::read_to_string(&config).expect("read config");
                    assert!(
                        text.contains("  phases:\n"),
                        "missing phases fixture anchor"
                    );
                    fs::write(
                        &config,
                        text.replace(
                            "  phases:\n",
                            "  phases:\n    - name: warmup\n      type: gamma\n      rate: 1\n      smoothness: 2\n      requests: 1\n",
                        ),
                    )
                    .expect("write multi-phase config");
                    command.arg("--config").arg(&config);
                } else {
                    command.args(["--model", "mock-model", "--request-rate", "1"]);
                    command.arg("--artifact-dir").arg(&artifact_dir);
                }
                let output = command
                    .arg(format!("{flag}={value}"))
                    .output()
                    .expect("spawn aiperf profile");
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(!output.status.success(), "{flag}={value}: {stderr}");
                assert!(
                    stderr.contains("--arrival-smoothness / --vllm-burstiness (arrival_smoothness) requires a finite number"),
                    "configured={configured}, {flag}={value}: {stderr}"
                );
                assert!(!artifact_dir.exists(), "refusal created artifacts");
            }
        }
    }
}

/// Control: when the CLI alone defines the workload the same flags are fine —
/// the oracle's guards only fire against a config-file `user_centric` phase.
#[test]
fn arrival_flags_on_a_cli_only_workload_still_run() {
    let artifact_dir = tempfile::tempdir().expect("artifact dir");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--model",
        "mock-model",
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--request-count",
        "2",
        "--concurrency",
        "1",
        "--request-rate",
        "5",
        "--arrival-pattern",
        "gamma",
        "--arrival-smoothness",
        "0.5",
        // This tests CLI-only authoring, not a random arrival's deadline fit.
        // Bound by request count and pin materialization for deterministic replay.
        "--random-seed",
        "42",
        "--worker-groups",
        "1",
        "--ui",
        "none",
        "--artifact-dir",
        artifact_dir.path().to_str().expect("UTF-8 artifact path"),
    ])
    .output()
    .expect("spawn aiperf profile");
    assert!(
        output.status.success(),
        "CLI-only arrival flags must still run:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let summary: Value = serde_json::from_slice(
        &fs::read(artifact_dir.path().join("profile_export_aiperf.json"))
            .expect("read summary export"),
    )
    .expect("summary export is valid JSON");
    let phase = &summary["input_config"]["phases"][0];
    assert_eq!(phase["type"], "gamma", "phase: {phase}");
    assert_eq!(phase["rate"], 5.0, "phase: {phase}");
    assert_eq!(phase["smoothness"], 0.5, "phase: {phase}");
}
