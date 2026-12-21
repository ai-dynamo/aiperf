// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Byte-exact `aiperf speed-bench-report` coverage: the CSV golden plus
//! end-to-end runs of the three acceptance sources against synthetic run
//! directories, driven through the real `aiperf` binary with captured
//! (non-TTY) stdout/stderr.

use std::path::Path;
use std::process::{Command, Output};

use serde_json::{Value, json};

#[test]
fn speed_bench_csv_matches_golden() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let artifacts = format!("{dir}/tests/fixtures/speed_bench/artifacts/");
    let golden = format!("{dir}/tests/fixtures/speed_bench/golden.csv");
    // A real tempdir: a fixed path under the shared temp root would collide
    // across concurrent test processes (two worktrees running this suite).
    let out_dir = tempfile::tempdir().expect("tempdir");
    let out = out_dir.path().join("parity.csv");

    let status = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "speed-bench-report",
        &artifacts,
        "--format",
        "csv",
        "--output",
        out.to_str().unwrap(),
    ])
    .status()
    .expect("run");
    assert!(status.success());

    let got = std::fs::read(&out).expect("native csv");
    let want = std::fs::read(&golden).expect("golden csv");
    assert_eq!(got, want, "speed-bench-report CSV diverges from the golden");
}

/// Run `aiperf speed-bench-report <args>` with piped (non-TTY) output.
fn run_report(args: &[&str]) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("speed-bench-report")
    .args(args)
    .output()
    .expect("run speed-bench-report")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("utf8 stdout")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("utf8 stderr")
}

fn profile_json(model: &str, selector: &str, extra: &[(&str, Value)]) -> String {
    let mut profile = json!({
        "input_config": {
            "models": {"items": [{"name": model}]},
            "datasets": [{"format": selector}],
        }
    });
    for (key, value) in extra {
        profile[key] = value.clone();
    }
    profile.to_string()
}

/// Write one synthetic run directory. `records` are raw JSONL lines;
/// `server_metrics` is written verbatim as `server_metrics_export.json`.
fn write_run(
    root: &Path,
    name: &str,
    profile: &str,
    records: Option<&[String]>,
    server_metrics: Option<&str>,
) -> std::path::PathBuf {
    let run = root.join(name);
    std::fs::create_dir_all(&run).expect("mkdir run dir");
    std::fs::write(run.join("profile_export_aiperf.json"), profile).expect("write profile");
    if let Some(lines) = records {
        std::fs::write(run.join("profile_export.jsonl"), lines.join("\n") + "\n")
            .expect("write records");
    }
    if let Some(server) = server_metrics {
        std::fs::write(run.join("server_metrics_export.json"), server)
            .expect("write server metrics");
    }
    run
}

fn acceptance_record(metadata: Value, accepted: u64, drafted: u64, steps: u64) -> String {
    json!({
        "spec_decode_acceptance": {
            "num_accepted_draft_tokens": accepted,
            "num_draft_tokens": drafted,
            "num_spec_steps": steps,
        },
        "metadata": metadata,
    })
    .to_string()
}

#[test]
fn csv_quotes_model_names_through_the_cli() {
    for (model, csv_model) in [
        ("llama-3.1-8b, fp16", "\"llama-3.1-8b, fp16\""),
        ("llama \"quoted\"", "\"llama \"\"quoted\"\"\""),
        ("llama\nsecond line", "\"llama\nsecond line\""),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let run = write_run(
            dir.path(),
            "quoted-model",
            &profile_json(model, "speed_bench_qualitative", &[]),
            Some(&[acceptance_record(json!({"source_kind": "coding"}), 1, 2, 1)]),
            None,
        );
        let out_path = dir.path().join("report.csv");
        let output = run_report(&[
            run.to_str().unwrap(),
            "--format",
            "csv",
            "--output",
            out_path.to_str().unwrap(),
        ]);
        assert!(output.status.success(), "stderr: {}", stderr(&output));
        let expected = format!("Model,coding,Overall\r\n{csv_model},2.00,2.00\r\n");
        assert_eq!(
            std::fs::read(&out_path).expect("read csv"),
            expected.as_bytes(),
            "model {model:?} must remain one CSV cell"
        );
    }
}

#[test]
fn production_artifact_limits_refuse_sparse_oversized_files_with_the_cause() {
    const LIMIT: u64 = 128 * 1024 * 1024;
    let dir = tempfile::tempdir().expect("tempdir");
    for artifact in ["profile_export_aiperf.json", "server_metrics_export.json"] {
        let run = write_run(
            dir.path(),
            artifact,
            &profile_json("modelA", "speed_bench_coding", &[]),
            None,
            None,
        );
        std::fs::File::create(run.join(artifact))
            .unwrap()
            .set_len(LIMIT + 1)
            .unwrap();
        let output = run_report(&[run.to_str().unwrap(), "--source", "server"]);
        assert!(!output.status.success());
        let err = stderr(&output);
        assert!(err.contains(artifact), "{err}");
        assert!(err.contains("134217729 bytes"), "{err}");
        assert!(err.contains("134217728-byte limit"), "{err}");
        assert!(
            !err.contains("Warning: no profile_export_aiperf.json"),
            "{err}"
        );
        assert!(
            !err.contains("Warning: no server_metrics_export.json"),
            "{err}"
        );
        if artifact == "profile_export_aiperf.json" {
            assert!(err.contains("skipped 1 run(s) with unreadable"), "{err}");
        } else {
            assert!(err.contains("server acceptance unavailable"), "{err}");
        }
    }
}

#[test]
fn unreadable_summary_reports_the_cause_not_a_missing_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let run = write_run(dir.path(), "malformed", "not JSON", None, None);
    let output = run_report(&[run.to_str().unwrap()]);
    assert!(!output.status.success());
    let err = stderr(&output);
    assert!(err.contains("failed to read"), "{err}");
    assert!(err.contains("profile_export_aiperf.json"), "{err}");
    assert!(err.contains("skipped 1 run(s) with unreadable"), "{err}");
    assert!(
        !err.contains("Warning: no profile_export_aiperf.json"),
        "{err}"
    );
}

/// A run with no server scrape is the ordinary case: it must be reported as a
/// missing artifact, not as a failed read of one that was supposedly there.
#[test]
fn absent_server_metrics_are_reported_as_missing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let run = write_run(
        dir.path(),
        "modelA-coding",
        &profile_json("modelA", "speed_bench_coding", &[]),
        None,
        None,
    );
    let output = run_report(&[run.to_str().unwrap(), "--source", "server"]);
    let err = stderr(&output);
    assert!(
        err.contains("Warning: no server_metrics_export.json in"),
        "{err}"
    );
    assert!(!err.contains("failed to read"), "{err}");
    assert!(!err.contains("No such file or directory"), "{err}");
}

#[test]
fn records_mode_splits_categories_and_skips_non_results() {
    let dir = tempfile::tempdir().expect("tempdir");
    let run = write_run(
        dir.path(),
        "modelA-qualitative",
        &profile_json("modelA", "speed_bench_qualitative", &[]),
        Some(&[
            // coding: (2,4,2) + (2,2,1) -> 1 + 4/3 = 2.33, rate 4/6.
            acceptance_record(json!({"source_kind": "coding"}), 2, 4, 2),
            acceptance_record(json!({"source_kind": "coding"}), 2, 2, 1),
            // math: (1,6,3) -> 1 + 1/3 = 1.33.
            acceptance_record(json!({"source_kind": "math"}), 1, 6, 3),
            // Warmup and error records are excluded; a JSON null error is not.
            acceptance_record(
                json!({"source_kind": "coding", "benchmark_phase": "warmup"}),
                9,
                9,
                9,
            ),
            json!({
                "spec_decode_acceptance": {
                    "num_accepted_draft_tokens": 9,
                    "num_draft_tokens": 9,
                    "num_spec_steps": 9,
                },
                "error": {"code": 500},
                "metadata": {"source_kind": "math"},
            })
            .to_string(),
            // Malformed counters are counted and skipped with a warning.
            json!({
                "spec_decode_acceptance": {
                    "num_accepted_draft_tokens": 1.5,
                    "num_draft_tokens": 2,
                    "num_spec_steps": 1,
                },
                "metadata": {"source_kind": "math"},
            })
            .to_string(),
        ]),
        None,
    );
    let out_path = dir.path().join("report.csv");
    let output = run_report(&[
        run.to_str().unwrap(),
        "--format",
        "csv",
        "--output",
        out_path.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let err = stderr(&output);
    assert!(
        err.contains("acceptance from records"),
        "stderr missing provenance: {err}"
    );
    assert!(
        err.contains("skipped 1 malformed acceptance record(s)"),
        "stderr missing malformed warning: {err}"
    );
    let csv = std::fs::read(&out_path).expect("read csv");
    assert_eq!(
        csv,
        b"Model,coding,math,Overall\r\nmodelA,2.33,1.33,1.83\r\n".to_vec()
    );
}

#[test]
fn summary_only_run_resolves_through_auto_and_forced_modes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let profile = profile_json(
        "modelB",
        "speed_bench_math",
        &[
            (
                "spec_decode_token_weighted_acceptance_length",
                json!({"avg": 3.25}),
            ),
            (
                "spec_decode_overall_draft_acceptance_rate",
                json!({"avg": 56.25}),
            ),
        ],
    );
    let run = write_run(dir.path(), "modelB-math", &profile, None, None);

    // auto resolves to the summary source and says so.
    let out_path = dir.path().join("length.csv");
    let output = run_report(&[
        run.to_str().unwrap(),
        "--format",
        "csv",
        "--output",
        out_path.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("acceptance from summary"),
        "stderr: {}",
        stderr(&output)
    );
    assert_eq!(
        std::fs::read(&out_path).expect("read csv"),
        b"Model,math,Overall\r\nmodelB,3.25,3.25\r\n".to_vec()
    );

    // Acceptance rate is stored as a percentage and reported as a fraction.
    let rate_path = dir.path().join("rate.csv");
    let output = run_report(&[
        run.to_str().unwrap(),
        "--format",
        "csv",
        "--metric",
        "accept_rate",
        "--output",
        rate_path.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert_eq!(
        std::fs::read(&rate_path).expect("read csv"),
        b"Model,math,Overall\r\nmodelB,0.56,0.56\r\n".to_vec()
    );

    // Forcing the records source on a summary-only run yields no data.
    let output = run_report(&[
        run.to_str().unwrap(),
        "--format",
        "csv",
        "--source",
        "records",
        "--output",
        dir.path().join("unused.csv").to_str().unwrap(),
    ]);
    assert!(!output.status.success(), "expected failure, got success");
    assert!(
        stderr(&output).contains("Error: no SPEED-Bench results extracted."),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
fn forced_and_auto_source_modes_on_server_only_fixtures() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let artifacts = format!("{dir}/tests/fixtures/speed_bench/artifacts/");
    let golden = format!("{dir}/tests/fixtures/speed_bench/golden.csv");
    let want = std::fs::read(&golden).expect("golden csv");

    // The parity fixtures carry no profile_export.jsonl, so the server scrape
    // is the only acceptance source: forcing it must reproduce the golden.
    // Outputs go under one tempdir; fixed paths under the shared temp root
    // would collide across concurrent test processes.
    let out_dir = tempfile::tempdir().expect("tempdir");
    let forced = out_dir.path().join("forced_server.csv");
    let output = run_report(&[
        &artifacts,
        "--format",
        "csv",
        "--source",
        "server",
        "--output",
        forced.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert_eq!(
        std::fs::read(&forced).expect("forced csv"),
        want,
        "forced server csv diverges from the golden"
    );

    // Forcing records on server-only fixtures finds nothing.
    let output = run_report(&[
        &artifacts,
        "--format",
        "csv",
        "--source",
        "records",
        "--output",
        out_dir.path().join("forced_records.csv").to_str().unwrap(),
    ]);
    assert!(!output.status.success(), "expected failure, got success");
    assert!(
        stderr(&output).contains("Error: no SPEED-Bench results extracted."),
        "stderr: {}",
        stderr(&output)
    );

    // Auto names the resolved source per run and matches the golden.
    let auto = out_dir.path().join("auto.csv");
    let output = run_report(&[
        &artifacts,
        "--format",
        "csv",
        "--output",
        auto.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("acceptance from server"),
        "stderr: {}",
        stderr(&output)
    );
    assert_eq!(
        std::fs::read(&auto).expect("auto csv"),
        want,
        "auto csv diverges from the golden"
    );
}

#[test]
fn non_tty_table_never_truncates_wide_matrices() {
    let dir = tempfile::tempdir().expect("tempdir");
    let lines: Vec<String> = [
        "coding",
        "humanities",
        "math",
        "multilingual",
        "qa",
        "rag",
        "reasoning",
        "roleplay",
        "stem",
        "summarization",
        "writing",
    ]
    .iter()
    .map(|category| acceptance_record(json!({"source_kind": category}), 1, 2, 1))
    .collect();
    let run = write_run(
        dir.path(),
        "modelA-qualitative",
        &profile_json("modelA", "speed_bench_qualitative", &[]),
        Some(&lines),
        None,
    );

    // The piped (non-TTY) table must show every column, not truncate to the
    // terminal width.
    let output = run_report(&[run.to_str().unwrap(), "--format", "table"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let out = stdout(&output);
    for column in [
        "Model",
        "coding",
        "humanities",
        "math",
        "multilingual",
        "qa",
        "rag",
        "reasoning",
        "roleplay",
        "stem",
        "summarization",
        "writing",
        "Overall",
    ] {
        assert!(out.contains(column), "table missing {column}:\n{out}");
    }

    // The CSV of the same run carries all eleven qualitative columns in the
    // canonical order with the mean overall.
    let out_path = dir.path().join("wide.csv");
    let output = run_report(&[
        run.to_str().unwrap(),
        "--format",
        "csv",
        "--output",
        out_path.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let mut expected =
        "Model,coding,humanities,math,multilingual,qa,rag,reasoning,roleplay,stem,summarization,writing,Overall\r\nmodelA".to_string();
    expected.push_str(&",2.00".repeat(12));
    expected.push_str("\r\n");
    assert_eq!(
        std::fs::read(&out_path).expect("read csv"),
        expected.as_bytes().to_vec()
    );
}

// Port of upstream test_print_table_rich_branch_handles_missing_values:
// missing category cells render as "-" in the plain-text table.
#[test]
fn table_renders_missing_cells_as_dashes() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Two runs with disjoint categories: each row is missing the other's cell.
    let run_a = write_run(
        dir.path(),
        "modelA-coding",
        &profile_json("modelA", "speed_bench_coding", &[]),
        Some(&[acceptance_record(json!({"source_kind": "coding"}), 1, 2, 1)]),
        None,
    );
    let run_b = write_run(
        dir.path(),
        "modelB-math",
        &profile_json("modelB", "speed_bench_math", &[]),
        Some(&[acceptance_record(json!({"source_kind": "math"}), 1, 2, 1)]),
        None,
    );
    let output = run_report(&[
        run_a.to_str().unwrap(),
        run_b.to_str().unwrap(),
        "--format",
        "table",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let out = stdout(&output);
    let model_a_row = out
        .lines()
        .find(|line| line.contains("modelA"))
        .expect("modelA row");
    assert!(
        model_a_row.contains("2.00"),
        "modelA coding cell renders its value: {model_a_row}"
    );
    assert!(
        model_a_row.contains('-'),
        "modelA math cell renders '-' for the missing value: {model_a_row}"
    );
    let model_b_row = out
        .lines()
        .find(|line| line.contains("modelB"))
        .expect("modelB row");
    assert!(
        model_b_row.contains('-'),
        "modelB coding cell renders '-' for the missing value: {model_b_row}"
    );
}

#[test]
fn non_finite_server_cell_preserves_success_and_both_output_order() {
    let dir = tempfile::tempdir().expect("tempdir");
    let run = write_run(
        dir.path(),
        "overflow",
        &profile_json("m", "speed_bench_coding", &[]),
        None,
        Some(
            &json!({"metrics": {
                "vllm:spec_decode_num_accepted_tokens": {"series": [{"stats": {"total": 1e300}}]},
                "vllm:spec_decode_num_drafts": {"series": [{"stats": {"total": 1e-300}}]},
            }})
            .to_string(),
        ),
    );
    let out_path = dir.path().join("report.csv");
    std::fs::write(&out_path, "stale report").expect("seed output");
    let output = run_report(&[
        run.to_str().unwrap(),
        "--source",
        "server",
        "--format",
        "both",
        "--output",
        out_path.to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    assert_eq!(
        std::fs::read(&out_path).expect("csv"),
        b"Model,coding,Overall\r\nm,,\r\n"
    );
    let out = stdout(&output);
    let row = out
        .lines()
        .find(|line| line.split_whitespace().next() == Some("m"))
        .expect("model row");
    assert_eq!(row.split_whitespace().collect::<Vec<_>>(), ["m", "-", "-"]);
    assert!(
        out.find(row).unwrap() < out.find("CSV written to").unwrap(),
        "{out}"
    );
    let err = stderr(&output);
    let warning = format!(
        "Warning: {}: category coding: non-finite value suppressed; Overall covers finite categories only",
        run.display()
    );
    assert_eq!(err.matches(&warning).count(), 1, "{err}");
    assert!(!err.contains("no SPEED-Bench results extracted"), "{err}");
}

#[test]
fn accept_rate_overall_preserves_oracle_rounding_boundaries() {
    for (accepted_a, accepted_b, expected) in [(1, 8, "0.04"), (17, 54, "0.36"), (20, 89, "0.55")] {
        let dir = tempfile::tempdir().expect("tempdir");
        let run = write_run(
            dir.path(),
            "rates",
            &profile_json("m", "speed_bench_qualitative", &[]),
            Some(&[
                acceptance_record(json!({"source_kind": "coding"}), accepted_a, 100, 1),
                acceptance_record(json!({"source_kind": "math"}), accepted_b, 100, 1),
            ]),
            None,
        );
        let out_path = dir.path().join("report.csv");
        let output = run_report(&[
            run.to_str().unwrap(),
            "--source",
            "records",
            "--metric",
            "accept_rate",
            "--format",
            "csv",
            "--output",
            out_path.to_str().unwrap(),
        ]);
        assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
        let expected_csv = format!(
            "Model,coding,math,Overall\r\nm,{:.2},{:.2},{expected}\r\n",
            accepted_a as f64 / 100.0,
            accepted_b as f64 / 100.0
        );
        assert_eq!(
            std::fs::read(&out_path).expect("csv"),
            expected_csv.as_bytes()
        );
    }
}

/// `statistics.mean([0.036, 0.119, 0.37])` is exactly `0.175`, which the pinned
/// oracle prints as `0.17`. Dividing the already-rounded total instead prints
/// `0.18`, so this three-category row discriminates a double-rounded Overall.
#[test]
fn accept_rate_overall_rounds_three_categories_like_the_oracle() {
    let dir = tempfile::tempdir().expect("tempdir");
    let run = write_run(
        dir.path(),
        "rates",
        &profile_json("m", "speed_bench_qualitative", &[]),
        Some(&[
            acceptance_record(json!({"source_kind": "coding"}), 36, 1000, 1),
            acceptance_record(json!({"source_kind": "humanities"}), 119, 1000, 1),
            acceptance_record(json!({"source_kind": "math"}), 370, 1000, 1),
        ]),
        None,
    );
    let out_path = dir.path().join("report.csv");
    let output = run_report(&[
        run.to_str().unwrap(),
        "--source",
        "records",
        "--metric",
        "accept_rate",
        "--format",
        "csv",
        "--output",
        out_path.to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    assert_eq!(
        std::fs::read(&out_path).expect("csv"),
        b"Model,coding,humanities,math,Overall\r\nm,0.04,0.12,0.37,0.17\r\n".to_vec()
    );
}

#[test]
fn invalid_flags_fail_with_usage_errors() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let artifacts = format!("{dir}/tests/fixtures/speed_bench/artifacts/");
    for args in [
        vec![artifacts.as_str(), "--source", "bogus"],
        vec![artifacts.as_str(), "--metric", "bogus"],
        vec![artifacts.as_str(), "--format", "bogus"],
    ] {
        let output = run_report(&args);
        assert!(
            !output.status.success(),
            "expected failure for {args:?}, got success"
        );
        assert!(
            stderr(&output).contains("invalid --"),
            "stderr for {args:?}: {}",
            stderr(&output)
        );
    }
}

/// The oracle's cyclopts surface binds the positional PATHS list by
/// name as well; the native grammar accepts the same forms.
#[test]
fn named_paths_forms_match_positional_behavior() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let artifacts = format!("{dir}/tests/fixtures/speed_bench/artifacts/");
    let golden = format!("{dir}/tests/fixtures/speed_bench/golden.csv");
    let eq_form = format!("--paths={artifacts}");
    for args in [
        // Keyword form with a separate value.
        vec!["--paths", artifacts.as_str()],
        // Equals form.
        vec![eq_form.as_str()],
    ] {
        let out_dir = tempfile::tempdir().expect("tempdir");
        let out = out_dir.path().join("named.csv");
        let mut full: Vec<&str> = args.clone();
        full.extend(["--format", "csv", "--output", out.to_str().unwrap()]);
        let output = run_report(&full);
        assert!(
            output.status.success(),
            "expected success for {full:?}: {}",
            stderr(&output)
        );
        let got = std::fs::read(&out).expect("named-form csv");
        let want = std::fs::read(&golden).expect("golden csv");
        assert_eq!(got, want, "named --paths form must produce the golden CSV");
    }
}

/// `--empty-paths` binds PATHS empty explicitly; the report then
/// fails at runtime with the oracle's generic no-run-directories error
/// (exit 1), not an argv rejection. The `=true`/`=false` forms behave as the
/// oracle's cyclopts boolean: `=true` binds empty, `=false` is a no-op.
#[test]
fn empty_paths_binds_an_empty_list() {
    for args in [vec!["--empty-paths"], vec!["--empty-paths=true"]] {
        let output = run_report(&args);
        assert_eq!(output.status.code(), Some(1), "exit for {args:?}");
        assert_eq!(
            stderr(&output),
            "Error: no aiperf run directories found.\n",
            "stderr for {args:?}"
        );
    }
}

/// The oracle binds PATHS once and one value per `--paths`
/// occurrence; mixing named and positional forms (or values with
/// --empty-paths, or a value-less occurrence) is a usage rejection on both
/// engines.
#[test]
fn mixed_paths_forms_fail_with_usage_errors() {
    for args in [
        vec!["some-dir", "--paths", "other-dir"],
        vec!["--paths", "some-dir", "other-dir"],
        vec!["some-dir", "--empty-paths"],
        vec!["--paths", "other-dir", "--empty-paths"],
        vec!["--paths"],
        vec!["--paths", "some-dir", "--paths"],
    ] {
        let output = run_report(&args);
        assert!(
            !output.status.success(),
            "expected failure for {args:?}, got success"
        );
        let err = stderr(&output);
        assert!(
            err.contains("PATHS") || err.contains("--paths"),
            "stderr for {args:?}: {err}"
        );
    }
}
