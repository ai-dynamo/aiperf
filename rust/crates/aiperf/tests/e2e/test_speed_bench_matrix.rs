// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-profile coverage for the SPEED-Bench per-category acceptance matrix:
//! a single profile run over a mixed-category SPEED-Bench file must stamp
//! every record with its row's category (`metadata.source_kind`) and
//! `aiperf speed-bench-report` must rebuild the per-category matrix from
//! those raw records byte-exactly. A second fixture run asserts the raw
//! request payloads carry the exact fixture prompt text alongside the
//! category on the same raw record.

use std::path::Path;
use std::process::Command;

use crate::common;
use common::*;

use serde_json::Value;

const CATEGORIES: &[&str] = &["coding", "math"];

/// One SPEED-Bench JSONL row honoring the loader's shape gate: a 32-char
/// `question_id`, a non-empty `category`, and at least one
/// `{role, content}` message.
fn speed_bench_row(question_id: &str, category: &str, content: &str) -> String {
    serde_json::json!({
        "question_id": question_id,
        "category": category,
        "messages": [{"role": "user", "content": content}],
    })
    .to_string()
}

fn write_multi_turn_dataset(path: &Path) {
    let rows = (0..4)
        .map(|index| {
            serde_json::json!({
                "question_id": format!("{index:032x}"),
                "category": "coding",
                "messages": [
                    {"role": "user", "content": format!("root {index} turn 0")},
                    {"role": "user", "content": format!("root {index} turn 1")},
                ],
            })
            .to_string()
        })
        .collect::<Vec<_>>();
    std::fs::write(path, rows.join("\n") + "\n").expect("write multi-turn suite dataset");
}

fn assert_exact_multi_turn_coverage(records: Vec<Value>, phase: &str, context: &str) {
    let profiling = records
        .iter()
        .filter(|record| {
            if phase == "profiling" {
                record["metadata"]["benchmark_phase"] == phase
            } else {
                record["metadata"]["phase_name"] == phase
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(profiling.len(), 8, "{context} must export every turn once");
    let prompts = profiling
        .into_iter()
        .map(|record| {
            record["payload"]["messages"]
                .as_array()
                .and_then(|messages| messages.last())
                .and_then(|message| message["content"].as_str())
                .unwrap_or_else(|| panic!("{context} record has no text prompt: {record:#?}"))
                .to_owned()
        })
        .collect::<std::collections::BTreeSet<_>>();
    let expected = (0..4)
        .flat_map(|root| (0..2).map(move |turn| format!("root {root} turn {turn}")))
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        prompts, expected,
        "{context} repeated, skipped, or substituted a root turn"
    );
}

#[tokio::test]
async fn implicit_full_pass_covers_every_multi_turn_root_after_warmup() {
    let h = AIPerfHarness::new().await;
    let dataset = h.artifact_path().join("qualitative.jsonl");
    write_multi_turn_dataset(&dataset);

    for strategy in ["sequential", "shuffle"] {
        let r = h.run_in(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
                 --input-file {} --custom-dataset-type speed_bench_qualitative \
                 --no-end-conversation-on-truncation \
                 --dataset-sampling-strategy {strategy} --random-seed 20261111 \
                 --warmup-request-count 1 --concurrency 1 --workers-max 1 \
                 --export-level raw --tokenizer builtin --no-gpu-telemetry \
                 --no-server-metrics --no-auto-plot --ui none",
                h.mock.url,
                dataset.display(),
            ),
            &format!("full_pass_{strategy}"),
        );
        assert!(r.success(), "{strategy} full pass failed: {}", r.stderr);
        let records = r.artifacts.raw_records();
        assert_exact_multi_turn_coverage(records, "profiling", strategy);

        let input = r.artifacts.json();
        let phase = input["input_config"]["phases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|phase| phase["name"] == "profiling")
            .unwrap();
        assert_eq!(phase["sessions"], "all");
        assert!(phase["requests"].is_null());
        let log = format!("{}{}", r.stdout, r.stderr);
        assert!(
            log.contains(
                "No stop condition given; running one full pass over every conversation in speed_bench_qualitative."
            ),
            "{log}"
        );
        assert!(
            log.contains(
                "Phase profiling: sessions=all, running one full pass over 4 conversations"
            ),
            "{log}"
        );
    }
}

#[tokio::test]
async fn agentx_full_pass_projects_resolved_session_count() {
    let h = AIPerfHarness::new().await;
    let dataset = h.artifact_path().join("qualitative.jsonl");
    write_multi_turn_dataset(&dataset);
    let r = h.run_in(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {} --custom-dataset-type speed_bench_qualitative \
             --no-end-conversation-on-truncation \
             --dataset-sampling-strategy sequential --random-seed 20261111 \
             --warmup-request-count 1 --concurrency 1 --workers-max 1 \
             --profile-artifact-contract agentx-1.0.12 \
             --export-level raw --tokenizer builtin --no-gpu-telemetry \
             --no-server-metrics --no-auto-plot --ui none",
            h.mock.url,
            dataset.display(),
        ),
        "agentx_full_pass",
    );
    assert!(r.success(), "AgentX full pass failed: {}", r.output());
    let selected = r.artifacts.json();
    assert_eq!(selected["schema_version"], "1.4");
    let phase = selected["input_config"]["phases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|phase| phase["name"] == "profiling")
        .unwrap();
    assert_eq!(phase["sessions"], 4);
    assert_eq!(
        selected["metadata"]["aiperf_native"]["input_config_residual"]["/phases/1/sessions"],
        "all"
    );
    assert_exact_multi_turn_coverage(r.artifacts.raw_records(), "profiling", "AgentX full pass");
    if let Some(path) = std::env::var_os("AIPERF_TEST_SELECTED_FULL_PASS_OUT") {
        std::fs::write(path, serde_json::to_vec_pretty(&selected).unwrap()).unwrap();
    }
}

#[tokio::test]
async fn scheduled_consecutive_full_passes_realign_after_each_other_across_seeds() {
    for seed in [0, 1, 7, 42] {
        let h = AIPerfHarness::new().await;
        let directory = tempfile::tempdir().unwrap();
        let dataset = directory.path().join("qualitative.jsonl");
        write_multi_turn_dataset(&dataset);
        let config = format!(
            "schemaVersion: \"2.0\"\nrandomSeed: {seed}\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    url: {}/v1/chat/completions\n    type: chat\n    streaming: true\n  dataset:\n    type: file\n    path: {}\n    format: speed_bench_qualitative\n    sampling: shuffle\n    end_conversation_on_truncation: false\n  phases:\n    - name: warmup\n      kind: warmup\n      exclude_from_results: true\n      type: concurrency\n      concurrency: 1\n      requests: 1\n    - name: first\n      kind: profiling\n      type: concurrency\n      concurrency: 1\n      sessions: \"all\"\n    - name: second\n      kind: profiling\n      type: concurrency\n      concurrency: 1\n      sessions: \"all\"\n",
            h.mock.url,
            dataset.display()
        );
        let path = directory.path().join("scheduled-full-pass.yaml");
        std::fs::write(&path, config).unwrap();
        let r = h.run_in(
            &format!("--config {} --export-level raw", path.display()),
            &format!("scheduled_consecutive_full_pass_{seed}"),
        );
        assert!(
            r.success(),
            "seed {seed} consecutive full pass failed: {}",
            r.output()
        );
        for phase in ["first", "second"] {
            assert_exact_multi_turn_coverage(
                r.artifacts.raw_records(),
                phase,
                &format!("seed {seed} phase {phase}"),
            );
        }
    }
}

#[tokio::test]
async fn distributed_full_pass_partitions_every_root_after_warmup() {
    let h = AIPerfHarness::new().await;
    let dataset = h.artifact_path().join("qualitative.jsonl");
    write_multi_turn_dataset(&dataset);

    for (strategy, dispatch) in [
        ("sequential", "independent"),
        ("sequential", "centralized"),
        ("shuffle", "independent"),
        ("shuffle", "centralized"),
    ] {
        let r = h.run_in(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
                 --input-file {} --custom-dataset-type speed_bench_qualitative \
                 --no-end-conversation-on-truncation \
                 --dataset-sampling-strategy {strategy} --random-seed 20261111 \
                 --num-warmup-sessions 3 --warmup-concurrency 3 --concurrency 3 --worker-groups 3 --workers-max 3 \
                 --dispatch {dispatch} --export-level raw --tokenizer builtin --no-gpu-telemetry \
                 --no-server-metrics --no-auto-plot --ui none",
                h.mock.url,
                dataset.display(),
            ),
            &format!("distributed_full_pass_{strategy}_{dispatch}"),
        );
        assert!(
            r.success(),
            "distributed {strategy} {dispatch} failed: {}",
            r.output()
        );
        assert!(
            r.artifacts
                .find_file("**/distributed-heartbeat.json")
                .is_some(),
            "the three-group run must execute through the distributed controller"
        );
        let output = r.output();
        match dispatch {
            "centralized" => assert!(
                output.contains("controller-owned routing: this controller issues every credit")
                    && output.contains(
                        "executing controller-issued credits instead of an autonomous phase loop",
                    ),
                "centralized run lacks controller routing evidence: {output}"
            ),
            "independent" => assert!(
                output.contains("run_kind=\"scheduled\" routing=\"autonomous\""),
                "independent run lacks durable autonomous-routing evidence: {output}"
            ),
            _ => unreachable!(),
        }
        assert_exact_multi_turn_coverage(
            r.artifacts.raw_records(),
            "profiling",
            &format!("distributed {strategy} {dispatch}"),
        );
    }
}

#[tokio::test]
async fn implicit_full_pass_refuses_random_sampling() {
    let h = AIPerfHarness::new().await;
    let dataset = h.artifact_path().join("qualitative.jsonl");
    write_multi_turn_dataset(&dataset);

    for (strategy, label) in [("random", "lowercase"), ("Random", "mixed")] {
        let r = h.run_in(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
                 --input-file {} --custom-dataset-type speed_bench_qualitative \
                 --dataset-sampling-strategy '{strategy}' --concurrency 1 --workers-max 1 \
                 --tokenizer builtin --no-gpu-telemetry --no-server-metrics \
                 --no-auto-plot --ui none",
                h.mock.url,
                dataset.display(),
            ),
            &format!("full_pass_random_refusal_{label}"),
        );
        assert!(
            !r.success(),
            "{strategy:?} full pass must fail closed: {}",
            r.output()
        );
        let log = format!("{}{}", r.stdout, r.stderr);
        assert!(
            log.contains("Random sampling") && log.contains("sequential or shuffle"),
            "{strategy:?}: {log}"
        );
    }
}

fn write_dataset(path: &Path) {
    let mut rows = Vec::new();
    for (index, category) in CATEGORIES.iter().enumerate() {
        for n in 0..2 {
            let question_id = format!("{:032x}", index * 2 + n);
            rows.push(speed_bench_row(
                &question_id,
                category,
                &format!("{category} prompt {n}"),
            ));
        }
    }
    std::fs::write(path, rows.join("\n") + "\n").expect("write dataset");
}

fn run_config(url: &str, dataset: &Path) -> String {
    format!(
        r#"schemaVersion: "2.0"

benchmark:
  model: test-model
  endpoint:
    url: {url}
    type: chat
    streaming: true
    extra:
      return_spec_tokens_details: true
  datasets:
    - type: file
      name: speed_bench
      path: {dataset}
      format: speed_bench
  phases:
    - name: profiling
      type: concurrency
      requests: 4
      concurrency: 1
"#,
        url = url,
        dataset = dataset.display(),
    )
}

/// Sequential sampling variant: every fixture row is issued exactly once, so
/// the raw records must reproduce the full (category, prompt) fixture set.
fn run_config_sequential(url: &str, dataset: &Path) -> String {
    format!(
        r#"schemaVersion: "2.0"

benchmark:
  model: test-model
  endpoint:
    url: {url}
    type: chat
    streaming: true
  datasets:
    - type: file
      name: speed_bench
      path: {dataset}
      format: speed_bench
      sampling: sequential
  phases:
    - name: profiling
      type: concurrency
      requests: 4
      concurrency: 1
"#,
        url = url,
        dataset = dataset.display(),
    )
}

/// Token-weighted acceptance from the raw records, computed independently of
/// the report binary: `1 + sum(accepted) / sum(steps)` per category.
fn fold_acceptance_lengths(records: &[Value]) -> Vec<(String, f64)> {
    let mut accepted: std::collections::BTreeMap<String, (u64, u64)> = Default::default();
    for record in records {
        let spec = &record["spec_decode_acceptance"];
        assert_eq!(spec["engine"], "sglang");
        let category = record["metadata"]["source_kind"]
            .as_str()
            .expect("record metadata.source_kind")
            .to_string();
        let entry = accepted.entry(category).or_default();
        entry.0 += spec["num_accepted_draft_tokens"]
            .as_u64()
            .expect("accepted");
        entry.1 += spec["num_spec_steps"].as_u64().expect("steps");
    }
    accepted
        .into_iter()
        .map(|(category, (accepted, steps))| (category, 1.0 + accepted as f64 / steps as f64))
        .collect()
}

#[tokio::test]
async fn single_mixed_run_produces_the_full_category_matrix() {
    let mut config = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..Default::default()
    };
    config.spec_decode_enabled = true;
    config.spec_decode_flavor = aiperf_mock_server::config::SpecDecodeFlavor::Sglang;
    let h = AIPerfHarness::new_with(config).await;

    let input_dir = tempfile::TempDir::new().expect("input tempdir");
    let dataset = input_dir.path().join("qualitative.jsonl");
    write_dataset(&dataset);
    let config_path = input_dir.path().join("speed_bench_matrix.yaml");
    std::fs::write(&config_path, run_config(&h.mock.url, &dataset)).expect("write config");

    let result = h.run_timeout(
        &format!(
            "--config {} --workers-max 1 --export-level raw --ui none --tokenizer builtin",
            config_path.display()
        ),
        900,
    );
    assert!(
        result.success(),
        "aiperf profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), 4, "one record per request");
    for record in &records {
        let kind = record["metadata"]["source_kind"]
            .as_str()
            .expect("every record carries metadata.source_kind");
        assert!(
            CATEGORIES.contains(&kind),
            "unexpected source_kind {kind:?}"
        );
    }

    // The report binary consumes the run directory the profile just wrote.
    let run_dir = result
        .artifacts
        .find_file("**/profile_export.jsonl")
        .expect("profile_export.jsonl")
        .parent()
        .expect("run dir")
        .to_path_buf();

    // The run above authored plain `format: speed_bench` -- the only selector
    // the native dataset loader resolves today. `speed-bench-report`'s
    // category gate (matching upstream) requires a recognized
    // `speed_bench_`/`spec_al_` prefix with a non-empty suffix
    // (`extract_category` in `aiperf::speed_bench`), so a plain
    // `speed_bench` run is skipped before its records are read. Upstream
    // registers `speed_bench_<category>` loader selectors whose exported
    // profile JSON carries the suffixed format; natively those selectors fail
    // LoaderNotFound through the exact-match registry
    // (aiperf_workloads::dataset::loaders::registry).
    // Rewrite the exported selector to its suffixed form, standing in for that
    // registration. The per-category split
    // under test is driven by each record's own `metadata.source_kind`, not by
    // this run-level fallback, so the records-path behavior stays faithful.
    let profile_path = run_dir.join("profile_export_aiperf.json");
    let mut profile: Value =
        serde_json::from_slice(&std::fs::read(&profile_path).expect("read profile export"))
            .expect("parse profile export");
    let datasets = profile
        .pointer_mut("/input_config/datasets")
        .and_then(Value::as_array_mut)
        .expect("profile export carries input_config.datasets");
    let format = datasets
        .iter_mut()
        .find_map(|entry| entry.get_mut("format"))
        .expect("file dataset serializes a format selector");
    assert_eq!(
        format.as_str(),
        Some("speed_bench"),
        "run authored plain speed_bench"
    );
    *format = Value::String("speed_bench_qualitative".to_string());
    std::fs::write(
        &profile_path,
        serde_json::to_vec_pretty(&profile).expect("serialize profile export"),
    )
    .expect("rewrite profile export selector");

    let out_csv = input_dir.path().join("matrix.csv");
    let report = Command::new(exec_binary())
        .args([
            "speed-bench-report",
            run_dir.to_str().unwrap(),
            "--format",
            "csv",
            "--source",
            "auto",
            "--output",
            out_csv.to_str().unwrap(),
        ])
        .output()
        .expect("run speed-bench-report");
    assert!(
        report.status.success(),
        "speed-bench-report failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&report.stdout),
        String::from_utf8_lossy(&report.stderr)
    );
    let report_stderr = String::from_utf8(report.stderr).expect("utf8 stderr");
    assert!(
        report_stderr.contains("acceptance from records"),
        "stderr missing provenance: {report_stderr}"
    );

    // The expected matrix is folded from the same raw records the report read.
    let expected = fold_acceptance_lengths(&records);
    assert_eq!(expected.len(), 2, "both categories present");
    let mut want = "Model,coding,math,Overall\r\n".to_string();
    let values: Vec<f64> = expected.iter().map(|(_, v)| *v).collect();
    // There are exactly two category values. The overflow-safe midpoint is an
    // independent expectation, not a copy of the report's summation algorithm.
    let overall = values[0].midpoint(values[1]);
    want.push_str("test-model");
    for value in &values {
        want.push_str(&format!(",{value:.2}"));
    }
    want.push_str(&format!(",{overall:.2}\r\n"));

    let got = std::fs::read(&out_csv).expect("read matrix csv");
    assert_eq!(
        got,
        want.as_bytes().to_vec(),
        "matrix csv diverges from the record-folded expectation"
    );
}

/// Offline fixture asserting raw request text AND category in records: a
/// sequentially sampled SPEED-Bench file run must stamp every record with its
/// row's category and issue that row's exact prompt text as the raw request
/// payload.
#[tokio::test]
async fn raw_records_carry_exact_prompt_text_and_category() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..Default::default()
    })
    .await;

    let input_dir = tempfile::TempDir::new().expect("input tempdir");
    let dataset = input_dir.path().join("qualitative.jsonl");
    write_dataset(&dataset);
    let config_path = input_dir.path().join("speed_bench_raw.yaml");
    std::fs::write(&config_path, run_config_sequential(&h.mock.url, &dataset))
        .expect("write config");

    let result = h.run_timeout(
        &format!(
            "--config {} --workers-max 1 --export-level raw --ui none --tokenizer builtin",
            config_path.display()
        ),
        900,
    );
    assert!(
        result.success(),
        "aiperf profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let expected: std::collections::BTreeSet<(String, String)> = CATEGORIES
        .iter()
        .flat_map(|category| {
            (0..2).map(move |n| (category.to_string(), format!("{category} prompt {n}")))
        })
        .collect();

    // Category in the folded records.
    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), 4, "one record per request");
    for record in &records {
        let kind = record["metadata"]["source_kind"]
            .as_str()
            .expect("every record carries metadata.source_kind");
        assert!(
            CATEGORIES.contains(&kind),
            "unexpected source_kind {kind:?}"
        );
    }

    // Raw request text AND category on the same raw record.
    let raw = result.artifacts.raw_records();
    assert_eq!(raw.len(), 4, "one raw record per request");
    let mut seen = std::collections::BTreeSet::new();
    for record in &raw {
        let category = record["metadata"]["source_kind"]
            .as_str()
            .expect("raw record metadata.source_kind")
            .to_string();
        let messages = record["payload"]["messages"]
            .as_array()
            .expect("raw request payload carries chat messages");
        let mut prompt = None;
        for message in messages {
            if message["role"].as_str() != Some("user") {
                continue;
            }
            let text = message["content"]
                .as_str()
                .expect("user message content is plain text");
            assert!(
                text.starts_with(&format!("{category} prompt ")),
                "request text {text:?} does not match its record category {category:?}"
            );
            prompt = Some(text.to_string());
        }
        seen.insert((category, prompt.expect("one user prompt per request")));
    }
    assert_eq!(
        seen, expected,
        "sequential sampling must issue every fixture row exactly once"
    );
}
