// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! An unknown recorded-graph `datasetSamplingStrategy` must be refused end to end.
//!
//! The recorded-trace compilers (`dynamo_trace`, `aiperf_trace`, `tracelab`,
//! and the weka graph engine) read `synthesis.datasetSamplingStrategy` through
//! `graph_input::prepare_recorded_file`/`prepare_recorded_public`. An unknown
//! spelling is never silently coerced to `sequential`; it must fail the
//! run with an error naming the accepted values. The accepted spellings are
//! matched case/hyphen-insensitively, the same normalization the dataset-level
//! sampler registry applies, so this flag behaves alike for every dataset kind.
//!
//! `dynamo_trace` is used because it routes through the graph-input adapter on
//! the default engine; `weka_trace` defaults to the trajectory AgentX loader,
//! which owns its own path and never reaches this door. That trajectory path is covered
//! separately: it refuses an unknown spelling through the same
//! `GraphSamplingStrategy::parse` and discloses a known non-sequential strategy
//! as an accepted-but-ignored control (unit test
//! `legacy_weka_sampling_strategy_refuses_unknown_and_accepts_known` in
//! the engine crate's `runtime::online_execution` module).

use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::json;

/// One minimal `dynamo.request.trace.v1` request_end record; enough to reach
/// the recorded graph door without exercising replay timing.
fn write_dynamo_trace(path: &Path) {
    let record = json!({
        "schema": "dynamo.request.trace.v1",
        "event_type": "request_end",
        "event_time_unix_ms": 1_000_200,
        "event_source": "dynamo",
        "agent_context": {"session_id": "sampling-strategy"},
        "request": {
            "request_id": "request-0",
            "model": "recorded-model",
            "input_tokens": 16,
            "output_tokens": 1,
            "cached_tokens": 0,
            "request_received_ms": 1_000_000,
            "total_time_ms": 200,
            "ttft_ms": 100,
            "replay": {
                "trace_block_size": 16,
                "input_length": 16,
                "input_sequence_hashes": [123456789]
            }
        }
    });
    fs::write(
        path,
        serde_json::to_vec(&record).expect("encode dynamo record"),
    )
    .expect("write dynamo trace fixture");
}

/// A dry-run `dynamo_trace` replay carrying an authored `dataset.synthesis`
/// body line.
fn write_config(path: &Path, trace: &Path, artifact_dir: &Path, synthesis_body: &str) {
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
             \x20   type: file\n\
             \x20   path: {trace}\n\
             \x20   format: dynamo_trace\n\
             \x20   synthesis:\n\
             \x20     {synthesis_body}\n\
             \x20 phases:\n\
             \x20   type: concurrency\n\
             \x20   requests: 1\n\
             \x20   concurrency: 1\n\
             \x20 artifacts:\n\
             \x20   dir: {artifacts}\n",
            trace = trace.display(),
            artifacts = artifact_dir.display(),
        ),
    )
    .expect("write dynamo config fixture");
}

fn run_profile(synthesis_body: &str) -> std::process::Output {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("trace.jsonl");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_dynamo_trace(&trace);
    write_config(&config, &trace, &artifact_dir, synthesis_body);

    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
    ])
    .output()
    .expect("spawn aiperf profile --config")
}

#[test]
fn an_unknown_dataset_sampling_strategy_is_refused_end_to_end() {
    let output = run_profile("datasetSamplingStrategy: round_robin");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "an unknown recorded-graph strategy must fail the run\n{text}",
    );
    assert!(
        text.contains("unknown dataset_sampling_strategy")
            && text.contains("round_robin")
            && text.contains("shuffle"),
        "the refusal must name the value and the accepted set\n{text}",
    );
}

/// The refusal is scoped to unknown spellings: an accepted value still runs.
#[test]
fn an_accepted_dataset_sampling_strategy_still_resolves() {
    let output = run_profile("datasetSamplingStrategy: shuffle");
    assert!(
        output.status.success(),
        "shuffle must resolve on a recorded graph\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

/// Matching follows `normalize_ident` and the oracle's `_normalize_name`:
/// case folds, while a whitespace-padded spelling remains unknown.
#[test]
fn dataset_sampling_strategy_matches_case_but_refuses_whitespace_end_to_end() {
    let output = run_profile("datasetSamplingStrategy: Shuffle");
    assert!(
        output.status.success(),
        "a case variant of shuffle must resolve\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let output = run_profile("datasetSamplingStrategy: \" Shuffle \"");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success() && text.contains("unknown dataset_sampling_strategy"),
        "a whitespace-padded strategy must be refused\n{text}"
    );
}

/// The same dry-run `dynamo_trace` config without a `synthesis:` block, for the
/// argv-authored `--dataset-sampling-strategy` path.
fn write_config_without_synthesis(path: &Path, trace: &Path, artifact_dir: &Path) {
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
             \x20   type: file\n\
             \x20   path: {trace}\n\
             \x20   format: dynamo_trace\n\
             \x20 phases:\n\
             \x20   type: concurrency\n\
             \x20   requests: 1\n\
             \x20   concurrency: 1\n\
             \x20 artifacts:\n\
             \x20   dir: {artifacts}\n",
            trace = trace.display(),
            artifacts = artifact_dir.display(),
        ),
    )
    .expect("write dynamo config fixture");
}

/// A dry-run `dynamo_trace` replay with `--dataset-sampling-strategy <sampling>`
/// authored on argv (no `synthesis:` block in the config).
fn run_profile_argv(sampling: &str) -> std::process::Output {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("trace.jsonl");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_dynamo_trace(&trace);
    write_config_without_synthesis(&config, &trace, &artifact_dir);

    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
        "--dataset-sampling-strategy",
        sampling,
    ])
    .output()
    .expect("spawn aiperf profile --config --dataset-sampling-strategy")
}

/// The argv flag path must refuse an unknown value too. The three YAML tests
/// author `synthesis.datasetSamplingStrategy`; this drives
/// `--dataset-sampling-strategy`, which the dataset-level sampler validator
/// (`registry_validation.rs`, reached from `canonical_plan.rs`) rejects first —
/// the recorded-graph `GraphSamplingStrategy::parse` is never reached on this
/// path.
#[test]
fn an_unknown_dataset_sampling_strategy_flag_is_refused_end_to_end() {
    let output = run_profile_argv("round_robin");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "an unknown --dataset-sampling-strategy must fail the run\n{text}",
    );
    assert!(
        text.contains("round_robin"),
        "the refusal must name the authored value\n{text}",
    );
}

/// An accepted argv value still resolves, so the refusal is scoped to unknown
/// spellings on this path as well. `sequential` is the only value a recorded
/// graph can resolve: the flag also authors the dataset-level `sampling`, and
/// the recorded-graph door requires sequential root selection there.
#[test]
fn an_accepted_dataset_sampling_strategy_flag_still_resolves() {
    let output = run_profile_argv("sequential");
    assert!(
        output.status.success(),
        "an accepted --dataset-sampling-strategy must resolve\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

/// A minimal WEKA trace file. Its content is never parsed on the refusal path:
/// the guard runs before the trace load, so only the absolute `path` matters.
fn write_weka_trace(path: &Path) {
    fs::write(
        path,
        b"{\"id\":\"root\",\"models\":[\"m\"],\"requests\":[]}\n",
    )
    .expect("write weka trace fixture");
}

/// A dry-run `weka_trace` config authoring `synthesis.datasetSamplingStrategy`
/// on the default (trajectory) engine — no `replay_engine` selector.
fn write_weka_config(path: &Path, trace: &Path, artifact_dir: &Path, synthesis_body: &str) {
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
             \x20   type: file\n\
             \x20   path: {trace}\n\
             \x20   format: weka_trace\n\
             \x20   synthesis:\n\
             \x20     {synthesis_body}\n\
             \x20 phases:\n\
             \x20   type: concurrency\n\
             \x20   requests: 1\n\
             \x20   concurrency: 1\n\
             \x20 artifacts:\n\
             \x20   dir: {artifacts}\n",
            trace = trace.display(),
            artifacts = artifact_dir.display(),
        ),
    )
    .expect("write weka config fixture");
}

fn run_weka_profile(synthesis_body: &str) -> std::process::Output {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("trace.jsonl");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_weka_trace(&trace);
    write_weka_config(&config, &trace, &artifact_dir, synthesis_body);

    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
    ])
    .output()
    .expect("spawn aiperf profile --config")
}

/// The default `weka_trace` engine is the trajectory AgentX loader, which never
/// reads `synthesis.datasetSamplingStrategy`. An unknown spelling must still be
/// refused end to end rather than silently ignored, as on the recorded-graph doors.
#[test]
fn an_unknown_dataset_sampling_strategy_is_refused_on_the_trajectory_replay_engine() {
    let output = run_weka_profile("datasetSamplingStrategy: round_robin");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "an unknown trajectory-WEKA strategy must fail the run\n{text}",
    );
    assert!(
        text.contains("unknown dataset_sampling_strategy")
            && text.contains("round_robin")
            && text.contains("shuffle"),
        "the refusal must name the value and the accepted set\n{text}",
    );
}
