// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local Parquet dataset input through the native CLI.
//!
//! The oracle reads local Parquet through `common/record_files.py::iter_records`,
//! which every file-backed loader shares, so a `.parquet` `--input-file` is the
//! same benchmark as its JSONL twin. These journeys pin the product surface the
//! unit suites cannot: the plan-time timing probes (`fixed_schedule` and the
//! flags-only trace auto-promotion) decode the Parquet first record, the run
//! replays the authored timestamps, and the dispatched bodies carry the
//! dataset's own prompts.

use std::sync::Arc;

use crate::common;
use common::*;

use parquet::data_type::{ByteArray, ByteArrayType, DoubleType, Int64Type};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use serde_json::{Value, json};

/// One column's values for a single-row-group fixture.
enum Column<'a> {
    /// A `REQUIRED BYTE_ARRAY (UTF8)` column.
    Text(&'a [&'a str]),
    /// A `REQUIRED INT64` column.
    Int(&'a [i64]),
    /// A `REQUIRED DOUBLE` column.
    Double(&'a [f64]),
    /// A nested UTF8 leaf with explicit definition and repetition levels.
    NestedText {
        values: &'a [&'a str],
        definitions: &'a [i16],
        repetitions: Option<&'a [i16]>,
    },
}

/// Write a single-row-group Parquet file; `columns` are written in schema order.
fn write_parquet(path: &std::path::Path, message: &str, columns: &[Column<'_>]) {
    let schema = Arc::new(parse_message_type(message).unwrap());
    let mut bytes = Vec::new();
    {
        let mut writer = SerializedFileWriter::new(&mut bytes, schema, Default::default()).unwrap();
        let mut group = writer.next_row_group().unwrap();
        for column in columns {
            write_column(&mut group, column);
        }
        group.close().unwrap();
        writer.close().unwrap();
    }
    std::fs::write(path, &bytes).unwrap();
}

fn write_column(
    group: &mut parquet::file::writer::SerializedRowGroupWriter<'_, &mut Vec<u8>>,
    column: &Column<'_>,
) {
    let mut writer = group.next_column().unwrap().unwrap();
    match column {
        Column::Text(values) => {
            let values: Vec<ByteArray> = values
                .iter()
                .map(|value| ByteArray::from(value.as_bytes().to_vec()))
                .collect();
            writer
                .typed::<ByteArrayType>()
                .write_batch(&values, None, None)
                .unwrap();
        }
        Column::Int(values) => {
            writer
                .typed::<Int64Type>()
                .write_batch(values, None, None)
                .unwrap();
        }
        Column::Double(values) => {
            writer
                .typed::<DoubleType>()
                .write_batch(values, None, None)
                .unwrap();
        }
        Column::NestedText {
            values,
            definitions,
            repetitions,
        } => {
            let values: Vec<ByteArray> = values
                .iter()
                .map(|value| ByteArray::from(value.as_bytes().to_vec()))
                .collect();
            writer
                .typed::<ByteArrayType>()
                .write_batch(&values, Some(definitions), *repetitions)
                .unwrap();
        }
    }
    writer.close().unwrap();
}

/// A real GROUP and LIST<STRUCT> fixture must cross the CLI, dataset reader,
/// request composition, and artifact projection without restoring null keys.
#[tokio::test]
async fn nested_parquet_null_keys_are_absent_from_dispatch_and_inputs() {
    let h = AIPerfHarness::new().await;
    let path = h.artifact_path().join("nested.parquet");
    write_parquet(
        &path,
        "message schema {
            REQUIRED BYTE_ARRAY text (UTF8);
            REQUIRED INT64 output_length;
            REQUIRED GROUP extra {
                REQUIRED GROUP vendor {
                    REQUIRED BYTE_ARRAY kept (UTF8);
                    OPTIONAL BYTE_ARRAY omitted (UTF8);
                    REQUIRED GROUP all_null { OPTIONAL BYTE_ARRAY absent (UTF8); }
                    REQUIRED GROUP items (LIST) {
                        REPEATED GROUP list {
                            OPTIONAL GROUP element {
                                OPTIONAL BYTE_ARRAY kept (UTF8);
                                OPTIONAL BYTE_ARRAY omitted (UTF8);
                            }
                        }
                    }
                }
            }
        }",
        &[
            Column::Text(&["nested parquet prompt"]),
            Column::Int(&[7]),
            Column::Text(&["group-kept"]),
            Column::NestedText {
                values: &[],
                definitions: &[0],
                repetitions: None,
            },
            Column::NestedText {
                values: &[],
                definitions: &[0],
                repetitions: None,
            },
            // LIST has three entries: a populated struct, a null element,
            // and a present all-null struct. Levels 3/2/1 distinguish a
            // defined leaf, a null leaf, and a null element respectively.
            Column::NestedText {
                values: &["list-kept"],
                definitions: &[3, 1, 2],
                repetitions: Some(&[0, 1, 1]),
            },
            Column::NestedText {
                values: &[],
                definitions: &[2, 1, 2],
                repetitions: Some(&[0, 1, 1]),
            },
        ],
    );
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {} --custom-dataset-type single_turn \
             --request-count 1 --concurrency 1 --workers-max 1 \
             --random-seed 42 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
            path.display()
        ),
        120,
    );
    assert!(r.success(), "nested Parquet run failed: {}", r.stderr);
    let expected = serde_json::json!({
        "kept": "group-kept",
        "all_null": {},
        "items": [{"kept": "list-kept"}, null, {}],
    });
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 1);
    assert_eq!(raw[0]["payload"]["vendor"], expected);
    let inputs = r.artifacts.inputs();
    let sessions = inputs["data"].as_array().expect("inputs data array");
    assert_eq!(sessions.len(), 1);
    let payloads = sessions[0]["payloads"]
        .as_array()
        .expect("session payloads");
    assert_eq!(payloads.len(), 1);
    assert_eq!(payloads[0]["vendor"], expected);
}

/// Dispatched `request_start_monotonic_ns` values, ascending. The raw record
/// stream carries the dispatch metadata.
fn request_starts(records: &[Value]) -> Vec<i64> {
    let mut starts: Vec<i64> = records
        .iter()
        .map(|record| {
            record
                .get("metadata")
                .and_then(|metadata| metadata.get("request_start_monotonic_ns"))
                .and_then(Value::as_i64)
                .unwrap_or_else(|| panic!("record carries no request start: {record}"))
        })
        .collect();
    starts.sort_unstable();
    starts
}

/// A Parquet `single_turn` dataset replays its authored fixed-schedule
/// timestamps: every row carries `timestamp`.
#[tokio::test]
async fn single_turn_parquet_dataset_replays_authored_fixed_schedule_timestamps() {
    let h = AIPerfHarness::new().await;
    let path = h.artifact_path().join("prompts.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); REQUIRED INT64 timestamp; }",
        &[
            Column::Text(&["alpha", "beta", "gamma"]),
            Column::Int(&[0, 1_000, 2_000]),
        ],
    );

    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type single_turn --fixed-schedule \
             --request-count 3 --workers-max 1 --random-seed 42 --tokenizer builtin \
             --export-level raw --ui simple",
            h.mock.url,
            path.display()
        ),
        300,
    );
    assert!(
        r.success(),
        "parquet fixed-schedule run failed: {}",
        r.stderr
    );

    let raw = r.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        3,
        "one dispatch per Parquet row; got {}",
        raw.len()
    );
    let prompts: Vec<String> = raw
        .iter()
        .map(|record| {
            record["payload"]["messages"][0]["content"]
                .as_str()
                .unwrap_or_else(|| panic!("dispatched prompt is text: {record}"))
                .to_owned()
        })
        .collect();
    for expected in ["alpha", "beta", "gamma"] {
        assert!(
            prompts.iter().any(|prompt| prompt.contains(expected)),
            "row {expected:?} reached the wire; prompts: {prompts:?}"
        );
    }

    // The authored timestamps span 2 s; starts are monotonic and the observed
    // span only grows under load, so the bound is load-safe.
    let starts = request_starts(&raw);
    assert_eq!(starts.len(), 3, "one processed record per row");
    let span_ns = starts[starts.len() - 1] - starts[0];
    assert!(
        span_ns >= 1_500_000_000,
        "fixed-schedule replay must span the authored 2 s; observed {span_ns} ns: {starts:?}"
    );
}

/// Incompatible auto-detected loaders warn once per selected loader and name
/// the ignored replay option, exactly as the oracle's resolver does. They do
/// not refuse an otherwise valid single-turn run.
#[tokio::test]
async fn auto_detected_single_turn_warns_once_for_ignored_baseten_options() {
    for (case, flag, ignored) in [
        ("replay-speedup", "--replay-speedup 4", "replay_speedup"),
        (
            "no-force-min-tokens",
            "--no-force-min-tokens",
            "force_min_tokens",
        ),
        ("open-loop-strict", "--open-loop-strict", "open_loop_strict"),
        (
            "open-loop-strict-and-replay",
            "--open-loop-strict --open-loop-replay",
            "open_loop_replay, open_loop_strict",
        ),
    ] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            workers: 8,
            no_tokenizer: true,
            request_capture_capacity: 8,
            ..MockServerConfig::default()
        })
        .await;
        let input = write_jsonl(
            h.artifact_path(),
            "ordinary-single-turn.jsonl",
            &[json!({"text":"hello"})],
        );
        let result = h.run_in(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
                 --input-file {} --request-count 1 --workers-max 1 --random-seed 42 \
                 --tokenizer builtin --ui simple {flag}",
                h.mock.url,
                input.display()
            ),
            case,
        );
        assert!(result.success(), "{case}: {}", result.output());
        let output = result.output();
        assert_eq!(
            output
                .matches("baseten_trace-only replay option(s)")
                .count(),
            1,
            "{case}: expected exactly one incompatible-loader warning: {output}"
        );
        assert!(
            output.contains("resolved to single_turn"),
            "{case}: {output}"
        );
        assert!(
            output.contains(&format!("replay option(s): {ignored}.")),
            "{case}: the warning must name exactly the explicitly authored fields: {output}"
        );
        let captures: Vec<_> = h
            .mock
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| {
                capture.route == "/v1/chat/completions"
                    && String::from_utf8_lossy(&capture.body).contains("hello")
            })
            .collect();
        assert_eq!(captures.len(), 1, "{case}: {captures:?}");
    }
}

/// A Parquet `bailian_trace` whose first row carries `timestamp` promotes to
/// fixed-schedule replay without `--fixed-schedule` and without an authored
/// `--request-count`. Before the probe decoded Parquet, the run aborted with a
/// timestamp-parse error.
#[tokio::test]
async fn bailian_parquet_trace_promotes_without_the_fixed_schedule_flag() {
    let h = AIPerfHarness::new().await;
    let path = h.artifact_path().join("trace.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED INT64 chat_id; REQUIRED DOUBLE timestamp; \
         REQUIRED INT64 input_length; REQUIRED INT64 output_length; }",
        &[
            Column::Int(&[1001, 1002, 1003]),
            Column::Double(&[0.0, 1.0, 2.0]),
            Column::Int(&[60, 76, 92]),
            Column::Int(&[8, 8, 8]),
        ],
    );

    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type bailian_trace \
             --workers-max 1 --random-seed 42 --tokenizer builtin \
             --export-level raw --ui simple",
            h.mock.url,
            path.display()
        ),
        300,
    );
    assert!(
        r.success(),
        "parquet bailian trace run failed: {}",
        r.stderr
    );

    let raw = r.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        3,
        "promotion replays every trace row with no authored request count; got {}",
        raw.len()
    );
    let caps: Vec<i64> = raw
        .iter()
        .map(|record| {
            record["payload"]["max_completion_tokens"]
                .as_i64()
                .or_else(|| record["payload"]["max_tokens"].as_i64())
                .unwrap_or_else(|| panic!("dispatched payload carries an output cap: {record}"))
        })
        .collect();
    assert_eq!(
        caps,
        vec![8, 8, 8],
        "each row's output cap reaches the wire"
    );

    let starts = request_starts(&raw);
    assert_eq!(starts.len(), 3);
    let span_ns = starts[starts.len() - 1] - starts[0];
    assert!(
        span_ns >= 1_500_000_000,
        "promoted fixed-schedule replay must span the authored 2 s; observed {span_ns} ns: {starts:?}"
    );
}

/// The loader-owned collision guard also applies when Parquet schema detection,
/// rather than `--custom-dataset-type`, selects `baseten_trace`. The opt-out
/// positive control sends the authored value through the real native binary.
#[tokio::test]
async fn auto_detected_baseten_rejects_or_opts_out_of_extra_input_collisions() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 8,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let path = h.artifact_path().join("baseten-auto.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED INT64 timestamp_start_unix_ms; \
         REQUIRED BYTE_ARRAY prompt (UTF8); REQUIRED INT64 input_tokens; \
         REQUIRED INT64 output_tokens; }",
        &[
            Column::Int(&[0]),
            Column::Text(&["hello"]),
            Column::Int(&[4]),
            Column::Int(&[3]),
        ],
    );
    let common = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --request-count 1 --workers-max 1 --random-seed 42 \
         --tokenizer builtin --extra-inputs min_tokens:7 --ui simple",
        h.mock.url,
        path.display()
    );
    let refused = h.run_timeout(&common, 120);
    assert_ne!(refused.exit_code, 0, "output:\n{}", refused.output());
    let refusal_output = refused.output();
    assert!(
        refusal_output.contains(
            "--extra-inputs min_tokens is overwritten per-turn by the baseten_trace loader; \
             pass --no-force-min-tokens to send your value instead"
        ),
        "the auto-detected loader names the oracle collision remedy; output:\n{refusal_output}"
    );
    let colliding_dispatches: Vec<_> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| {
            capture.route == "/v1/chat/completions"
                && String::from_utf8_lossy(&capture.body).contains("hello")
        })
        .collect();
    assert!(
        colliding_dispatches.is_empty(),
        "a colliding auto-detected trace dispatched inference: {colliding_dispatches:?}"
    );

    let accepted = h.run_timeout(&format!("{common} --no-force-min-tokens"), 120);
    assert!(
        accepted.success(),
        "the explicit opt-out must preserve the authored extra: {}",
        accepted.stderr
    );
    let captures = h.mock.state.request_captures();
    let inference: Vec<_> = captures
        .iter()
        .filter(|capture| {
            capture.route == "/v1/chat/completions"
                && String::from_utf8_lossy(&capture.body).contains("hello")
        })
        .collect();
    assert_eq!(
        inference.len(),
        1,
        "accepted output:\n{}\ncaptured routes: {:?}",
        accepted.output(),
        captures
            .iter()
            .map(|capture| capture.route.as_str())
            .collect::<Vec<_>>()
    );
    let body: serde_json::Value =
        serde_json::from_slice(&inference[0].body).expect("captured chat body");
    assert_eq!(body["min_tokens"], serde_json::json!(7));
}

/// A directory of Parquet shards is Parquet input, so a flags-only
/// `bailian_trace` pointed at one must promote exactly like the single-file
/// case: same request count, same authored 2 s span. A plan probe that checked
/// `is_file` ahead of the Parquet branch would resolve the shard directory to
/// concurrency mode — recorded timing dropped and the request count re-sampled
/// — with no error.
#[tokio::test]
async fn bailian_parquet_shard_directory_promotes_without_the_fixed_schedule_flag() {
    let h = AIPerfHarness::new().await;
    let directory = h.artifact_path().join("trace-shards");
    std::fs::create_dir_all(&directory).unwrap();
    write_parquet(
        &directory.join("train-00000-of-00001.parquet"),
        "message schema { REQUIRED INT64 chat_id; REQUIRED DOUBLE timestamp; \
         REQUIRED INT64 input_length; REQUIRED INT64 output_length; }",
        &[
            Column::Int(&[1001, 1002, 1003]),
            Column::Double(&[0.0, 1.0, 2.0]),
            Column::Int(&[60, 76, 92]),
            Column::Int(&[8, 8, 8]),
        ],
    );

    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type bailian_trace \
             --workers-max 1 --random-seed 42 --tokenizer builtin \
             --export-level raw --ui simple",
            h.mock.url,
            directory.display()
        ),
        300,
    );
    assert!(
        r.success(),
        "parquet bailian shard-directory run failed: {}",
        r.stderr
    );

    let raw = r.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        3,
        "promotion replays every trace row with no authored request count; got {}",
        raw.len()
    );
    let caps: Vec<i64> = raw
        .iter()
        .map(|record| {
            record["payload"]["max_completion_tokens"]
                .as_i64()
                .or_else(|| record["payload"]["max_tokens"].as_i64())
                .unwrap_or_else(|| panic!("dispatched payload carries an output cap: {record}"))
        })
        .collect();
    assert_eq!(
        caps,
        vec![8, 8, 8],
        "each row's output cap reaches the wire"
    );

    let starts = request_starts(&raw);
    assert_eq!(starts.len(), 3);
    let span_ns = starts[starts.len() - 1] - starts[0];
    assert!(
        span_ns >= 1_500_000_000,
        "promoted fixed-schedule replay must span the authored 2 s; observed {span_ns} ns: {starts:?}"
    );
}

/// A directory of Parquet shards is one dataset: the plan probe and the engine
/// reader both select the `train` split and compose every shard's rows.
#[tokio::test]
async fn a_parquet_shard_directory_composes_every_train_shard() {
    let h = AIPerfHarness::new().await;
    let directory = h.artifact_path().join("shards");
    std::fs::create_dir_all(&directory).unwrap();
    write_parquet(
        &directory.join("train-00000-of-00002.parquet"),
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); REQUIRED INT64 timestamp; }",
        &[Column::Text(&["alpha"]), Column::Int(&[0])],
    );
    write_parquet(
        &directory.join("train-00001-of-00002.parquet"),
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); REQUIRED INT64 timestamp; }",
        &[Column::Text(&["beta"]), Column::Int(&[1_000])],
    );
    // A non-train split beside them is not read.
    write_parquet(
        &directory.join("test-00000-of-00001.parquet"),
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); REQUIRED INT64 timestamp; }",
        &[Column::Text(&["gamma"]), Column::Int(&[2_000])],
    );

    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type single_turn --fixed-schedule \
             --request-count 2 --workers-max 1 --random-seed 42 --tokenizer builtin \
             --export-level raw --ui simple",
            h.mock.url,
            directory.display()
        ),
        300,
    );
    assert!(
        r.success(),
        "parquet shard-directory run failed: {}",
        r.stderr
    );

    let raw = r.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        2,
        "one dispatch per row across the two train shards; got {}",
        raw.len()
    );
    let prompts: Vec<String> = raw
        .iter()
        .map(|record| {
            record["payload"]["messages"][0]["content"]
                .as_str()
                .unwrap_or_else(|| panic!("dispatched prompt is text: {record}"))
                .to_owned()
        })
        .collect();
    for expected in ["alpha", "beta"] {
        assert!(
            prompts.iter().any(|prompt| prompt.contains(expected)),
            "train shard row {expected:?} reached the wire; prompts: {prompts:?}"
        );
    }
    assert!(
        !prompts.iter().any(|prompt| prompt.contains("gamma")),
        "the test split is not read; prompts: {prompts:?}"
    );
}

/// A symlinked Parquet input is refused at plan time rather than silently
/// losing promotion: planning must not degrade to "no timing" for a path
/// ingestion would follow.
#[cfg(unix)]
#[tokio::test]
async fn symlinked_parquet_input_is_refused_at_plan_time() {
    let h = AIPerfHarness::new().await;
    let real = h.artifact_path().join("real.parquet");
    write_parquet(
        &real,
        "message schema { REQUIRED INT64 chat_id; REQUIRED DOUBLE timestamp; \
         REQUIRED INT64 input_length; REQUIRED INT64 output_length; }",
        &[
            Column::Int(&[1001]),
            Column::Double(&[0.0]),
            Column::Int(&[60]),
            Column::Int(&[8]),
        ],
    );
    let link = h.artifact_path().join("linked.parquet");
    std::os::unix::fs::symlink(&real, &link).unwrap();

    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type bailian_trace \
             --workers-max 1 --tokenizer builtin --ui simple",
            h.mock.url,
            link.display()
        ),
        120,
    );
    assert_ne!(r.exit_code, 0, "stderr:\n{}", r.stderr);
    assert!(
        r.stderr.contains("must be a regular file"),
        "expected the no-follow refusal to name the path; stderr:\n{}",
        r.stderr
    );
}

/// A format whose loader cannot read Parquet is refused at CLI conversion,
/// before the run is framed or dispatched, naming the remedy. The loader
/// registry reports the same remedy at dataset build; the plan-time context
/// line is what proves this fires in the authoring process, so a distributed
/// or Kubernetes run fails before any worker starts.
///
/// `mooncake_trace` is the exemplar because the native loader streams JSONL
/// (`aiperf-workloads`'s dataset trace loader) and never claims Parquet. The oracle
/// *accepts* this input — its `MooncakeTraceDatasetLoader` inherits
/// `reads_parquet = True` from `BaseTraceDatasetLoader`
/// (the Python oracle's `BaseTraceDatasetLoader`) — so this test pins
/// the honest native refusal of a documented partial, not gate
/// parity. A future loader-parity change that teaches the native mooncake
/// loader to read Parquet must flip this expectation to success.
#[tokio::test]
async fn a_format_that_cannot_read_parquet_is_refused_at_cli_conversion() {
    let h = AIPerfHarness::new().await;
    let path = h.artifact_path().join("trace.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
        &[Column::Text(&["alpha"])],
    );

    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type mooncake_trace \
             --request-count 1 --workers-max 1 --random-seed 42 --tokenizer builtin \
             --ui simple",
            h.mock.url,
            path.display()
        ),
        300,
    );
    assert_ne!(
        r.exit_code, 0,
        "mooncake_trace opens its input as JSONL lines; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr
            .contains("Dataset format 'mooncake_trace' does not read parquet files"),
        "the refusal names the remedy; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr
            .contains("validate dataset format against local Parquet input"),
        "the refusal is the CLI-conversion gate, not the worker-side one; stderr:\n{}",
        r.stderr
    );
}

/// A single-file Parquet format refuses a directory of shards at CLI
/// conversion, matching the oracle's `reads_parquet_directories` rule.
#[tokio::test]
async fn a_single_file_format_refuses_a_shard_directory_at_cli_conversion() {
    let h = AIPerfHarness::new().await;
    let directory = h.artifact_path().join("capture_shards");
    std::fs::create_dir_all(&directory).unwrap();
    write_parquet(
        &directory.join("train-00000-of-00001.parquet"),
        "message schema { REQUIRED INT64 timestamp_start_unix_ms; \
         REQUIRED BYTE_ARRAY prompt (UTF8); REQUIRED INT64 input_tokens; \
         REQUIRED INT64 output_tokens; }",
        &[
            Column::Int(&[0]),
            Column::Text(&["hi"]),
            Column::Int(&[1]),
            Column::Int(&[1]),
        ],
    );

    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type baseten_trace \
             --request-count 1 --workers-max 1 --random-seed 42 --tokenizer builtin \
             --ui simple",
            h.mock.url,
            directory.display()
        ),
        300,
    );
    assert_ne!(r.exit_code, 0, "stderr:\n{}", r.stderr);
    assert!(
        r.stderr.contains(
            "Dataset format 'baseten_trace' reads a single parquet or Arrow file, \
             not a directory of shards"
        ),
        "the refusal names the shard-directory rule; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr
            .contains("validate dataset format against local Parquet input"),
        "the refusal is the CLI-conversion gate; stderr:\n{}",
        r.stderr
    );
}

/// Trace synthesis reaches the Baseten composer.
///
/// The oracle's `is_trace` registry flag covers `baseten_trace`, so the
/// converter accepts `--synthesis-*` for it, and its loader keeps
/// output-length synthesis plus the ISL/OSL caps while rejecting the
/// timestamp-speedup and hash-reshaping fields (`baseten_trace.py:283-305`).
/// The dispatched `max_tokens` is therefore the recorded output length scaled
/// by the multiplier and capped by `max_osl`; before the composer applied the
/// transform the authored multiplier was silently ignored.
#[tokio::test]
async fn baseten_trace_applies_output_length_synthesis() {
    let h = AIPerfHarness::new().await;
    let path = h.artifact_path().join("baseten.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED INT64 timestamp_start_unix_ms; \
         REQUIRED BYTE_ARRAY prompt (UTF8); REQUIRED INT64 input_tokens; \
         REQUIRED INT64 output_tokens; }",
        &[
            Column::Int(&[1_750_000_000_000, 1_750_000_001_000]),
            Column::Text(&["first recorded prompt", "second recorded prompt"]),
            Column::Int(&[12, 12]),
            Column::Int(&[10, 20]),
        ],
    );

    let r = h.run_env_in(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {} --custom-dataset-type baseten_trace \
             --request-count 2 --synthesis-output-len-multiplier 3.0 \
             --synthesis-max-osl 50 --workers-max 1 --tokenizer builtin \
             --random-seed 42 --export-level raw --no-gpu-telemetry \
             --no-server-metrics --no-auto-plot --ui none",
            h.mock.url,
            path.display()
        ),
        "baseten-synthesis",
        &[],
    );
    assert!(r.success(), "run failed: {}", r.stderr);

    let mut max_tokens = r
        .artifacts
        .raw_records()
        .iter()
        .map(|row| {
            row["payload"]["max_completion_tokens"]
                .as_u64()
                .or_else(|| row["payload"]["max_tokens"].as_u64())
                .unwrap_or_else(|| panic!("raw record carries no output cap: {row}"))
        })
        .collect::<Vec<_>>();
    max_tokens.sort_unstable();
    assert_eq!(
        max_tokens,
        vec![30, 50],
        "recorded 10 and 20 scale by 3.0 to 30 and 60, the latter capped at 50"
    );
}
