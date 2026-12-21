// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hash-block separator selection and oracle wire replay through the native CLI.

use std::path::Path;
use std::process::Command;

use base64::Engine as _;
use serde_json::{Value, json};

use crate::common::{self, Run};

fn source_delays(format: &str, input: &Path) -> Vec<Value> {
    if format == "baseten_trace" {
        let file = std::fs::File::open(input).unwrap();
        let reader =
            parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        assert!(
            reader.schema().field_with_name("delay").is_err(),
            "Baseten source rows have no authored delay column"
        );
        return vec![Value::Null; reader.metadata().file_metadata().num_rows() as usize];
    }
    std::fs::read_to_string(input)
        .unwrap()
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let row: Value = serde_json::from_str(line).unwrap();
            row.get("delay").cloned().unwrap_or(Value::Null)
        })
        .collect()
}

fn run_trace(scratch: &Path, format: &str, request_count: usize, block_size: usize) -> Run {
    let artifact_dir = scratch.join("artifacts");
    let input = scratch.join(if format == "baseten_trace" {
        "input.parquet"
    } else {
        "input"
    });
    let output = Command::new(common::binary())
        .args([
            "profile",
            "--model",
            "mock-model",
            "--endpoint-type",
            "chat",
            "--streaming",
            "false",
            "--input-file",
            input.to_str().expect("input path UTF-8"),
            "--custom-dataset-type",
            format,
            "--isl-block-size",
            &block_size.to_string(),
            "--request-count",
            &request_count.to_string(),
            "--workers-max",
            "1",
            "--dataset-sampling-strategy",
            "sequential",
            "--random-seed",
            "42",
            "--tokenizer",
            "builtin",
            "--export-level",
            "raw",
            "--dry-run",
            "--dry-run-clock",
            "sim",
            "--dry-run-ttft-ms",
            "1",
            "--dry-run-itl-ms",
            "1",
            "--artifact-dir",
            artifact_dir.to_str().expect("artifact path UTF-8"),
            "--no-gpu-telemetry",
            "--no-server-metrics",
            "--no-auto-plot",
            "--ui",
            "none",
        ])
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("AIPERF_RNG_BACKEND", "python")
        .output()
        .expect("spawn aiperf hash-block dry run");
    let mut run = Run::from_output(output, tempfile::tempdir().expect("retained run scratch"));
    run.artifacts.dir = artifact_dir;
    run
}

#[test]
fn mooncake_dry_run_uses_newlines_not_special_token_text() {
    let scratch = tempfile::tempdir().unwrap();
    let rows = [
        json!({"timestamp": 0, "session_id": "a", "input_length": 16, "output_length": 1, "hash_ids": [8]}),
        json!({"timestamp": 1, "session_id": "b", "input_length": 32, "output_length": 1, "hash_ids": [8, 8]}),
    ];
    std::fs::write(
        scratch.path().join("input"),
        rows.iter()
            .map(|row| format!("{row}\n"))
            .collect::<String>(),
    )
    .unwrap();
    let run = run_trace(scratch.path(), "mooncake_trace", rows.len(), 16);
    run.assert_success();
    let mut records = run.artifacts.raw_jsonl();
    records.sort_by_key(|record| record["metadata"]["session_num"].as_u64().unwrap());
    assert_eq!(records.len(), 2);
    for (index, (record, block_count)) in records.iter().zip([1, 2]).enumerate() {
        assert_eq!(
            record["metadata"]["session_num"].as_u64(),
            Some(index as u64)
        );
        let content = record["payload"]["messages"][0]["content"]
            .as_str()
            .expect("synthesized text prompt");
        assert!(!content.contains("<|endoftext|>"), "{content:?}");
        assert_eq!(content.matches('\n').count(), block_count, "{content:?}");
        assert!(content.starts_with('\n'), "{content:?}");
    }
}

#[test]
fn mooncake_size_one_hashes_reject_but_literal_text_is_exempt() {
    let scratch = tempfile::tempdir().unwrap();
    std::fs::write(
        scratch.path().join("input"),
        concat!(
            r#"{"timestamp":0,"session_id":"a","input_length":2,"output_length":1,"hash_ids":[8,8]}"#,
            "\n"
        ),
    )
    .unwrap();
    let rejected = run_trace(scratch.path(), "mooncake_trace", 1, 1);
    assert!(!rejected.success());
    assert!(
        rejected.diagnostics().contains("block_size >= 2"),
        "{}",
        rejected.diagnostics()
    );

    let literal_scratch = tempfile::tempdir().unwrap();
    std::fs::write(
        literal_scratch.path().join("input"),
        concat!(
            r#"{"timestamp":0,"session_id":"literal","text_input":"recorded prompt","output_length":1}"#,
            "\n"
        ),
    )
    .unwrap();
    let literal = run_trace(literal_scratch.path(), "mooncake_trace", 1, 1);
    literal.assert_success();
    let records = literal.artifacts.raw_jsonl();
    assert_eq!(records.len(), 1);
    assert_eq!(
        records[0]["payload"]["messages"][0]["content"],
        "recorded prompt"
    );
}

/// Exercise the hash-free admission guard through a real capture file, then
/// through native profile/engine execution. These are fixture-derived contract
/// assertions, not a newly captured oracle golden: SageMaker preserves recorded
/// prompt counts/messages and scales only the replay time and output budget.
#[tokio::test]
async fn sagemaker_literal_payload_ignores_extreme_prefix_multipliers() {
    use aiperf_core::rng::RngRoot;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
    use aiperf_workloads::dataset::synthesis::TraceSynthesisConfig;
    use aiperf_workloads::dataset::{DatasetSource, LoadConfig};

    let scratch = tempfile::tempdir().expect("capture directory");
    let input = scratch.path().join("capture.jsonl");
    let messages = [
        json!([{"role": "user", "content": "literal first prompt\nkeep café intact"}]),
        json!([{"role": "user", "content": "literal second prompt\nkeep 雪 intact"}]),
    ];
    let rows = messages
        .iter()
        .enumerate()
        .map(|(index, messages)| {
            json!({
                "captureData": {
                    "endpointInput": {
                        "data": json!({"messages": messages, "max_tokens": 20 + index * 10}).to_string(),
                        "encoding": "JSON"
                    },
                    "endpointOutput": {
                        "data": json!({"usage": {"prompt_tokens": 100 + index}}).to_string(),
                        "encoding": "JSON"
                    }
                },
                "eventMetadata": {"inferenceTime": format!("2024-01-01T00:00:0{}Z", 2 + index * 2)}
            })
        })
        .map(|row| format!("{row}\n"))
        .collect::<String>();
    std::fs::write(&input, rows).expect("write literal capture fixture");

    // Check the owned hash identity and recorded ISL at the loader boundary
    // as well as inspecting the native artifact output below. The recorded
    // counts deliberately differ from tokenized text lengths.
    let mut compose = ComposeConfig::new("mock-model", RngRoot::new(Some(42)));
    compose.trace_synthesis = Some(TraceSynthesisConfig {
        speedup_ratio: 2.0,
        prefix_len_multiplier: 1e20,
        prefix_root_multiplier: u64::MAX,
        prompt_len_multiplier: 3.0,
        output_len_multiplier: 2.0,
        ..TraceSynthesisConfig::default()
    });
    let dataset = LoaderRegistry::with_core_formats()
        .expect("loader registry")
        .build_dataset(
            Some("sagemaker_data_capture"),
            &LoadConfig::new(DatasetSource::Path(input.clone())),
            &compose,
            &TiktokenTokenizer::builtin(),
        )
        .await
        .expect("literal capture bypasses irrelevant hash overflow checks");
    assert_eq!(dataset.conversations().len(), messages.len());
    for (index, conversation) in dataset.conversations().iter().enumerate() {
        assert_eq!(conversation.turns.len(), 1);
        let turn = &conversation.turns[0];
        assert_eq!(turn.input_tokens, Some(100 + index as u64));
        assert_eq!(turn.timestamp_ms, Some(index as f64 * 1000.0));
        assert_eq!(turn.max_tokens, Some(40 + index as u32 * 20));
        assert!(
            turn.trace_hash_ids.is_none(),
            "literal input has no hash identity"
        );
        let handle = turn.raw_messages.expect("retained literal messages");
        let raw = dataset
            .segments()
            .bytes(
                dataset
                    .segments()
                    .view(handle)
                    .expect("message segment view"),
            )
            .expect("raw message bytes");
        assert_eq!(
            serde_json::from_slice::<Value>(raw).unwrap(),
            messages[index]
        );
    }

    let run = common::run_config(
        &json!({
            "schemaVersion": "2.0",
            "randomSeed": 42,
            "runtime": {"workers": 1},
            "benchmark": {
                "model": "mock-model",
                "tokenizer": {"name": "builtin"},
                "endpoint": {
                    "type": "chat", "url": "http://127.0.0.1:9", "streaming": true
                },
                "transport": {
                    "type": "dry_run", "clock": "sim",
                    "ttft_ms": 10, "itl_ms": 2,
                    "ttft_jitter_cv": 0, "itl_jitter_cv": 0
                },
                "dataset": {
                    "type": "file", "format": "sagemaker_data_capture", "path": input,
                    "sampling": "sequential",
                    "synthesis": {
                        "corpus": "sonnet",
                        "speedupRatio": 2.0,
                        "prefixLenMultiplier": 1e20,
                        "prefixRootMultiplier": u64::MAX,
                        "promptLenMultiplier": 3.0,
                        "outputLenMultiplier": 2.0
                    }
                },
                "profiling": {"type": "fixed_schedule", "auto_offset": true, "concurrency": 1},
                "artifacts": {
                    "dir": "$ARTIFACT_DIR", "exportLevel": "raw", "records": ["jsonl"]
                }
            }
        })
        .to_string(),
    );
    run.assert_success();
    let mut raw = run.artifacts.raw_jsonl();
    assert_eq!(raw.len(), messages.len(), "both captured requests execute");
    raw.sort_by_key(|record| {
        record["metadata"]["request_start_monotonic_ns"]
            .as_i64()
            .expect("raw request start timestamp")
    });
    for (index, record) in raw.iter().enumerate() {
        assert!(record["error"].is_null(), "{record}");
        assert_eq!(record["payload"]["messages"], messages[index]);
        let budget = record["payload"]
            .get("max_completion_tokens")
            .or_else(|| record["payload"].get("max_tokens"))
            .expect("raw generation budget");
        assert_eq!(*budget, json!(40 + index * 20));
    }
    let starts = raw
        .iter()
        .map(|record| {
            record["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .unwrap()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        starts[1] - starts[0],
        1_000_000_000,
        "the recorded 2 s gap is halved"
    );
    let mut records = run.artifacts.jsonl();
    assert_eq!(records.len(), messages.len());
    records.sort_by_key(|record| {
        record["metadata"]["request_start_monotonic_ns"]
            .as_i64()
            .expect("exported request start timestamp")
    });
    for (index, record) in records.iter().enumerate() {
        assert!(record["error"].is_null(), "{record}");
        assert_eq!(
            common::Artifacts::metric(record, "input_sequence_length"),
            (100 + index) as f64
        );
        assert_eq!(
            common::Artifacts::metric(record, "output_sequence_length"),
            (40 + index * 20) as f64
        );
    }
}

#[test]
fn trace_hash_oracle_goldens_replay_through_dry_run_raw_bodies() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../contracts/dataset/v1/trace_hash_wire_goldens.json"
    ))
    .unwrap();
    assert_eq!(fixture["oracle_revision"], "05d388f740ce");
    for case in fixture["cases"].as_array().unwrap() {
        let scratch = tempfile::tempdir().unwrap();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(case["bytes_base64"].as_str().unwrap())
            .unwrap();
        let expected = case["expected"].as_array().unwrap();
        let format = case["format"].as_str().unwrap();
        let input = scratch.path().join(if format == "baseten_trace" {
            "input.parquet"
        } else {
            "input"
        });
        std::fs::write(&input, &bytes).unwrap();
        let delays = source_delays(format, &input);
        let run = run_trace(scratch.path(), format, expected.len(), 16);
        run.assert_success();
        let mut records = run.artifacts.raw_jsonl();
        records.sort_by_key(|record| record["metadata"]["session_num"].as_u64().unwrap());
        assert_eq!(records.len(), expected.len(), "{}", case["name"]);
        assert_eq!(delays.len(), expected.len(), "{}", case["name"]);
        let mut session_nums = std::collections::BTreeSet::new();
        for (index, (record, expected)) in records.iter().zip(expected).enumerate() {
            let session_num = record["metadata"]["session_num"].as_u64().unwrap();
            assert!(
                session_nums.insert(session_num),
                "{}: duplicate raw session_num {session_num}",
                case["name"]
            );
            assert_eq!(
                session_num, index as u64,
                "{}: raw session_num must be the zero-based source/dispatch index",
                case["name"]
            );
            assert_eq!(
                expected["delay_ms"], delays[index],
                "{}: delay must follow matched source row {index}, not export position",
                case["name"]
            );
            assert!(record["error"].is_null(), "{record}");
            assert_eq!(record["payload"], expected["body"], "{}", case["name"]);
            assert_eq!(
                serde_json::to_string(&record["payload"]).unwrap(),
                expected["body_bytes"].as_str().unwrap(),
                "{}: complete serialized raw body",
                case["name"]
            );
        }
    }
}
