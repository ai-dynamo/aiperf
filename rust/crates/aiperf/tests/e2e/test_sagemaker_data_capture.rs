// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

use base64::Engine as _;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn has_all_outputs(r: &RunResult) -> bool {
    !r.artifacts.json().is_null()
        && !r.artifacts.csv().is_empty()
        && r.artifacts.inputs().is_null()
        && !r.artifacts.jsonl().is_empty()
}

fn create_sagemaker_capture_record(
    messages: Value,
    max_tokens: Option<i64>,
    inference_time: &str,
    encoding: &str,
) -> Value {
    let prompt_tokens = 28;
    let completion_tokens = 15;
    let event_id = "e4378ff2-0000-0000-0000-000000000000";

    let mut input_payload = json!({ "messages": messages });
    if let Some(mt) = max_tokens {
        input_payload["max_tokens"] = json!(mt);
    }

    let output_payload = json!({
        "id": "chatcmpl-test",
        "choices": [{"message": {"role": "assistant", "content": "Hi"}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    });

    let encode = |payload: &Value| -> (String, String) {
        let raw = serde_json::to_vec(payload).unwrap();
        match encoding {
            "BASE64" => (
                base64::engine::general_purpose::STANDARD.encode(&raw),
                "BASE64".to_string(),
            ),
            "JSON" => (String::from_utf8(raw).unwrap(), "JSON".to_string()),
            other => panic!("Unsupported encoding for test helper: {other}"),
        }
    };

    let (input_data, input_enc) = encode(&input_payload);
    let (output_data, output_enc) = encode(&output_payload);

    json!({
        "captureData": {
            "endpointInput": {
                "observedContentType": "application/json",
                "mode": "INPUT",
                "data": input_data,
                "encoding": input_enc,
            },
            "endpointOutput": {
                "observedContentType": "application/json",
                "mode": "OUTPUT",
                "data": output_data,
                "encoding": output_enc,
            },
        },
        "eventMetadata": {
            "eventId": event_id,
            "inferenceTime": inference_time,
        },
        "eventVersion": "0",
    })
}

fn create_sagemaker_capture_file(dir: &Path, records: &[Value], filename: &str) -> PathBuf {
    write_jsonl(dir, filename, records)
}

#[tokio::test]
async fn test_basic_capture_replay() {
    let h = AIPerfHarness::new().await;
    let records = vec![
        create_sagemaker_capture_record(
            json!([{"role": "user", "content": "What is the capital of France?"}]),
            Some(50),
            "2026-04-29T00:00:00Z",
            "JSON",
        ),
        create_sagemaker_capture_record(
            json!([{"role": "user", "content": "Tell me about Python."}]),
            Some(80),
            "2026-04-29T00:00:02Z",
            "JSON",
        ),
        create_sagemaker_capture_record(
            json!([{"role": "user", "content": "What is machine learning?"}]),
            Some(60),
            "2026-04-29T00:00:04Z",
            "JSON",
        ),
    ];
    let capture_file =
        create_sagemaker_capture_file(h.artifact_dir.path(), &records, "capture.jsonl");
    let request_count = records.len();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type sagemaker_data_capture \
         --request-count {} --fixed-schedule --fixed-schedule-auto-offset \
         --workers-max 1 --ui simple",
        h.mock.url,
        capture_file.display(),
        request_count,
    ));

    assert_eq!(r.exit_code, 0);
    assert_eq!(r.artifacts.request_count() as usize, request_count);
    assert!(has_all_outputs(&r));
}

#[tokio::test]
async fn test_capture_with_system_message() {
    let h = AIPerfHarness::new().await;
    let records = vec![
        create_sagemaker_capture_record(
            json!([
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello"},
            ]),
            Some(30),
            "2026-04-29T00:00:00Z",
            "JSON",
        ),
        create_sagemaker_capture_record(
            json!([
                {"role": "system", "content": "You are a coding expert."},
                {"role": "user", "content": "Write a hello world in Python."},
            ]),
            Some(100),
            "2026-04-29T00:00:02Z",
            "JSON",
        ),
    ];
    let capture_file =
        create_sagemaker_capture_file(h.artifact_dir.path(), &records, "capture.jsonl");
    let request_count = records.len();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type sagemaker_data_capture \
         --request-count {} --fixed-schedule --fixed-schedule-auto-offset \
         --workers-max 1 --ui simple",
        h.mock.url,
        capture_file.display(),
        request_count,
    ));

    assert_eq!(r.exit_code, 0);
    assert_eq!(r.artifacts.request_count() as usize, request_count);
}

#[tokio::test]
async fn test_capture_directory_input() {
    let h = AIPerfHarness::new().await;
    let base = h.artifact_dir.path().join("captures");
    let hour_00 = base.join("2026").join("04").join("29").join("00");
    let hour_01 = base.join("2026").join("04").join("29").join("01");
    std::fs::create_dir_all(&hour_00).unwrap();
    std::fs::create_dir_all(&hour_01).unwrap();

    create_sagemaker_capture_file(
        &hour_00,
        &[create_sagemaker_capture_record(
            json!([{"role": "user", "content": "Request from hour 0"}]),
            Some(50),
            "2026-04-29T00:00:00Z",
            "JSON",
        )],
        "capture-00.jsonl",
    );
    create_sagemaker_capture_file(
        &hour_01,
        &[create_sagemaker_capture_record(
            json!([{"role": "user", "content": "Request from hour 1"}]),
            Some(50),
            "2026-04-29T00:00:02Z",
            "JSON",
        )],
        "capture-01.jsonl",
    );

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type sagemaker_data_capture \
         --fixed-schedule --fixed-schedule-auto-offset \
         --workers-max 1 --ui simple",
        h.mock.url,
        base.display(),
    ));

    assert_eq!(r.exit_code, 0);
    assert_eq!(r.artifacts.request_count() as usize, 2);
    assert!(has_all_outputs(&r));
}

/// A corpus directory that also holds a symlinked alias of one of its
/// subdirectories skips the alias, like the oracle's `rglob` and the plan-time
/// record count, so the planned request count equals the loaded rows. Each
/// capture is dispatched once, in path order rather than the filesystem's
/// directory enumeration order. Both captures share a timestamp, so only the
/// discovery order can order them.
#[cfg(unix)]
#[tokio::test]
async fn test_capture_directory_symlink_is_skipped_and_dispatched_in_path_order() {
    let h = AIPerfHarness::new().await;
    let base = h.artifact_dir.path().join("captures");
    let real = base.join("real");
    let other = base.join("m");
    std::fs::create_dir_all(&real).unwrap();
    std::fs::create_dir_all(&other).unwrap();
    for (dir, filename, text) in [
        (&real, "capture-x.jsonl", "Request x"),
        (&other, "capture-y.jsonl", "Request y"),
    ] {
        create_sagemaker_capture_file(
            dir,
            &[create_sagemaker_capture_record(
                json!([{"role": "user", "content": text}]),
                Some(50),
                "2026-04-29T00:00:00Z",
                "JSON",
            )],
            filename,
        );
    }
    // A symlinked directory is never descended, whatever it sorts as: the
    // captures are `m/capture-y.jsonl` and `real/capture-x.jsonl`.
    std::os::unix::fs::symlink(&real, base.join("alias")).unwrap();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type sagemaker_data_capture \
         --fixed-schedule --fixed-schedule-auto-offset \
         --workers-max 1 --export-level raw --ui simple",
        h.mock.url,
        base.display(),
    ));

    assert_eq!(r.exit_code, 0, "{}", r.output());
    assert_eq!(
        r.artifacts.request_count() as usize,
        2,
        "the symlinked directory must be skipped, not replay its captures"
    );
    let raw = r.artifacts.raw_records();
    // Raw records are written in completion order, and equal-timestamp
    // requests may overlap, so the file order cannot prove composition order.
    // `session_num` is stamped once per dispatch in plan order: it maps each
    // prompt to its position.
    let by_position: std::collections::BTreeMap<u64, &str> = raw
        .iter()
        .map(|record| {
            let position = record["metadata"]["session_num"]
                .as_u64()
                .unwrap_or_else(|| panic!("a record carries its session_num: {record}"));
            let prompt = record["payload"]["messages"][0]["content"]
                .as_str()
                .unwrap_or_else(|| panic!("a chat record carries its prompt: {record}"));
            (position, prompt)
        })
        .collect();
    assert_eq!(
        by_position.values().copied().collect::<Vec<_>>(),
        ["Request y", "Request x"],
        "{raw:#?}"
    );
    let sessions: std::collections::BTreeSet<&str> = raw
        .iter()
        .map(|record| {
            record["metadata"]["conversation_id"]
                .as_str()
                .unwrap_or_else(|| panic!("a record carries its session: {record}"))
        })
        .collect();
    assert_eq!(
        sessions.len(),
        2,
        "each capture is its own session: {raw:#?}"
    );
}

/// Flags-only directory input with an explicit dataset type: the timestamp
/// probe returns false for a non-file path instead of failing on the open, so
/// the run keeps its default concurrency mode and executes.
#[tokio::test]
async fn test_flags_only_directory_input_does_not_auto_promote() {
    let h = AIPerfHarness::new().await;
    let base = h.artifact_dir.path().join("captures");
    let hour_00 = base.join("2026").join("04").join("29").join("00");
    std::fs::create_dir_all(&hour_00).unwrap();
    create_sagemaker_capture_file(
        &hour_00,
        &[create_sagemaker_capture_record(
            json!([{"role": "user", "content": "Request from hour 0"}]),
            Some(50),
            "2026-04-29T00:00:00Z",
            "JSON",
        )],
        "capture-00.jsonl",
    );

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type sagemaker_data_capture \
         --request-count 1 --workers-max 1 --ui simple",
        h.mock.url,
        base.display(),
    ));

    assert_eq!(r.exit_code, 0, "{}", r.stderr);
    assert_eq!(r.artifacts.request_count() as usize, 1);
    assert!(has_all_outputs(&r));
}

// A capture directory with no authored `--custom-dataset-type` is detected
// structurally at plan time: `bounded_path_probe_with` reads the directory's first
// regular `.jsonl` record through the bounded no-follow reader and
// `fixed_schedule_timing_probe` accepts the detected
// `sagemaker_data_capture` by type, matching the oracle's `_detect_type` plus
// `_check_timing_data`. Without that, the gate fell through to a first-record
// probe that cannot read a directory and rejected the run.
#[tokio::test]
async fn test_capture_directory_auto_detection() {
    let h = AIPerfHarness::new().await;
    let base = h.artifact_dir.path().join("captures");
    let hour_00 = base.join("2026").join("04").join("29").join("00");
    let hour_01 = base.join("2026").join("04").join("29").join("01");
    std::fs::create_dir_all(&hour_00).unwrap();
    std::fs::create_dir_all(&hour_01).unwrap();

    create_sagemaker_capture_file(
        &hour_00,
        &[create_sagemaker_capture_record(
            json!([{"role": "user", "content": "Auto-detected directory hour 0"}]),
            Some(50),
            "2026-04-29T00:00:00Z",
            "JSON",
        )],
        "capture-00.jsonl",
    );
    create_sagemaker_capture_file(
        &hour_01,
        &[create_sagemaker_capture_record(
            json!([{"role": "user", "content": "Auto-detected directory hour 1"}]),
            Some(50),
            "2026-04-29T00:00:02Z",
            "JSON",
        )],
        "capture-01.jsonl",
    );

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} \
         --fixed-schedule --fixed-schedule-auto-offset \
         --workers-max 1 --ui simple",
        h.mock.url,
        base.display(),
    ));

    assert_eq!(r.exit_code, 0, "stderr: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as usize, 2);
    assert!(has_all_outputs(&r));
}

#[tokio::test]
async fn test_capture_auto_detection() {
    let h = AIPerfHarness::new().await;
    let mut record = create_sagemaker_capture_record(
        json!([{"role": "user", "content": "Auto-detect test"}]),
        Some(50),
        "2026-04-29T00:00:00Z",
        "JSON",
    );
    // The plan-time fixed-schedule timing gate
    // (`canonical_plan::validate_fixed_schedule_timing_files`) accepts an
    // auto-detected `sagemaker_data_capture` by type, so this file passes
    // without timing fields and the mirrored `timestamp` below is redundant
    // for the gate. It is kept so the fixture stays representative of a timed
    // capture. Mirror the capture's `eventMetadata.inferenceTime`
    // (2026-04-29T00:00:00Z) as epoch milliseconds. The loader derives the
    // replay schedule from `inferenceTime` and drops this field
    // (`parse_capture` rebuilds the row), so detection, scheduling, and the
    // asserted artifacts are unchanged.
    record["timestamp"] = json!(1777420800000.0);
    let records = vec![record];
    let capture_file =
        create_sagemaker_capture_file(h.artifact_dir.path(), &records, "capture.jsonl");

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --request-count 1 \
         --fixed-schedule --fixed-schedule-auto-offset \
         --workers-max 1 --ui simple",
        h.mock.url,
        capture_file.display(),
    ));

    assert_eq!(r.exit_code, 0, "stderr: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as usize, 1);
    assert!(
        r.artifacts.find_file("**/inputs.json").is_none(),
        "auto-detected trace must follow its detected type's skip policy"
    );
}

#[tokio::test]
async fn test_capture_with_base64_encoding() {
    let h = AIPerfHarness::new().await;
    let records = vec![
        create_sagemaker_capture_record(
            json!([{"role": "user", "content": "Base64 test request 1"}]),
            Some(40),
            "2026-04-29T00:00:00Z",
            "BASE64",
        ),
        create_sagemaker_capture_record(
            json!([{"role": "user", "content": "Base64 test request 2"}]),
            Some(60),
            "2026-04-29T00:00:02Z",
            "BASE64",
        ),
    ];
    let capture_file =
        create_sagemaker_capture_file(h.artifact_dir.path(), &records, "capture.jsonl");
    let request_count = records.len();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type sagemaker_data_capture \
         --request-count {} --fixed-schedule --fixed-schedule-auto-offset \
         --workers-max 1 --ui simple",
        h.mock.url,
        capture_file.display(),
        request_count,
    ));

    assert_eq!(r.exit_code, 0);
    assert_eq!(r.artifacts.request_count() as usize, request_count);
    assert!(has_all_outputs(&r));
}

/// Trace synthesis reaches the SageMaker loader.
///
/// The oracle's `is_trace` registry flag covers `sagemaker_data_capture`, so
/// the converter accepts `--synthesis-*` for it and its loader runs the shared
/// `Synthesizer` over the captured `timestamp`/`input_length`/`output_length`
/// while keeping the recorded `messages` (`sagemaker_data_capture.py:214-236`).
/// This journey proves both acceptance and application: the dispatched `max_tokens` is the
/// recorded output length scaled by the multiplier and capped by `max_osl`.
#[tokio::test]
async fn test_capture_applies_output_length_synthesis() {
    let h = AIPerfHarness::new().await;
    let records = vec![
        create_sagemaker_capture_record(
            json!([{"role": "user", "content": "Synthesized request one"}]),
            Some(50),
            "2026-04-29T00:00:00Z",
            "JSON",
        ),
        create_sagemaker_capture_record(
            json!([{"role": "user", "content": "Synthesized request two"}]),
            Some(80),
            "2026-04-29T00:00:02Z",
            "JSON",
        ),
    ];
    let capture_file =
        create_sagemaker_capture_file(h.artifact_dir.path(), &records, "capture.jsonl");

    let r = h.run_env_in(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {} --custom-dataset-type sagemaker_data_capture \
             --request-count 2 --synthesis-output-len-multiplier 2.0 \
             --synthesis-max-osl 120 --workers-max 1 --tokenizer builtin \
             --random-seed 42 --export-level raw --no-gpu-telemetry \
             --no-server-metrics --no-auto-plot --ui none",
            h.mock.url,
            capture_file.display()
        ),
        "sagemaker-synthesis",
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
        vec![100, 120],
        "recorded 50 and 80 scale by 2.0 to 100 and 160, the latter capped at 120"
    );
}
