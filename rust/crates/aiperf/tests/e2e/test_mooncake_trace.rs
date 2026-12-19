// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn create_mooncake_trace_file(dir: &Path, traces: &[Value]) -> PathBuf {
    write_jsonl(dir, "traces.jsonl", traces)
}

/// Auto-offset belongs to the full corpus, not each worker's first row.
#[tokio::test]
async fn test_mooncake_auto_offset_default_four_and_one_workers_preserve_global_timeline() {
    if skip_unless_default_workers_shard(
        "test_mooncake_auto_offset_default_four_and_one_workers_preserve_global_timeline",
    ) {
        return;
    }
    let h = AIPerfHarness::new_with(tuned_mock_config(5.0, 0.0)).await;
    // The harness reuses its output directory; sources must live outside it.
    let fixture = tempfile::tempdir().unwrap();
    let expected_ms = [0_i64, 500, 1500, 3000];
    for shift_ms in [0, 5000] {
        let traces: Vec<_> = expected_ms
            .iter()
            .enumerate()
            .map(|(index, offset)| {
                json!({
                    "timestamp": offset + shift_ms,
                    "session_id": format!("trace-{index}"),
                    "text_input": format!("prompt {index}"),
                    "output_length": 1
                })
            })
            .collect();
        let trace_file = create_mooncake_trace_file(fixture.path(), &traces);
        for workers in [Some(1), Some(4), None] {
            let worker_args = workers
                .map(|count| format!("--workers-max {count}"))
                .unwrap_or_default();
            let r = h.run_timeout(
                &format!(
                    "--model gpt-4 --url {} --endpoint-type chat --streaming \
                 --input-file {} --custom-dataset-type mooncake_trace \
                 --fixed-schedule --fixed-schedule-auto-offset true \
                 --tokenizer builtin --export-level raw --ui none \
                 --no-gpu-telemetry --no-server-metrics --no-auto-plot {worker_args}",
                    h.mock.url,
                    trace_file.display()
                ),
                30,
            );
            assert!(
                r.success(),
                "shift={shift_ms} workers={workers:?}: {}",
                r.stderr
            );
            let records = r.artifacts.jsonl();
            assert_eq!(records.len(), expected_ms.len());
            assert!(records.iter().all(|row| row["error"].is_null()));
            let raw = r.artifacts.raw_records();
            assert_eq!(raw.len(), expected_ms.len());
            let mut starts: Vec<_> = raw
                .iter()
                .map(|row| {
                    assert_eq!(row["status"], 200);
                    assert_eq!(row["metadata"]["was_cancelled"], false);
                    // Fixed scheduling intentionally has no credit timestamp.
                    row["metadata"]["request_start_monotonic_ns"]
                        .as_i64()
                        .unwrap()
                })
                .collect();
            starts.sort_unstable();
            let offsets_ms: Vec<_> = starts
                .iter()
                .map(|start| (*start - starts[0]) as f64 / 1e6)
                .collect();
            for (actual, expected) in offsets_ms.iter().zip(expected_ms) {
                assert!(
                    (actual - expected as f64).abs() <= 50.0,
                    "shift={shift_ms} workers={workers:?}: expected {expected}ms ±50ms, got {offsets_ms:?}"
                );
            }
            let topology = &r.artifacts.native_json()["run"];
            let executed = topology["executed_workers"].as_u64().unwrap();
            if workers == Some(1) {
                assert_eq!(executed, 1);
            } else {
                assert!(executed > 1, "must exercise sharded replay: {topology}");
            }
            println!(
                "trace receipt shift_ms={shift_ms} workers={workers:?} executed={executed} count={} offsets_ms={offsets_ms:?}",
                raw.len()
            );
        }
    }
}

fn has_trace_outputs(r: &RunResult) -> bool {
    !r.artifacts.json().is_null()
        && !r.artifacts.csv().is_empty()
        && r.artifacts.inputs().is_null()
        && !r.artifacts.jsonl().is_empty()
}

#[tokio::test]
async fn test_basic_mooncake_trace_with_input_length() {
    let h = AIPerfHarness::new().await;
    let traces = vec![
        json!({"timestamp": 0, "input_length": 6755, "output_length": 500, "hash_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]}),
        json!({"timestamp": 0, "input_length": 7319, "output_length": 490, "hash_ids": [0, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]}),
        json!({"timestamp": 0, "input_length": 7234, "output_length": 794, "hash_ids": [0, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41]}),
        json!({"timestamp": 0, "input_length": 2287, "output_length": 316, "hash_ids": [0, 42, 43, 44, 45]}),
        json!({"timestamp": 0, "input_length": 9013, "output_length": 3, "hash_ids": [46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63]}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);
    let request_count = traces.len();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --request-count {} --fixed-schedule --workers-max 1 --ui simple",
        h.mock.url,
        trace_file.display(),
        request_count,
    ));

    assert_eq!(r.artifacts.request_count() as usize, request_count);
    assert!(has_trace_outputs(&r));
}

#[tokio::test]
async fn test_mooncake_trace_with_text_input() {
    let h = AIPerfHarness::new().await;
    let traces = vec![
        json!({"timestamp": 0, "text_input": "What is the capital of France?", "output_length": 20}),
        json!({"timestamp": 100, "text_input": "Explain quantum computing briefly.", "output_length": 30}),
        json!({"timestamp": 200, "text_input": "Write a haiku about programming.", "output_length": 25}),
        json!({"timestamp": 300, "text_input": "What is machine learning?", "output_length": 40}),
        json!({"timestamp": 400, "text_input": "Describe the solar system.", "output_length": 35}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);
    let request_count = traces.len();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --request-count {} --fixed-schedule --workers-max 1 --ui simple",
        h.mock.url,
        trace_file.display(),
        request_count,
    ));

    assert_eq!(r.artifacts.request_count() as usize, request_count);
    assert!(has_trace_outputs(&r));
}

#[tokio::test]
async fn test_mooncake_trace_with_messages_field() {
    let h = AIPerfHarness::new().await;
    let traces = vec![
        json!({"timestamp": 0, "messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What is the capital of France?"}], "output_length": 20}),
        json!({"timestamp": 100, "messages": [{"role": "user", "content": "Explain quantum computing."}], "output_length": 30}),
        json!({"timestamp": 200, "messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there!"}, {"role": "user", "content": "Thanks for the help."}], "output_length": 25}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);
    let request_count = traces.len();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --request-count {} --fixed-schedule --workers-max 1 --ui simple",
        h.mock.url,
        trace_file.display(),
        request_count,
    ));

    assert_eq!(r.artifacts.request_count() as usize, request_count);
    assert!(has_trace_outputs(&r));
}

#[tokio::test]
async fn test_mooncake_trace_with_messages_and_tools() {
    let h = AIPerfHarness::new().await;
    let traces = vec![
        json!({"timestamp": 0, "messages": [{"role": "user", "content": "What's the weather?"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}}], "output_length": 50}),
        json!({"timestamp": 100, "messages": [{"role": "user", "content": "Hello"}], "output_length": 20}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);
    let request_count = traces.len();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --request-count {} --fixed-schedule --workers-max 1 --ui simple",
        h.mock.url,
        trace_file.display(),
        request_count,
    ));

    assert_eq!(r.artifacts.request_count() as usize, request_count);
    assert!(has_trace_outputs(&r));
}

fn assert_agentic_mooncake_artifacts(result: &RunResult) {
    let summary = result.artifacts.json();
    assert_eq!(summary["input_config"]["phases"][0]["type"], "concurrency");
    // Scenario-derived timing defaults are not authored input_config fields.
    // The lowered plan and raw records below own AgenticReplay execution proof.
    assert_eq!(summary["input_config"]["system_idle_gap_cap_seconds"], 10.0);
    assert_eq!(summary["metadata"]["submission_valid"], false);
    assert!(
        summary["metadata"]["submission_invalid_reasons"]
            .as_array()
            .expect("invalid reasons")
            .contains(&json!("unsafe_override")),
        "missing unsafe_override invalid reason: {summary}"
    );
    let records = result.artifacts.raw_records();
    assert_eq!(
        records.len(),
        3,
        "primer plus two profiling plays: {records:?}"
    );
    assert!(records.iter().all(|record| record["status"] == 200));
    let warmup: Vec<_> = records
        .iter()
        .filter(|record| record["metadata"]["phase_kind"] == "warmup")
        .collect();
    let profiling: Vec<_> = records
        .iter()
        .filter(|record| record["metadata"]["phase_kind"] == "profiling")
        .collect();
    assert_eq!(warmup.len(), 1, "mandatory snapshot primer: {records:?}");
    assert_eq!(warmup[0]["metadata"]["turn_index"], 0);
    assert_eq!(
        profiling.len(),
        2,
        "initial resume plus recycle: {records:?}"
    );
    let mut turn_indices: Vec<_> = profiling
        .iter()
        .map(|record| record["metadata"]["turn_index"].as_u64().unwrap())
        .collect();
    turn_indices.sort_unstable();
    assert_eq!(turn_indices, [0, 1]);
    let first_content = |record: &Value| {
        record["payload"]["messages"][0]["content"]
            .as_str()
            .expect("raw text content")
            .to_string()
    };
    assert!(first_content(warmup[0]).contains("[rid:"));
    let first_play = first_content(profiling[0]);
    let recycled_play = first_content(profiling[1]);
    assert!(first_play.contains("[rid:"));
    assert!(recycled_play.contains("[rid:"));
    assert_ne!(first_play, recycled_play, "each play needs a fresh prefix");
}

#[tokio::test]
async fn test_agentx_mooncake_requires_override_and_exports_invalid_submission() {
    let h = AIPerfHarness::new().await;
    let trace_file = create_mooncake_trace_file(
        h.artifact_dir.path(),
        &[
            json!({
                "session_id": "mooncake-session", "timestamp": 0,
                "messages": [{"role": "user", "content": "Hello"}],
                "output_length": 1
            }),
            json!({
                "session_id": "mooncake-session", "delay": 1000,
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi"},
                    {"role": "user", "content": "Continue"}
                ],
                "output_length": 1
            }),
        ],
    );
    let common_args = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --scenario inferencex-agentx-mvp \
         --input-file {} --custom-dataset-type mooncake_trace \
         --request-count 2 --concurrency 1 --workers-max 1 \
         --trajectory-start-min-ratio 0.5 --trajectory-start-max-ratio 0.5 \
         --dispatch centralized --random-seed 7 \
         --tokenizer builtin --export-level raw --ui none \
         --no-gpu-telemetry --no-server-metrics --no-auto-plot",
        h.mock.url,
        trace_file.display(),
    );

    let refused = h.run(&common_args);
    let diagnostics = format!("{}{}", refused.stdout, refused.stderr);
    assert!(
        !refused.success(),
        "local Mooncake was admitted: {diagnostics}"
    );
    assert!(
        diagnostics.contains(
            "--custom-dataset-type / --input-file: got \"mooncake_trace (local, unpinned)\""
        ),
        "missing structured refusal fields: {diagnostics}"
    );
    assert!(
        diagnostics.contains("cannot verify corpus identity for a local mooncake_trace file"),
        "missing dedicated refusal: {diagnostics}"
    );

    let result = h.run(&format!(
        "{common_args} --unsafe-override --benchmark-duration 1 --benchmark-grace-period 1"
    ));
    let diagnostics = format!("{}{}", result.stdout, result.stderr);
    assert!(result.success(), "override replay failed: {diagnostics}");
    assert!(
        diagnostics.contains("cannot verify corpus identity for a local mooncake_trace file"),
        "override did not retain the violation warning: {diagnostics}"
    );
    assert_agentic_mooncake_artifacts(&result);

    // An omitted format must take the same detected-Mooncake path, including
    // the override warning and invalid-submission metadata.
    let untyped_args = common_args.replace(" --custom-dataset-type mooncake_trace", "");
    let result = h.run(&format!(
        "{untyped_args} --unsafe-override --benchmark-duration 1 --benchmark-grace-period 1"
    ));
    let diagnostics = format!("{}{}", result.stdout, result.stderr);
    assert!(
        result.success(),
        "untyped override replay failed: {diagnostics}"
    );
    assert!(
        diagnostics.contains("cannot verify corpus identity for a local mooncake_trace file"),
        "untyped override missed the violation warning: {diagnostics}"
    );
    assert_agentic_mooncake_artifacts(&result);
}

#[tokio::test]
async fn test_agentx_mooncake_payload_caps_and_shrinking_tools_replay() {
    for (cap_field, legacy_flag) in [
        ("max_completion_tokens", ""),
        ("max_tokens", " --use-legacy-max-tokens"),
    ] {
        let h = AIPerfHarness::new().await;
        let mut first_payload = json!({
            "model": DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [{
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object"}}
            }],
            "stream": true
        });
        first_payload[cap_field] = json!(7);
        let mut second_payload = json!({
            "model": DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [],
            "stream": true
        });
        second_payload[cap_field] = json!(7);
        let trace_file = create_mooncake_trace_file(
            h.artifact_dir.path(),
            &[
                json!({
                    "session_id": "payload-session", "timestamp": 0,
                    "payload": first_payload, "output_length": 7
                }),
                json!({
                    "session_id": "payload-session", "delay": 1000,
                    "payload": second_payload, "output_length": 7
                }),
            ],
        );
        let result = h.run(&format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --scenario inferencex-agentx-mvp --unsafe-override \
             --input-file {} --custom-dataset-type mooncake_trace \
             --request-count 2 --concurrency 1 --workers-max 1 \
             --trajectory-start-min-ratio 0.5 --trajectory-start-max-ratio 0.5 \
             --dispatch centralized --random-seed 7 --benchmark-duration 1 \
             --benchmark-grace-period 1 --tokenizer builtin --export-level raw --ui none \
             --no-gpu-telemetry --no-server-metrics --no-auto-plot{legacy_flag}",
            h.mock.url,
            trace_file.display(),
        ));
        let diagnostics = format!("{}{}", result.stdout, result.stderr);
        assert!(result.success(), "{cap_field} replay failed: {diagnostics}");
        let records = result.artifacts.raw_records();
        assert_eq!(records.len(), 3, "{records:?}");
        assert!(records.iter().all(|record| record["status"] == 200));
        let warmup: Vec<_> = records
            .iter()
            .filter(|record| record["metadata"]["phase_kind"] == "warmup")
            .collect();
        let profiling: Vec<_> = records
            .iter()
            .filter(|record| record["metadata"]["phase_kind"] == "profiling")
            .collect();
        assert_eq!(warmup.len(), 1);
        assert_eq!(warmup[0]["payload"][cap_field], 1);
        assert_eq!(profiling.len(), 2);
        for record in &profiling {
            assert_eq!(record["payload"][cap_field], 7);
            assert_eq!(record["payload"]["messages"].as_array().unwrap().len(), 1);
            assert!(
                record["payload"]["messages"][0]["content"]
                    .as_str()
                    .unwrap()
                    .contains("Hello")
            );
        }
        let profiling_turn = |turn_index: u64| {
            profiling
                .iter()
                .find(|record| record["metadata"]["turn_index"].as_u64() == Some(turn_index))
                .unwrap_or_else(|| panic!("missing profiling turn {turn_index}: {records:?}"))
        };
        assert!(
            profiling_turn(0)["payload"]["tools"]
                .as_array()
                .is_some_and(|tools| !tools.is_empty())
        );
        assert_eq!(profiling_turn(1)["payload"]["tools"], json!([]));
    }
}

#[tokio::test]
async fn test_agentx_mooncake_live_mode_fails_closed() {
    let h = AIPerfHarness::new().await;
    let trace_file = create_mooncake_trace_file(
        h.artifact_dir.path(),
        &[
            json!({
                "session_id": "live-session", "assistant_responses": "live",
                "timestamp": 0, "messages": [{"role": "user", "content": "Hello"}],
                "output_length": 3
            }),
            json!({
                "session_id": "live-session", "assistant_responses": "live",
                "delay": 1000, "messages": [{"role": "user", "content": "Continue"}],
                "output_length": 1
            }),
        ],
    );
    let result = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --scenario inferencex-agentx-mvp --unsafe-override \
         --input-file {} --custom-dataset-type mooncake_trace \
         --request-count 2 --concurrency 1 --workers-max 1 \
         --trajectory-start-min-ratio 0.0 --trajectory-start-max-ratio 0.0 \
         --dispatch centralized --random-seed 7 --benchmark-duration 1 \
         --benchmark-grace-period 1 --tokenizer builtin --export-level raw --ui none \
         --no-gpu-telemetry --no-server-metrics --no-auto-plot",
        h.mock.url,
        trace_file.display(),
    ));
    let diagnostics = format!("{}{}", result.stdout, result.stderr);
    assert!(
        !result.success(),
        "live Mooncake replay was admitted: {diagnostics}"
    );
    assert!(
        diagnostics.contains(
            "does not support live assistant responses or conversation system/user context"
        ),
        "missing live-mode refusal: {diagnostics}"
    );
}

#[tokio::test]
async fn test_mooncake_trace_multi_turn_with_session_id() {
    let h = AIPerfHarness::new().await;
    let traces = vec![
        json!({"session_id": "session-1", "timestamp": 0, "input_length": 100, "output_length": 40}),
        json!({"session_id": "session-1", "delay": 500, "input_length": 150, "output_length": 50}),
        json!({"session_id": "session-2", "timestamp": 100, "input_length": 200, "output_length": 60}),
        json!({"session_id": "session-3", "timestamp": 200, "input_length": 80, "output_length": 30}),
        json!({"session_id": "session-3", "delay": 300, "input_length": 120, "output_length": 45}),
        json!({"session_id": "session-3", "delay": 400, "input_length": 90, "output_length": 35}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);
    let request_count = traces.len();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --request-count {} --fixed-schedule --workers-max 1 --ui simple",
        h.mock.url,
        trace_file.display(),
        request_count,
    ));

    assert_eq!(r.artifacts.request_count() as usize, request_count);
    // Python skips inputs.json for every mooncake trace, regardless of context mode.
    assert!(!r.artifacts.json().is_null());
    assert!(!r.artifacts.csv().is_empty());
    assert!(!r.artifacts.jsonl().is_empty());
    assert!(
        r.artifacts.inputs().is_null(),
        "mooncake trace datasets never emit inputs.json"
    );
}

#[tokio::test]
async fn test_mooncake_trace_block_size_override_replays_trace() {
    let h = AIPerfHarness::new().await;
    // input_length 48 with 3 hash blocks is consistent with block_size 16
    // (final block = 48 - 2*16 = 16) but not with the default 512.
    let traces = vec![
        json!({"input_length": 48, "output_length": 8, "hash_ids": [1, 2, 3], "timestamp": 100}),
        json!({"input_length": 48, "output_length": 8, "hash_ids": [4, 5, 6], "timestamp": 200}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);
    let request_count = traces.len();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --isl-block-size 16 --request-count {} \
         --workers-max 1 --export-level records --ui simple",
        h.mock.url,
        trace_file.display(),
        request_count,
    ));

    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as usize, request_count);
}

#[tokio::test]
async fn test_mooncake_trace_text_input_with_synthesis_speedup() {
    let h = AIPerfHarness::new().await;
    let traces = vec![
        json!({"timestamp": 1000, "text_input": "What is AI?", "output_length": 50}),
        json!({"timestamp": 2000, "text_input": "Explain quantum computing", "output_length": 100}),
        json!({"timestamp": 3000, "text_input": "How does machine learning work?", "output_length": 75}),
        json!({"timestamp": 4000, "text_input": "What are neural networks?", "output_length": 80}),
        json!({"timestamp": 5000, "text_input": "Describe the benefits of cloud computing", "output_length": 120}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);
    let request_count = traces.len();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --request-count {} --fixed-schedule --synthesis-speedup-ratio 2.0 \
         --workers-max 1 --ui simple",
        h.mock.url,
        trace_file.display(),
        request_count,
    ));

    assert_eq!(r.artifacts.request_count() as usize, request_count);
    assert!(has_trace_outputs(&r));
}

#[tokio::test]
async fn test_mooncake_synthesis_lax_timestamps_reach_auto_fixed_schedule() {
    let h = AIPerfHarness::new().await;
    for (name, timestamps) in [
        ("strings", [json!("1000"), json!("3000")]),
        ("booleans", [json!(false), json!(true)]),
    ] {
        let traces = vec![
            json!({"session_id":"a", "timestamp":timestamps[0], "text_input":"hello", "output_length":1}),
            json!({"session_id":"b", "timestamp":timestamps[1], "text_input":"world", "output_length":1}),
        ];
        let path = create_mooncake_trace_file(h.artifact_dir.path(), &traces);
        // Explicit trace + present timestamp promotes to fixed schedule; do not
        // mask that producer/consumer composition by authoring --fixed-schedule.
        let result = h.run_env_in(
            &format!(
                "--model mock-model --url {} --endpoint-type chat --input-file {} \
             --custom-dataset-type mooncake_trace --synthesis-speedup-ratio 2.0 \
             --request-count 2 --workers-max 1 --tokenizer builtin --random-seed 42 \
             --export-level raw --no-gpu-telemetry --no-server-metrics --no-auto-plot --ui none",
                h.mock.url,
                path.display()
            ),
            &format!("synthesis-{name}"),
            &[],
        );
        assert!(result.success(), "{name}: {}", result.stderr);
        let mut records = result.artifacts.raw_records();
        records.sort_by_key(|row| {
            row["metadata"]["conversation_id"]
                .as_str()
                .unwrap()
                .to_owned()
        });
        assert_eq!(records.len(), 2, "{name}");
        assert!(
            records.iter().all(|row| row["error"].is_null()),
            "{records:?}"
        );
        assert_eq!(records[0]["payload"]["messages"][0]["content"], "hello");
        assert_eq!(records[1]["payload"]["messages"][0]["content"], "world");
    }
}

/// `assistant_responses='live'` delta sessions depend on every earlier row of
/// their session, so a fixed-schedule timestamp offset fails closed end to
/// end instead of silently windowing the trace.
#[tokio::test]
async fn test_mooncake_live_trace_rejects_fixed_schedule_offsets() {
    let h = AIPerfHarness::new().await;
    let traces = vec![
        json!({"timestamp": 0, "session_id": "s", "assistant_responses": "live", "messages": [{"role": "user", "content": "hi"}], "output_length": 5}),
        json!({"timestamp": 100, "session_id": "s", "assistant_responses": "live", "messages": [{"role": "user", "content": "next"}], "output_length": 5}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --request-count 2 --fixed-schedule --fixed-schedule-start-offset 50 \
         --workers-max 1 --ui simple",
        h.mock.url,
        trace_file.display(),
    ));

    assert!(
        !r.success(),
        "live delta sessions must reject fixed-schedule offsets:\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    assert!(
        r.stdout
            .contains("cannot be combined with assistant_responses='live' entries"),
        "stdout must carry the fail-closed rejection, got:\n{}",
        r.stdout
    );
}

/// Recorded sessions have no inter-row delta dependency, so the same offsets
/// keep their ordinary session-aware first-turn windowing.
#[tokio::test]
async fn test_mooncake_recorded_trace_accepts_fixed_schedule_offsets() {
    let h = AIPerfHarness::new().await;
    let traces = vec![
        json!({"timestamp": 0, "session_id": "a", "messages": [{"role": "user", "content": "hi"}], "output_length": 5}),
        json!({"timestamp": 1000, "session_id": "b", "messages": [{"role": "user", "content": "next"}], "output_length": 5}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);

    // No --request-count: it would double as the dataset `entries` cap
    // (resolved_cli_entries), truncating the corpus to the first session
    // before the window applies. An unbounded fixed-schedule phase treats the
    // windowed trace itself as the run plan.
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --fixed-schedule --fixed-schedule-start-offset 500 \
         --workers-max 1 --ui simple",
        h.mock.url,
        trace_file.display(),
    ));

    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(
        r.artifacts.request_count() as usize,
        1,
        "only the session whose first turn enters the window is replayed"
    );
}

/// The oracle's everything-filtered error (upstream 0787354a): a
/// fixed-schedule offset window that excludes every trace entry fails the run
/// naming the source, the offsets, and the excluded count — never a downstream
/// empty-schedule error for a benchmark of zero requests.
#[tokio::test]
async fn test_mooncake_fixed_schedule_window_excluding_all_entries_fails_naming_offsets() {
    let h = AIPerfHarness::new().await;
    let traces = vec![
        json!({"timestamp": 0, "text_input": "first prompt", "output_length": 10}),
        json!({"timestamp": 100, "text_input": "second prompt", "output_length": 10}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);

    // No --request-count: it would double as the dataset `entries` cap
    // (resolved_cli_entries), truncating the corpus before the window applies
    // (see the recorded-offsets test above).
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --fixed-schedule --fixed-schedule-start-offset 2000 \
         --fixed-schedule-end-offset 4000 --workers-max 1 --ui none",
        h.mock.url,
        trace_file.display(),
    ));

    assert!(
        !r.success(),
        "an offset window excluding every entry must fail the run:\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    let combined = format!("{}\n{}", r.stdout, r.stderr);
    let expected = format!(
        "No trace entries remain in {} after filtering: 2 outside the fixed-schedule offset \
         window (start 2000 ms, end 4000 ms); check --fixed-schedule-start-offset and \
         --fixed-schedule-end-offset against the trace's timestamps.",
        trace_file.display()
    );
    assert!(
        combined.contains(&expected),
        "the run must fail with the oracle's everything-filtered message, got:\n{combined}"
    );
    assert!(
        !combined.contains("No conversations with valid first-turn timestamps")
            && !combined.contains("no conversations with valid first-turn timestamps"),
        "the misleading downstream error must not surface:\n{combined}"
    );
}

/// An authored `--request-count` caps a fixed-schedule trace's wire
/// requests. The effective bound is the smaller of the authored count and the
/// loaded, window-filtered trace's turn count (scheduling spec, "An authored
/// `requests` bound caps a fixed phase's wire requests"; timing-modes
/// reference, "`--request-count` caps wire requests after trace window filtering").
/// This deliberately departs from oracle 62510dc2b, which discards the
/// authored bound. The unbounded control replays all
/// four turns; `--request-count 2` sends exactly two.
#[tokio::test]
async fn test_fixed_schedule_authored_request_count_caps_trace_replay() {
    let h = AIPerfHarness::new().await;
    // Two sessions of two turns each: four total trace turns.
    let traces = vec![
        json!({"session_id": "s1", "timestamp": 0, "text_input": "s1 first", "output_length": 2}),
        json!({"session_id": "s2", "timestamp": 10, "text_input": "s2 first", "output_length": 2}),
        json!({"session_id": "s1", "timestamp": 30, "text_input": "s1 second", "output_length": 2}),
        json!({"session_id": "s2", "timestamp": 40, "text_input": "s2 second", "output_length": 2}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);
    // File `entries` never caps source rows. The explicit
    // four-entry scalar is harmless here; it is the authored request count,
    // not dataset entries, that bounds the fixed phase below the trace.
    let base_args = || {
        format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type mooncake_trace \
             --fixed-schedule --num-dataset-entries 4 --tokenizer builtin \
             --export-level raw --ui none --no-gpu-telemetry --no-server-metrics \
             --no-auto-plot --workers-max 1",
            h.mock.url,
            trace_file.display()
        )
    };
    // Control: with no authored count the trace already replays fully.
    let control = h.run_in(&base_args(), "control");
    assert!(
        control.success(),
        "unbounded control failed: {}",
        control.stderr
    );
    let control_raw = control.artifacts.raw_records();
    assert_eq!(
        control_raw.len(),
        4,
        "unbounded control must export every trace turn"
    );
    assert!(control_raw.iter().all(|row| row["error"].is_null()));

    // Witness: the authored `--request-count 2` caps the same trace at two
    // wires, below its four turns.
    let bounded = h.run_in(&format!("{} --request-count 2", base_args()), "bounded");
    assert!(bounded.success(), "bounded run failed: {}", bounded.stderr);
    let bounded_raw = bounded.artifacts.raw_records();
    assert!(bounded_raw.iter().all(|row| row["error"].is_null()));
    assert_eq!(
        bounded_raw.len(),
        2,
        "authored --request-count 2 must cap the 4-turn trace at 2 wires, got {}",
        bounded_raw.len()
    );
}

/// Control: duration enforcement on a fixed-schedule phase is
/// unchanged by the trace-dimension count bounds — the phase still ends at
/// the authored duration with later scheduled turns unsent.
#[tokio::test]
async fn test_fixed_schedule_duration_bound_still_ends_phase() {
    let h = AIPerfHarness::new().await;
    // Two turns inside the duration window, two far outside it.
    let traces = vec![
        json!({"session_id": "s1", "timestamp": 0, "text_input": "s1 first", "output_length": 2}),
        json!({"session_id": "s1", "timestamp": 1500, "text_input": "s1 second", "output_length": 2}),
        json!({"session_id": "s2", "timestamp": 9000, "text_input": "s2 first", "output_length": 2}),
        json!({"session_id": "s2", "timestamp": 10000, "text_input": "s2 second", "output_length": 2}),
    ];
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);
    let r = h.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type mooncake_trace \
             --fixed-schedule --benchmark-duration 3 --tokenizer builtin \
             --export-level raw --ui none --no-gpu-telemetry --no-server-metrics \
             --no-auto-plot --workers-max 1",
            h.mock.url,
            trace_file.display()
        ),
        60,
    );
    assert!(r.success(), "duration-bounded run failed: {}", r.stderr);
    let raw = r.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        2,
        "phase must end at the authored duration, got {} wires",
        raw.len()
    );
    assert!(raw.iter().all(|row| row["error"].is_null()));
    assert!(
        raw.iter()
            .all(|row| row["metadata"]["conversation_id"] == "s1"),
        "only the turns inside the duration window may fire: {raw:?}"
    );
}
