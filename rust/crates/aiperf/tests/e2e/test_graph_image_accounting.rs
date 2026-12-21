// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `num_images` accounting across graph-node and compiled non-DAG dispatch paths.
//!
//! Graph dispatch establishes the wire image count from the node's authored
//! prompt program when it can, and otherwise leaves it unknown so the transport
//! derives it by parsing the serialized body. Embedded graph audio also pins
//! source-measured duration and RTFx against actual retained request bytes, with
//! unknown/dynamic sources kept absent.
//!
//! Image counts are checked against real per-record output, because a wrongly
//! claimed zero is filtered out rather than reported and would otherwise vanish
//! silently from a run that completes successfully:
//!
//! - A WEKA-trace graph reconstructs its prompts from text-only segments, so
//!   every node reports a known zero and no image metric is recorded.
//! - A `dag_jsonl` graph retains an authored message array verbatim, and a
//!   `conditional_graph` node splices a channel a trace's `initial_state` seeds
//!   verbatim. Both can carry `image_url` parts the graph layer never inspects,
//!   and both must still be counted through the parse fallback.
//! - A non-DAG `mooncake_trace` Messages row establishes its image count in the
//!   compiled dataset, which the transport records without reparsing the body.

use crate::common;
use common::*;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

fn embedded_wav() -> Vec<u8> {
    // Exactly 80 mono 16-bit PCM samples at 8 kHz: 0.01 seconds of real audio.
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&196_u32.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&8_000_u32.to_le_bytes());
    wav.extend_from_slice(&16_000_u32.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&160_u32.to_le_bytes());
    wav.resize(204, 0);
    wav
}

fn audio_part(data: &str) -> Value {
    json!({"type": "input_audio", "input_audio": {"data": data, "format": "wav"}})
}

fn audio_session(id: &str, parts: Vec<Value>) -> Value {
    json!({
        "session_id": id,
        "turns": [{
            "model": DEFAULT_MODEL,
            "messages": [{"role": "user", "content": parts}],
            "streaming": false,
            "max_tokens": 4,
        }],
    })
}

/// One 64-token block per authored hash id, so `in` divides evenly.
const BLOCK: u64 = 64;

/// A `dag_jsonl` session whose single turn authors `images` `image_url` content
/// parts alongside its text. The graph layer keeps this array as opaque raw
/// wire, so the count is recoverable only from the serialized body.
fn image_session(images: usize) -> Value {
    let mut content = vec![json!({"type": "text", "text": "describe these"})];
    for index in 0..images {
        content.push(json!({
            "type": "image_url",
            "image_url": {"url": format!("https://example.invalid/{index}.png")},
        }));
    }
    json!({
        "session_id": "images",
        "turns": [{
            "model": DEFAULT_MODEL,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 4,
        }],
    })
}

/// A single-node `conditional_graph` whose prompt is exactly one channel
/// reference, over a trace whose `initial_state` seeds that channel with
/// `images` `image_url` parts.
///
/// `@messages` compiles to exactly `[PromptItem::Splice]` — no raw-message item
/// — and `channel_value` seeds a messages-typed channel from the authored array
/// verbatim, so this is the shape that carries images with nothing on the graph
/// path ever inspecting them.
fn spliced_image_graph(images: usize) -> String {
    let mut parts = vec![r#"{"type": "text", "text": "describe these"}"#.to_string()];
    for index in 0..images {
        parts.push(format!(
            r#"{{"type": "image_url", "image_url": {{"url": "https://example.invalid/{index}.png"}}}}"#
        ));
    }
    format!(
        "graph:\n  \
           state:\n    messages: {{type: messages, reducer: add_messages}}\n    \
           reply: {{type: text}}\n  \
           nodes:\n    ask:\n      node_type: llm\n      prompt: [\"@messages\"]\n      \
             output: reply\n      streaming: false\n      max_tokens: 4\n  \
           edges:\n    - {{source: START, target: ask}}\n\
         traces:\n  - id: t-img\n    initial_state:\n      \
             messages: [{{\"role\": \"user\", \"content\": [{}]}}]\n",
        parts.join(", ")
    )
}

/// A minimal text-only WEKA trace: the loader rebuilds its prompt from text
/// segments, so the graph node's prompt program has no raw-message item.
fn text_only_weka_trace() -> (tempfile::TempDir, String) {
    let trace = json!({
        "id": "text-only",
        "models": [DEFAULT_MODEL],
        "block_size": BLOCK,
        "hash_id_scope": "global",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": [{
            "t": 0.0,
            "type": "n",
            "model": DEFAULT_MODEL,
            "in": BLOCK * 2,
            "out": 4,
            "hash_ids": [1, 2],
            "input_types": ["text"],
            "output_types": ["text"],
            "stop": "end",
            "api_time": 0.01,
            "think_time": 0.0,
        }],
    });
    let dir = tempfile::tempdir().expect("weka fixture tempdir");
    std::fs::write(
        dir.path().join("trace-000.json"),
        serde_json::to_vec(&trace).expect("serialize weka trace"),
    )
    .expect("write weka trace");
    let path = dir.path().display().to_string();
    (dir, path)
}

/// Per-record `num_images` values, treating an absent metric as "no image count
/// recorded" (the runtime drops a zero count rather than emitting it).
fn record_image_counts(records: &[Value]) -> Vec<Option<f64>> {
    records
        .iter()
        .map(|record| record["metrics"]["num_images"]["value"].as_f64())
        .collect()
}

#[tokio::test]
async fn a_text_only_graph_run_records_no_image_metric() {
    let h = AIPerfHarness::new().await;
    let (_fixture, input) = text_only_weka_trace();
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --input-file {input} \
             --custom-dataset-type weka_trace --replay-engine graph --num-conversations 2 --concurrency 1 \
             --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "weka graph run failed: {}", r.stderr);

    let records = r.artifacts.jsonl();
    assert!(!records.is_empty(), "run produced no records");
    assert_eq!(
        record_image_counts(&records),
        vec![None; records.len()],
        "a text-only graph node must not report any images"
    );
    assert!(
        r.artifacts.json()["num_images"].is_null(),
        "a text-only graph run must not emit a num_images summary"
    );
}

#[tokio::test]
async fn authored_raw_messages_carrying_images_are_still_counted() {
    const IMAGES: usize = 2;

    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "images.dag.jsonl",
        &[image_session(IMAGES)],
    )
    .display()
    .to_string();
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --input-file {input} \
             --custom-dataset-type dag_jsonl --num-conversations 1 --concurrency 1 \
             --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "dag graph run failed: {}", r.stderr);

    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 1, "expected one record, got {records:?}");
    assert_eq!(
        record_image_counts(&records),
        vec![Some(IMAGES as f64)],
        "authored image parts ride in opaque raw messages, so the parse fallback \
         is the only thing that can count them"
    );
    assert_eq!(
        r.artifacts.json()["num_images"]["avg"].as_f64(),
        Some(IMAGES as f64),
        "the summary must agree with the per-record counts"
    );
}

#[tokio::test]
async fn anthropic_tool_result_images_are_recorded() {
    let image =
        || json!({"type":"image","source":{"type":"url","url":"https://example.invalid/tool.png"}});
    let messages = json!([{
        "role":"user",
        "content":[
            {"type":"tool_result","tool_use_id":"tool-1","content":[
                {"type":"text","text":"screenshot"},
                image(),
                image(),
            ]},
            image(),
        ],
    }]);
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "anthropic_tool_images.dag.jsonl",
        &[json!({
            "session_id":"anthropic-tool-images",
            "turns":[{
                "model":DEFAULT_MODEL,
                "messages":messages,
                "streaming":false,
                "max_tokens":4,
            }],
        })],
    )
    .display()
    .to_string();
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type messages --streaming false \
             --tokenizer builtin --input-file {input} --custom-dataset-type dag_jsonl \
             --num-conversations 1 --concurrency 1 --export-level raw --ui simple",
            h.mock.url,
        ),
        300,
    );
    assert!(
        r.success(),
        "Anthropic tool-result image run failed: {}",
        r.stderr
    );

    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 1, "expected one record, got {records:?}");
    assert_eq!(record_image_counts(&records), vec![Some(3.0)]);
    assert_eq!(
        r.artifacts.json()["num_images"]["avg"].as_f64(),
        Some(3.0),
        "the summary must include nested tool-result and direct images"
    );
}

#[tokio::test]
async fn anthropic_tool_result_images_are_recorded_through_compiled_mooncake_input() {
    let image =
        || json!({"type":"image","source":{"type":"url","url":"https://example.invalid/tool.png"}});
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "anthropic_tool_images.mooncake.jsonl",
        &[json!({
            "timestamp":0,
            "session_id":"anthropic-tool-images-compiled",
            "messages":[{
                "role":"user",
                "content":[
                    {"type":"tool_result","tool_use_id":"tool-1","content":[
                        {"type":"text","text":"screenshot"},
                        image(),
                        image(),
                    ]},
                    image(),
                ],
            }],
            "output_length":4,
        })],
    )
    .display()
    .to_string();
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type messages --streaming false \
             --tokenizer builtin --input-file {input} --custom-dataset-type mooncake_trace \
             --request-count 1 --fixed-schedule --workers-max 1 --export-level raw --ui simple",
            h.mock.url,
        ),
        300,
    );
    assert!(
        r.success(),
        "compiled Mooncake Anthropic tool-result image run failed: {}",
        r.stderr
    );

    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 1, "expected one record, got {records:?}");
    assert_eq!(record_image_counts(&records), vec![Some(3.0)]);
    assert_eq!(
        r.artifacts.json()["num_images"]["avg"].as_f64(),
        Some(3.0),
        "the compiled dataset transport and summary must include all three images"
    );
}

#[tokio::test]
async fn textless_responses_graph_input_preserves_absent_isl() {
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "image_only.dag.jsonl",
        &[json!({
            "session_id": "image-only",
            "turns": [{
                "model": DEFAULT_MODEL,
                "messages": [{"role": "user", "content": [{
                    "type": "input_image", "image_url": "https://example.invalid/image.png"
                }]}],
                "max_tokens": 2
            }]
        })],
    )
    .display()
    .to_string();
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type responses --streaming false \
         --tokenizer builtin --input-file {input} \
         --custom-dataset-type dag_jsonl --num-conversations 1 --concurrency 1 \
         --export-level raw --ui simple",
            h.mock.url,
        ),
        300,
    );
    assert!(
        r.success(),
        "image-only Responses graph failed: {}",
        r.stderr
    );
    let records = r.artifacts.jsonl();
    assert_eq!(
        records.len(),
        1,
        "expected one completed record: {records:?}"
    );
    assert!(
        records[0]["metrics"].get("input_sequence_length").is_none(),
        "absent ISL became measured zero: {}",
        records[0]
    );
    assert!(
        records[0]["metrics"]["output_sequence_length"]["value"]
            .as_f64()
            .is_some_and(|value| value > 0.0)
    );
    let summary = r.artifacts.json();
    assert!(summary.get("input_sequence_length").is_none());
    assert!(summary.get("total_input_sequence_length").is_none());
    assert!(
        summary["output_sequence_length"]["avg"]
            .as_f64()
            .is_some_and(|value| value > 0.0),
        "summary must retain positive OSL alongside absent ISL: {summary}"
    );
}

#[tokio::test]
async fn native_graph_issue_artifacts_preserve_actual_time_and_metric_visibility() {
    let h = AIPerfHarness::new().await;
    let messages = json!([{"role": "user", "content": "accepted native issue witness"}]);
    let input = write_jsonl(
        h.artifact_path(),
        "issue.dag.jsonl",
        &[json!({
            "session_id": "issue-session",
            "turns": [{"model": DEFAULT_MODEL, "messages": messages, "streaming": false, "max_tokens": 4}],
        })],
    );
    for (path, disabled) in [("flat-enabled", "0"), ("general", "1")] {
        for (scope, bound) in [
            ("budgeted", "--request-count 2"),
            ("uncapped", "--num-conversations 2"),
        ] {
            for developer in [false, true] {
                let enabled = if developer { "true" } else { "false" };
                let arm = format!("issue-{path}-{scope}-dev-{developer}");
                let r = h.run_env_in(&format!(
                    "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming false \
                     --input-file {} --custom-dataset-type dag_jsonl {bound} \
                     --warmup-request-count 1 --concurrency 1 --workers-max 1 \
                     --tokenizer builtin --export-level raw --ui simple --random-seed 7 --slice-duration 3600",
                    h.mock.url, input.display(),
                ), &arm, &[
                    ("AIPERF_DISABLE_FLATGRAPH", disabled),
                    ("AIPERF_DEV_MODE", enabled),
                    ("AIPERF_DEV_SHOW_INTERNAL_METRICS", enabled),
                    ("AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS", "false"),
                ]);
                assert!(r.success(), "{arm}: {}", r.stderr);
                let records = r.artifacts.jsonl();
                let raw = r.artifacts.raw_records();
                let summary = r.artifacts.json();
                let slices: Value = serde_json::from_str(
                    &std::fs::read_to_string(
                        r.artifacts
                            .dir
                            .join("profile_export_aiperf_timeslices.json"),
                    )
                    .unwrap(),
                )
                .unwrap();
                // Retain the fixed-input artifacts before any content/formula
                // assertion, including when only a partial arm reaches the oracle.
                eprintln!(
                    "native-graph-issue artifact inputs {}",
                    json!({"arm":arm, "stage":"before-assertions", "records":records, "raw":raw, "slices":slices, "summary_credit":summary["credit_to_start_latency"], "summary_effective":summary["effective_latency"]})
                );
                assert_eq!(
                    records.len(),
                    3,
                    "one warmup and two profiling: {records:?}"
                );
                assert_eq!(raw.len(), records.len());
                let mut expected_credit = Vec::new();
                let mut expected_effective = Vec::new();
                for record in &records {
                    assert!(record.get("error").is_none_or(Value::is_null), "{record}");
                    let metadata = &record["metadata"];
                    let id = metadata["x_request_id"].as_str().unwrap();
                    let wire = raw
                        .iter()
                        .find(|row| row["metadata"]["x_request_id"] == id)
                        .unwrap();
                    assert_eq!(wire["status"], 200);
                    assert_eq!(
                        wire["payload"]["messages"], messages,
                        "actual dispatched request"
                    );
                    let issue = metadata["credit_issued_monotonic_ns"]
                        .as_i64()
                        .expect("accepted native issue must be present, including uncapped");
                    let start = metadata["request_start_monotonic_ns"].as_i64().unwrap();
                    let end = metadata["request_end_monotonic_ns"].as_i64().unwrap();
                    assert!(issue <= start && start <= end, "{record}");
                    // RawRecordMetadata exposes the serde monotonic names,
                    // not its shorter internal Rust field names. These are
                    // client artifact observations, not HTTP payload fields.
                    assert_eq!(
                        wire["metadata"]["credit_issued_monotonic_ns"].as_i64(),
                        Some(issue)
                    );
                    assert_eq!(
                        wire["metadata"]["request_start_monotonic_ns"].as_i64(),
                        Some(start)
                    );
                    assert_eq!(
                        wire["metadata"]["request_end_monotonic_ns"].as_i64(),
                        Some(end)
                    );
                    let credit = (start - issue) as f64 / 1e6;
                    // EffectiveLatency ends at the last retained raw response,
                    // not transport closure or necessarily the last content. Raw
                    // perf timestamps have a different epoch: project their
                    // request-relative offset onto the metadata clock first.
                    let last_response = wire["responses"].as_array().unwrap().last().unwrap();
                    let response_offset = last_response["perf_ns"].as_i64().unwrap()
                        - wire["start_perf_ns"].as_i64().unwrap();
                    let response_end = start + response_offset;
                    assert!((start..=end).contains(&response_end), "{wire}");
                    let effective = (response_end - issue) as f64 / 1e6;
                    for (tag, expected) in [
                        ("credit_to_start_latency", credit),
                        ("effective_latency", effective),
                    ] {
                        if developer {
                            assert_eq!(record["metrics"][tag]["unit"], "ms");
                            let actual = record["metrics"][tag]["value"].as_f64().unwrap();
                            assert!(
                                (actual - expected).abs() <= 1e-8 * expected.max(1.0),
                                "{record}"
                            );
                        } else {
                            assert!(
                                record["metrics"].get(tag).is_none(),
                                "default record metric gate: {record}"
                            );
                        }
                    }
                    // This real-clock CLI run has its normal UTC anchor. Check
                    // the SAME projection on issue/start, allowing epoch-float
                    // ns rounding rather than inventing an epoch or backdating.
                    let utc_issue = metadata["credit_issued_ns"]
                        .as_f64()
                        .expect("real UTC anchor");
                    let utc_start = metadata["request_start_ns"].as_f64().unwrap();
                    assert!(((utc_start - utc_issue) - (start - issue) as f64).abs() <= 1024.0);
                    let utc_end = metadata["request_end_ns"].as_f64().unwrap();
                    assert!(((utc_end - utc_start) - response_offset as f64).abs() <= 1024.0);
                    if metadata["benchmark_phase"] == "profiling" {
                        expected_credit.push(credit);
                        expected_effective.push(effective);
                    }
                }
                assert_eq!(
                    expected_credit.len(),
                    2,
                    "warmup is not a profiling contribution"
                );
                for (tag, expected) in [
                    ("credit_to_start_latency", expected_credit),
                    ("effective_latency", expected_effective),
                ] {
                    let expected_avg = expected.iter().sum::<f64>() / expected.len() as f64;
                    let actual = summary[tag]["avg"]
                        .as_f64()
                        .expect("default summary visibility");
                    assert_eq!(summary[tag]["unit"], "ms");
                    assert!(
                        (actual - expected_avg).abs() <= 1e-8 * expected_avg.max(1.0),
                        "{summary}"
                    );
                }
                let slice_rows = slices["timeslices"].as_array().unwrap();
                assert!(
                    !slice_rows.is_empty(),
                    "visibility requires actual slices: {slices}"
                );
                let mut sliced_requests = 0;
                for slice in slice_rows {
                    let contributions = slice["request_latency"]["count"]
                        .as_u64()
                        .expect("each retained slice has measured request latency contributions");
                    assert!(contributions > 0, "empty profiling slice: {slice}");
                    sliced_requests += contributions;
                    for tag in ["effective_latency", "credit_to_start_latency"] {
                        assert_eq!(
                            slice.get(tag).is_some(),
                            developer,
                            "timeslice visibility: {slice}"
                        );
                    }
                }
                assert_eq!(
                    sliced_requests, 2,
                    "timeslices retain both profiling requests, not warmup: {slices}"
                );
                eprintln!(
                    "native-graph-issue artifact witness {}",
                    json!({"arm":arm, "records":records, "raw":raw, "slices":slices, "summary_credit":summary["credit_to_start_latency"], "summary_effective":summary["effective_latency"]})
                );
            }
        }
    }
}

#[tokio::test]
async fn authored_graph_wav_records_measured_audio_duration_and_rtfx() {
    let h = AIPerfHarness::new().await;
    let wav = embedded_wav();
    let encoded = STANDARD.encode(&wav);
    let input = write_jsonl(
        h.artifact_path(),
        "audio.dag.jsonl",
        &[audio_session(
            "audio",
            vec![
                json!({"type": "text", "text": "describe the audio"}),
                audio_part(&encoded),
            ],
        )],
    );
    for (arm, disabled) in [("flat-enabled", "0"), ("general", "1")] {
        let r = h.run_env_in(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming false \
                 --input-file {} --custom-dataset-type dag_jsonl --num-conversations 2 \
                 --warmup-request-count 1 --concurrency 1 --workers-max 1 \
                 --tokenizer builtin --export-level raw --ui simple --random-seed 7",
                h.mock.url,
                input.display()
            ),
            arm,
            &[("AIPERF_DISABLE_FLATGRAPH", disabled)],
        );
        assert!(r.success(), "{arm} graph audio failed: {}", r.stderr);
        let records = r.artifacts.jsonl();
        let raw = r.artifacts.raw_records();
        assert_eq!(
            records.len(),
            3,
            "one warmup and two profiling records: {records:?}"
        );
        assert_eq!(raw.len(), records.len());
        for (phase, expected) in [("warmup", 1), ("profiling", 2)] {
            assert_eq!(
                records
                    .iter()
                    .filter(|row| row["metadata"]["benchmark_phase"] == phase)
                    .count(),
                expected
            );
        }
        for record in &records {
            assert!(record.get("error").is_none_or(Value::is_null), "{record}");
            let id = record["metadata"]["x_request_id"].as_str().unwrap();
            let wire = raw
                .iter()
                .find(|row| row["metadata"]["x_request_id"] == id)
                .expect("matching raw request");
            assert_eq!(wire["status"], 200);
            let observed = wire["payload"]["messages"][0]["content"][1]["input_audio"]["data"]
                .as_str()
                .unwrap();
            assert_eq!(observed, encoded);
            let dispatched_audio = STANDARD.decode(observed).unwrap();
            assert_eq!(dispatched_audio, wav);
            let duration = aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(
                &dispatched_audio,
            )
            .expect("duration of the WAV bytes actually dispatched");
            assert_eq!(duration, 0.01);
            let metrics = &record["metrics"];
            assert_eq!(metrics["audio_duration"]["unit"], "sec");
            assert_eq!(metrics["audio_duration"]["value"].as_f64(), Some(duration));
            assert_eq!(metrics["request_latency"]["unit"], "ms");
            assert_eq!(metrics["rtfx"]["unit"], "ratio");
            let latency_ms = metrics["request_latency"]["value"].as_f64().unwrap();
            let rtfx = metrics["rtfx"]["value"].as_f64().unwrap();
            assert!(latency_ms.is_finite() && latency_ms > 0.0);
            let expected = duration / (latency_ms / 1_000.0);
            assert!(
                rtfx.is_finite()
                    && rtfx > 0.0
                    && (rtfx - expected).abs() <= 1e-8 * expected.max(1.0),
                "{record}"
            );
        }
        let summary = r.artifacts.json();
        assert_eq!(summary["audio_duration"]["avg"].as_f64(), Some(0.01));
        assert_eq!(
            summary["audio_duration"]["count"], 2,
            "warmup must not enter profiling summary"
        );
        assert!(
            summary["rtfx"]["avg"]
                .as_f64()
                .is_some_and(|value| value.is_finite() && value > 0.0)
        );
        eprintln!(
            "graph-audio artifact witness {}",
            json!({
                "arm": arm, "records": records,
                "payloads": raw.iter().map(|row| &row["payload"]).collect::<Vec<_>>(),
                "audio_summary": summary["audio_duration"], "rtfx_summary": summary["rtfx"],
            })
        );
    }
}

#[tokio::test]
async fn kserve_chat_graph_wav_records_measured_audio_duration_and_rtfx() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 64,
        ..MockServerConfig::default()
    })
    .await;
    let wav = embedded_wav();
    let encoded = STANDARD.encode(&wav);
    let input = write_jsonl(
        h.artifact_path(),
        "kserve_audio.dag.jsonl",
        &[audio_session(
            "kserve-audio",
            vec![
                json!({"type": "text", "text": "describe the audio"}),
                audio_part(&encoded),
            ],
        )],
    );
    for (arm, disabled) in [("flat-enabled", "0"), ("general", "1")] {
        h.mock.state.clear_request_captures();
        let result = h.run_env_in(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type kserve_chat --streaming false \
                 --input-file {} --custom-dataset-type dag_jsonl --num-conversations 2 \
                 --warmup-request-count 1 --concurrency 1 --workers-max 1 \
                 --tokenizer builtin --export-level raw --ui simple --random-seed 7",
                h.mock.url,
                input.display(),
            ),
            arm,
            &[("AIPERF_DISABLE_FLATGRAPH", disabled)],
        );
        assert!(result.success(), "{arm}: {}", result.stderr);
        let records = result.artifacts.jsonl();
        let raw = result.artifacts.raw_records();
        assert_eq!(records.len(), 3, "one warmup and two profiling rows");
        assert_eq!(raw.len(), records.len());
        for (phase, count) in [("warmup", 1), ("profiling", 2)] {
            assert_eq!(
                records
                    .iter()
                    .filter(|row| row["metadata"]["benchmark_phase"] == phase)
                    .count(),
                count
            );
        }
        let received: Vec<_> = h
            .mock
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| capture.method == "POST")
            .collect();
        assert_eq!(received.len(), records.len());
        assert!(
            received
                .iter()
                .all(|capture| capture.route == "/openai/v1/chat/completions")
        );
        let mut measured = Vec::new();
        // Prove every HTTP/phase/payload premise BEFORE requiring any metric.
        // The tests-only pre-feature witness must fail solely on missing audio.
        for record in &records {
            assert!(record.get("error").is_none_or(Value::is_null), "{record}");
            let id = record["metadata"]["x_request_id"].as_str().unwrap();
            let wire = raw
                .iter()
                .find(|row| row["metadata"]["x_request_id"] == id)
                .expect("raw row for actual request");
            assert_eq!(wire["status"], 200);
            let capture = received
                .iter()
                .find(|capture| capture.header("x-request-id") == Some(id.as_bytes()))
                .expect("KServe route received this request id");
            let server_payload: Value = serde_json::from_slice(&capture.body).unwrap();
            assert_eq!(server_payload, wire["payload"]);
            let observed = server_payload["messages"][0]["content"][1]["input_audio"]["data"]
                .as_str()
                .unwrap();
            assert_eq!(observed, encoded);
            let dispatched_audio = STANDARD.decode(observed).unwrap();
            assert_eq!(dispatched_audio, wav);
            let duration = aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(
                &dispatched_audio,
            )
            .unwrap();
            assert_eq!(duration, 0.01);
            measured.push((record, duration));
        }
        eprintln!(
            "kserve-audio premetric witness {}",
            json!({
                "arm": arm, "records": records,
                "received_payloads": received.iter().map(|capture| serde_json::from_slice::<Value>(&capture.body).unwrap()).collect::<Vec<_>>(),
            })
        );
        for (record, duration) in measured {
            let metrics = &record["metrics"];
            let audio = metrics.get("audio_duration").expect(
                "Chat-policy KServe must record audio_duration after successful retained-WAV HTTP",
            );
            assert_eq!(audio["unit"], "sec");
            assert_eq!(audio["value"].as_f64(), Some(duration));
            assert_eq!(metrics["request_latency"]["unit"], "ms");
            assert_eq!(metrics["rtfx"]["unit"], "ratio");
            let latency = metrics["request_latency"]["value"].as_f64().unwrap();
            let rtfx = metrics["rtfx"]["value"].as_f64().unwrap();
            assert!(latency.is_finite() && latency > 0.0);
            let expected = duration / (latency / 1_000.0);
            assert!(
                rtfx.is_finite()
                    && rtfx > 0.0
                    && (rtfx - expected).abs() <= 1e-8 * expected.max(1.0),
                "{record}"
            );
        }
        let summary = result.artifacts.json();
        assert_eq!(summary["audio_duration"]["avg"].as_f64(), Some(0.01));
        assert_eq!(summary["audio_duration"]["count"], 2);
        assert!(
            summary["rtfx"]["avg"]
                .as_f64()
                .is_some_and(|value| value.is_finite() && value > 0.0)
        );
        eprintln!(
            "kserve-audio metric witness {}",
            json!({
                "arm": arm, "records": records,
                "audio_summary": summary["audio_duration"], "rtfx_summary": summary["rtfx"],
            })
        );
    }
}

async fn responses_graph_wav_positive(native_parts: bool) {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 64,
        ..MockServerConfig::default()
    })
    .await;
    let wav = embedded_wav();
    let encoded = STANDARD.encode(&wav);
    let vocabulary = if native_parts {
        "native-parts"
    } else {
        "raw-chat-parts"
    };
    let text_type = if native_parts { "input_text" } else { "text" };
    let input = write_jsonl(
        h.artifact_path(),
        &format!("responses-{vocabulary}.dag.jsonl"),
        &[audio_session(
            "responses-audio",
            vec![
                json!({"type":text_type,"text":"retained Responses WAV"}),
                audio_part(&encoded),
            ],
        )],
    );
    for (path, disabled) in [("flat-enabled", "0"), ("general", "1")] {
        let arm = format!("responses-{vocabulary}-{path}");
        h.mock.state.clear_request_captures();
        let result = h.run_env_in(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type responses --streaming false \
             --input-file {} --custom-dataset-type dag_jsonl --num-conversations 2 \
             --warmup-request-count 1 --concurrency 1 --workers-max 1 \
             --tokenizer builtin --export-level raw --ui simple --random-seed 7",
                h.mock.url,
                input.display(),
            ),
            &arm,
            &[("AIPERF_DISABLE_FLATGRAPH", disabled)],
        );
        assert!(result.success(), "{arm}: {}", result.stderr);
        let records = result.artifacts.jsonl();
        let raw = result.artifacts.raw_records();
        let received: Vec<_> = h
            .mock
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| capture.method == "POST")
            .collect();
        eprintln!(
            "responses-audio input witness {}",
            json!({
                "arm":arm,"stage":"before-premises","records":records,"raw":raw,
                "received_payloads":received.iter().map(|capture| serde_json::from_slice::<Value>(&capture.body).unwrap()).collect::<Vec<_>>(),
            })
        );
        assert_eq!(records.len(), 3, "one warmup and two profiling rows");
        assert_eq!(raw.len(), records.len());
        assert_eq!(received.len(), records.len());
        assert!(
            received
                .iter()
                .all(|capture| capture.route == "/v1/responses")
        );
        for (phase, count) in [("warmup", 1), ("profiling", 2)] {
            assert_eq!(
                records
                    .iter()
                    .filter(|row| row["metadata"]["benchmark_phase"] == phase)
                    .count(),
                count
            );
        }
        let mut measured = Vec::new();
        // Every retained-byte/header/phase premise must pass before the baseline
        // can fail at missing audio metrics. A later arm is never implied.
        for record in &records {
            assert!(record.get("error").is_none_or(Value::is_null), "{record}");
            let id = record["metadata"]["x_request_id"].as_str().unwrap();
            let wire = raw
                .iter()
                .find(|row| row["metadata"]["x_request_id"] == id)
                .unwrap();
            assert_eq!(wire["status"], 200);
            let capture = received
                .iter()
                .find(|capture| capture.header("x-request-id") == Some(id.as_bytes()))
                .expect("Responses received the actual request UUID header");
            let payload: Value = serde_json::from_slice(&capture.body).unwrap();
            assert_eq!(payload, wire["payload"]);
            assert_eq!(
                payload["input"][0]["content"][0]["type"], text_type,
                "authored vocabulary is not rewritten"
            );
            let retained = payload["input"][0]["content"][1]["input_audio"]["data"]
                .as_str()
                .unwrap();
            assert_eq!(retained, encoded);
            let held = STANDARD.decode(retained).unwrap();
            assert_eq!(held, wav);
            let duration =
                aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(&held)
                    .unwrap();
            assert_eq!(duration, 0.01);
            measured.push((record, duration));
        }
        eprintln!(
            "responses-audio premetric witness {}",
            json!({"arm":arm,"records":records,"raw":raw,"premises":"HTTP UUID/status/body/retained WAV/phase all passed"})
        );
        for (record, duration) in measured {
            let metrics = &record["metrics"];
            let audio = metrics.get("audio_duration").expect("ordinary retained Responses WAV must record audio_duration after successful HTTP premises");
            assert_eq!(audio["unit"], "sec");
            assert_eq!(audio["value"].as_f64(), Some(duration));
            assert_eq!(metrics["request_latency"]["unit"], "ms");
            assert_eq!(metrics["rtfx"]["unit"], "ratio");
            let latency = metrics["request_latency"]["value"].as_f64().unwrap();
            let rtfx = metrics["rtfx"]["value"].as_f64().unwrap();
            assert!(latency.is_finite() && latency > 0.0);
            let expected = duration / (latency / 1000.0);
            assert!(
                rtfx.is_finite()
                    && rtfx > 0.0
                    && (rtfx - expected).abs() <= 1e-8 * expected.max(1.0),
                "{record}"
            );
        }
        let summary = result.artifacts.json();
        assert_eq!(summary["audio_duration"]["avg"].as_f64(), Some(0.01));
        assert_eq!(summary["audio_duration"]["count"], 2, "warmup is excluded");
        assert!(
            summary["rtfx"]["avg"]
                .as_f64()
                .is_some_and(|value| value.is_finite() && value > 0.0)
        );
        eprintln!(
            "responses-audio metric witness {}",
            json!({"arm":arm,"records":records,"raw":raw,"audio_summary":summary["audio_duration"],"rtfx_summary":summary["rtfx"]})
        );
    }
}

#[tokio::test]
async fn responses_native_parts_graph_wav_records_measured_audio_duration_and_rtfx() {
    responses_graph_wav_positive(true).await;
}

#[tokio::test]
async fn responses_raw_chat_parts_graph_wav_records_measured_audio_duration_and_rtfx() {
    responses_graph_wav_positive(false).await;
}

fn graph_audio_control_diagnostics(result: &RunResult) -> Value {
    use std::io::{Read, Seek, SeekFrom};
    const LIMIT: u64 = 65_536;
    let clipped = |text: &str| {
        aiperf_core::model::exchange::redact::redact_diagnostic(
            text.chars().take(LIMIT as usize).collect::<String>(),
        )
    };
    let artifacts: Vec<_> = [
        "**/*profile_export_raw.jsonl", "**/*profile_export.jsonl",
        "**/*error*.jsonl", "**/aiperf-v2.json", "**/aiperf.log",
    ].into_iter().map(|pattern| {
        let Some(path) = result.artifacts.find_file(pattern) else {
            return json!({"pattern":pattern,"status":"missing"});
        };
        let content = (|| -> std::io::Result<(String,bool)> {
            let mut file = std::fs::File::open(&path)?;
            let len = file.metadata()?.len();
            file.seek(SeekFrom::Start(len.saturating_sub(LIMIT)))?;
            let mut bytes = Vec::new();
            file.take(LIMIT).read_to_end(&mut bytes)?;
            Ok((String::from_utf8_lossy(&bytes).into_owned(),len > LIMIT))
        })();
        match content {
            Ok((text,truncated)) => json!({"pattern":pattern,"path":path,"status":"read","tail_truncated":truncated,"text":clipped(&text)}),
            Err(error) => json!({"pattern":pattern,"path":path,"status":"read_failed","error":clipped(&error.to_string())}),
        }
    }).collect();
    json!({"exit_code":result.exit_code,"stdout":clipped(&result.stdout),"stderr":clipped(&result.stderr),"artifacts":artifacts})
}

#[tokio::test]
async fn responses_graph_audio_observes_retained_input_not_dropped_or_decoy_media() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 64,
        ..MockServerConfig::default()
    })
    .await;
    let wav_a = embedded_wav();
    let mut wav_b = embedded_wav();
    wav_b[4..8].copy_from_slice(&356_u32.to_le_bytes());
    wav_b[40..44].copy_from_slice(&320_u32.to_le_bytes());
    wav_b.resize(364, 0);
    assert_eq!(
        aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(&wav_a).unwrap(),
        0.01
    );
    assert_eq!(
        aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(&wav_b).unwrap(),
        0.02
    );
    let a = STANDARD.encode(&wav_a);
    let b = STANDARD.encode(&wav_b);
    let message = |data: &str| json!({"role":"user","content":[{"type":"input_text","text":"held audio"},audio_part(data)]});
    let retained = message(&a);
    let second = message(&b);
    let dropped = json!({"type":"reasoning","role":"assistant","content":[audio_part(&b)]});
    let text = json!({"role":"user","content":[{"type":"input_text","text":"no retained audio"}]});
    let unknown = json!({"role":"user","content":[audio_part(&a),{"type":"unknown_media","data":"uncovered"}]});
    let cases = [
        (
            "mixed-first",
            json!([dropped.clone(), retained.clone()]),
            json!([retained.clone()]),
            None,
            Some(0.01),
        ),
        (
            "mixed-last",
            json!([retained.clone(), dropped.clone()]),
            json!([retained.clone()]),
            None,
            Some(0.01),
        ),
        ("dropped-only", json!([dropped]), json!([]), None, None),
        (
            "multiple-retained",
            json!([retained.clone(), second]),
            json!([retained.clone(), message(&b)]),
            None,
            None,
        ),
        (
            "unknown-retained",
            json!([unknown.clone()]),
            json!([unknown]),
            None,
            None,
        ),
        (
            "decoy-messages",
            json!([text.clone()]),
            json!([text]),
            Some(json!({"messages":[retained.clone()]})),
            None,
        ),
        (
            "remote",
            json!([message("https://example.invalid/audio.wav")]),
            json!([message("https://example.invalid/audio.wav")]),
            None,
            None,
        ),
    ];
    for (name, authored, expected, endpoint_extra, duration) in cases {
        let mut session = audio_session(name, vec![]);
        session["turns"][0]["messages"] = authored;
        // The graph owns turn.extra.messages; an unrelated Responses envelope
        // field must instead use the public endpoint-extra authoring surface.
        let extra_args = endpoint_extra.as_ref().map_or_else(String::new, |extra| {
            let serialized = serde_json::to_string(extra).unwrap();
            assert!(
                !serialized.contains('\''),
                "fixed fixture needs no escaping"
            );
            let args = format!(" --extra-inputs '{serialized}'");
            assert_eq!(shell_split(&args), vec!["--extra-inputs", &serialized]);
            args
        });
        let authored_fixture = session.clone();
        let input = write_jsonl(h.artifact_path(), &format!("{name}.dag.jsonl"), &[session]);
        for (path, disabled) in [("flat-enabled", "0"), ("general", "1")] {
            let arm = format!("responses-control-{name}-{path}");
            h.mock.state.clear_request_captures();
            let result = h.run_env_in(
                &format!(
                    "--model {DEFAULT_MODEL} --url {} --endpoint-type responses --streaming false \
                 --input-file {} --custom-dataset-type dag_jsonl --num-conversations 2 \
                 --warmup-request-count 1 --concurrency 1 --workers-max 1 \
                 --tokenizer builtin --export-level raw --ui simple --random-seed 7{extra_args}",
                    h.mock.url,
                    input.display()
                ),
                &arm,
                &[("AIPERF_DISABLE_FLATGRAPH", disabled)],
            );
            if !result.success() {
                let captures = h.mock.state.request_captures();
                eprintln!(
                    "responses-audio control diagnostic witness {}",
                    json!({
                        "arm":arm,"case":name,"stage":"before-success-assertion",
                        "authored_fixture":authored_fixture,"endpoint_extra":endpoint_extra,
                        "expected_reserved_input":expected,
                        "diagnostics":graph_audio_control_diagnostics(&result),
                        "capture_count":captures.len(),
                        "received":captures.iter().take(8).map(|capture| json!({
                            "method":capture.method,"route":capture.route,
                            "request_id":capture.header("x-request-id").and_then(|id| std::str::from_utf8(id).ok()),
                            "body_bytes":capture.body.len(),"body_truncated":capture.body.len() > 65_536,
                            "body":aiperf_core::model::exchange::redact::redact_diagnostic(String::from_utf8_lossy(&capture.body[..capture.body.len().min(65_536)])),
                        })).collect::<Vec<_>>(),
                    })
                );
            }
            assert!(
                result.success(),
                "{arm}: native exit {}; see bounded diagnostic witness",
                result.exit_code
            );
            let records = result.artifacts.jsonl();
            let raw = result.artifacts.raw_records();
            let received: Vec<_> = h
                .mock
                .state
                .request_captures()
                .into_iter()
                .filter(|capture| capture.method == "POST")
                .collect();
            eprintln!(
                "responses-audio control input witness {}",
                json!({"arm":arm,"records":records,"raw":raw})
            );
            assert_eq!(records.len(), 3);
            assert_eq!(raw.len(), 3);
            assert_eq!(received.len(), 3);
            for (phase, count) in [("warmup", 1), ("profiling", 2)] {
                assert_eq!(
                    records
                        .iter()
                        .filter(|record| record["metadata"]["benchmark_phase"] == phase)
                        .count(),
                    count
                );
            }
            // HTTP and byte premises precede all metric assertions.
            for record in &records {
                assert!(record.get("error").is_none_or(Value::is_null), "{record}");
                let id = record["metadata"]["x_request_id"].as_str().unwrap();
                let wire = raw
                    .iter()
                    .find(|row| row["metadata"]["x_request_id"] == id)
                    .unwrap();
                let capture = received
                    .iter()
                    .find(|capture| capture.header("x-request-id") == Some(id.as_bytes()))
                    .unwrap();
                assert_eq!(capture.route, "/v1/responses");
                assert_eq!(wire["status"], 200);
                let body: Value = serde_json::from_slice(&capture.body).unwrap();
                assert_eq!(body, wire["payload"]);
                assert_eq!(
                    body["input"], expected,
                    "actual formatter retains/removes complete items"
                );
                if name == "decoy-messages" {
                    assert_eq!(body["messages"], json!([retained.clone()]));
                    let decoy = STANDARD
                        .decode(
                            body["messages"][0]["content"][1]["input_audio"]["data"]
                                .as_str()
                                .unwrap(),
                        )
                        .unwrap();
                    assert_eq!(decoy, wav_a, "genuine WAV outside the reserved input");
                    assert_eq!(
                        aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(
                            &decoy
                        )
                        .unwrap(),
                        0.01
                    );
                }
                if duration.is_some() {
                    let held = STANDARD
                        .decode(
                            body["input"][0]["content"][1]["input_audio"]["data"]
                                .as_str()
                                .unwrap(),
                        )
                        .unwrap();
                    assert_eq!(held, wav_a, "retained A, not dropped B");
                    assert_eq!(
                        aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(
                            &held
                        )
                        .unwrap(),
                        0.01
                    );
                }
            }
            for record in &records {
                let metrics = &record["metrics"];
                if let Some(duration) = duration {
                    assert_eq!(metrics["audio_duration"]["value"].as_f64(), Some(duration));
                    let latency = metrics["request_latency"]["value"].as_f64().unwrap();
                    let actual = metrics["rtfx"]["value"].as_f64().unwrap();
                    let expected = duration / (latency / 1000.0);
                    assert!(
                        latency > 0.0
                            && actual.is_finite()
                            && actual > 0.0
                            && (actual - expected).abs() <= 1e-8 * expected.max(1.0)
                    );
                } else {
                    for metric in ["audio_duration", "rtfx"] {
                        assert!(
                            metrics.get(metric).is_none(),
                            "{arm}: absent, not zero/null: {record}"
                        );
                    }
                }
            }
            let summary = result.artifacts.json();
            assert_eq!(
                summary["request_latency"]["count"], 2,
                "profiling is nonempty"
            );
            assert!(
                summary["request_latency"]["avg"]
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && value > 0.0)
            );
            if let Some(duration) = duration {
                assert_eq!(summary["audio_duration"]["avg"].as_f64(), Some(duration));
                assert_eq!(summary["audio_duration"]["count"], 2);
            } else {
                for metric in ["audio_duration", "rtfx"] {
                    assert!(summary.get(metric).is_none());
                }
            }
            eprintln!(
                "responses-audio control metric witness {}",
                json!({"arm":arm,"records":records,"raw":raw,"summary":summary,"duration":duration})
            );
        }
    }
}

#[tokio::test]
async fn responses_graph_audio_rejects_protected_per_turn_messages_before_http() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 64,
        ..MockServerConfig::default()
    })
    .await;
    let encoded = STANDARD.encode(embedded_wav());
    let mut session = audio_session(
        "protected-messages",
        vec![json!({"type":"input_text","text":"no retained audio"})],
    );
    session["turns"][0]["extra"] = json!({"messages":[{
        "role":"user","content":[
            {"type":"input_text","text":"held audio"},audio_part(&encoded)
        ]
    }]});
    let input = write_jsonl(
        h.artifact_path(),
        "protected-messages.dag.jsonl",
        std::slice::from_ref(&session),
    );
    for (path, disabled) in [("flat-enabled", "0"), ("general", "1")] {
        let arm = format!("responses-protected-messages-{path}");
        h.mock.state.clear_request_captures();
        let result = h.run_env_in(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type responses --streaming false \
                 --input-file {} --custom-dataset-type dag_jsonl --num-conversations 2 \
                 --warmup-request-count 1 --concurrency 1 --workers-max 1 \
                 --tokenizer builtin --export-level raw --ui simple --random-seed 7",
                h.mock.url,
                input.display()
            ),
            &arm,
            &[("AIPERF_DISABLE_FLATGRAPH", disabled)],
        );
        let captures = h.mock.state.request_captures();
        eprintln!(
            "responses-audio protected-body refusal witness {}",
            json!({
                "arm":arm,"authored_fixture":session,
                "diagnostics":graph_audio_control_diagnostics(&result),
                "capture_count":captures.len(),
                "received":captures.iter().take(8).map(|capture| json!({
                    "method":capture.method,"route":capture.route
                })).collect::<Vec<_>>()
            })
        );
        assert_eq!(result.exit_code, 1, "{arm}: expected native run failure");
        // The public surface reports trajectory failure, not its inner
        // protected-field error. Do not invent a diagnostic the child omits.
        assert!(result.stdout.contains("trajectory_warmup_failed"), "{arm}");
        assert_eq!(
            captures
                .iter()
                .filter(|capture| capture.method == "POST")
                .count(),
            0,
            "protected per-turn messages must not reach inference HTTP"
        );
    }
}

#[tokio::test]
async fn responses_dynamic_graph_audio_keeps_metrics_absent_after_successful_http() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 64,
        ..MockServerConfig::default()
    })
    .await;
    let encoded = STANDARD.encode(embedded_wav());
    let messages = json!([{ "role":"user", "content":[audio_part(&encoded)] }]);
    let yaml = format!(
        "graph:\n  state:\n    messages: {{type: messages, reducer: add_messages}}\n    reply: {{type: text}}\n  nodes:\n    ask:\n      node_type: llm\n      prompt: [\"@messages\"]\n      output: reply\n      streaming: false\n      max_tokens: 4\n  edges:\n    - {{source: START, target: ask}}\ntraces:\n  - id: dynamic-responses-audio\n    initial_state:\n      messages: {messages}\n"
    );
    let input = write_text(h.artifact_path(), "dynamic-responses-audio.yaml", &yaml);
    for (path, disabled) in [("flat-enabled", "0"), ("general", "1")] {
        let arm = format!("dynamic-responses-{path}");
        h.mock.state.clear_request_captures();
        let result = h.run_env_in(&format!("--model {DEFAULT_MODEL} --url {} --endpoint-type responses --streaming false --input-file {} --custom-dataset-type conditional_graph --num-conversations 1 --concurrency 1 --workers-max 1 --tokenizer builtin --export-level raw --ui simple", h.mock.url, input.display()), &arm, &[("AIPERF_DISABLE_FLATGRAPH",disabled)]);
        assert!(result.success(), "{arm}: {}", result.stderr);
        let records = result.artifacts.jsonl();
        let raw = result.artifacts.raw_records();
        let received: Vec<_> = h
            .mock
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| capture.method == "POST")
            .collect();
        assert_eq!(records.len(), 1);
        assert_eq!(raw.len(), 1);
        assert_eq!(received.len(), 1);
        assert_eq!(raw[0]["status"], 200);
        assert_eq!(received[0].route, "/v1/responses");
        assert_eq!(
            received[0].header("x-request-id"),
            Some(
                records[0]["metadata"]["x_request_id"]
                    .as_str()
                    .unwrap()
                    .as_bytes()
            )
        );
        let body: Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(body, raw[0]["payload"]);
        assert_eq!(body["input"], messages);
        for metric in ["audio_duration", "rtfx"] {
            assert!(records[0]["metrics"].get(metric).is_none());
            assert!(result.artifacts.json().get(metric).is_none());
        }
        eprintln!(
            "responses-audio dynamic witness {}",
            json!({"arm":arm,"records":records,"raw":raw})
        );
    }
}

#[tokio::test]
async fn graph_unmeasured_audio_preserves_absent_duration_and_rtfx() {
    let h = AIPerfHarness::new().await;
    let encoded = STANDARD.encode(embedded_wav());
    let sessions = [
        audio_session(
            "remote",
            vec![audio_part("https://example.invalid/audio.wav")],
        ),
        audio_session(
            "unprobed",
            vec![audio_part(&STANDARD.encode(b"not a WAV clip"))],
        ),
        audio_session("multiple", vec![audio_part(&encoded), audio_part(&encoded)]),
        audio_session("text", vec![json!({"type": "text", "text": "no audio"})]),
    ];
    let input = write_jsonl(h.artifact_path(), "unknown_audio.dag.jsonl", &sessions);
    let r = h.run_env_in(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming false \
             --input-file {} --custom-dataset-type dag_jsonl --num-conversations 4 \
             --concurrency 1 --workers-max 1 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
            input.display()
        ),
        "unknown",
        &[("AIPERF_DISABLE_FLATGRAPH", "1")],
    );
    assert!(
        r.success(),
        "unknown audio must remain runnable: {}",
        r.stderr
    );
    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), sessions.len());
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), sessions.len());
    assert!(raw.iter().all(|row| row["status"] == 200));
    for session in &sessions {
        assert!(
            raw.iter()
                .any(|row| row["payload"]["messages"] == session["turns"][0]["messages"]),
            "accepted unmeasured wire changed: {raw:?}"
        );
    }
    for record in &records {
        assert!(record.get("error").is_none_or(Value::is_null), "{record}");
        for metric in ["audio_duration", "rtfx"] {
            assert!(
                record["metrics"].get(metric).is_none(),
                "unmeasured is absent, not zero/null: {record}"
            );
        }
    }
    // A seeded channel can hold a genuine WAV, but it is still a dynamic
    // program: no static measurement is allowed to leak onto its record.
    let messages = json!([{ "role": "user", "content": [audio_part(&encoded)] }]);
    let dynamic = format!(
        "graph:\n  state:\n    messages: {{type: messages, reducer: add_messages}}\n    reply: {{type: text}}\n  nodes:\n    ask:\n      node_type: llm\n      prompt: [\"@messages\"]\n      output: reply\n      streaming: false\n      max_tokens: 4\n  edges:\n    - {{source: START, target: ask}}\ntraces:\n  - id: dynamic-audio\n    initial_state:\n      messages: {messages}\n"
    );
    let input = write_text(h.artifact_path(), "dynamic_audio.yaml", &dynamic);
    let dynamic_result = h.run_env_in(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming false \
             --input-file {} --custom-dataset-type conditional_graph --num-conversations 1 \
             --concurrency 1 --workers-max 1 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
            input.display()
        ),
        "dynamic",
        &[("AIPERF_DISABLE_FLATGRAPH", "1")],
    );
    assert!(
        dynamic_result.success(),
        "dynamic audio must remain runnable: {}",
        dynamic_result.stderr
    );
    let dynamic_records = dynamic_result.artifacts.jsonl();
    let dynamic_raw = dynamic_result.artifacts.raw_records();
    assert_eq!(dynamic_records.len(), 1);
    assert_eq!(dynamic_raw.len(), 1);
    assert_eq!(dynamic_raw[0]["status"], 200);
    assert_eq!(
        dynamic_raw[0]["payload"]["messages"][0]["content"][0]["input_audio"]["data"],
        encoded
    );
    // Ordinary retained Responses WAV is covered by the independent positive
    // tests above; only genuinely unmeasured populations belong here.
    for result in [&r, &dynamic_result] {
        for row in result.artifacts.jsonl() {
            for metric in ["audio_duration", "rtfx"] {
                assert!(row["metrics"].get(metric).is_none(), "{row}");
                assert!(result.artifacts.json().get(metric).is_none());
            }
        }
    }
    eprintln!(
        "graph-audio absence witness {}",
        json!({
            "records": records, "dynamic_records": dynamic_records,
            "payloads": raw.iter().chain(&dynamic_raw).map(|row| &row["payload"]).collect::<Vec<_>>(),
        })
    );
}

/// The silent-zero case: a node whose whole prompt is one channel reference, over
/// a trace that seeds that channel with images. Nothing on the graph path
/// inspects the seeded wires, so claiming a known zero here would drop
/// `num_images` entirely from a run that reports success.
#[tokio::test]
async fn a_spliced_channel_seeded_with_images_is_still_counted() {
    const IMAGES: usize = 3;

    let h = AIPerfHarness::new().await;
    let input = write_text(
        h.artifact_path(),
        "spliced_images.yaml",
        &spliced_image_graph(IMAGES),
    )
    .display()
    .to_string();
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --input-file {input} \
             --custom-dataset-type conditional_graph --num-conversations 1 --concurrency 1 \
             --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "conditional graph run failed: {}", r.stderr);

    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 1, "expected one record, got {records:?}");
    assert_eq!(
        record_image_counts(&records),
        vec![Some(IMAGES as f64)],
        "a splice resolves authored `initial_state` wires verbatim, so the node \
         cannot claim a known zero"
    );
    assert_eq!(
        r.artifacts.json()["num_images"]["avg"].as_f64(),
        Some(IMAGES as f64),
        "the summary must agree with the per-record counts"
    );
}
