// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linked native-binary e2e coverage for the OpenAI audio
//! transcription endpoint parity disposition.

use crate::common;
use common::*;

use serde_json::Value;

fn non_streaming_body(record: &Value) -> Option<Value> {
    let responses = record.get("responses").and_then(Value::as_array)?;
    for resp in responses {
        if let Some(text) = resp.get("text").and_then(Value::as_str)
            && let Ok(body) = serde_json::from_str::<Value>(text)
        {
            return Some(body);
        }
    }
    None
}

/// A valid 8 kHz 16-bit mono WAV whose measured duration is only 0.01 seconds.
fn short_wav() -> Vec<u8> {
    let data_bytes = 160_u32;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&8_000_u32.to_le_bytes());
    bytes.extend_from_slice(&16_000_u32.to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    bytes.resize(44 + data_bytes as usize, 0);
    bytes
}

#[tokio::test]
async fn test_audio_transcription_passes_generated_audio_and_extra_inputs() {
    let h = AIPerfHarness::new().await;
    let r = h.run_without_tokenizer(&format!(
        "--model openai/whisper-1 \
         --url {} \
         --endpoint-type audio_transcription \
         --audio-length-mean 0.1 \
         --audio-format wav \
         --extra-inputs language:en temperature:0.0 \
         --no-server-metrics --no-gpu-telemetry \
         --request-count 4 \
         --concurrency 2 \
         --workers-max 1 \
         --export-level raw \
         --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "audio transcription run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count() as u32, 4);
    let summary = r.artifacts.json();
    for tag in [
        "input_sequence_length",
        "output_sequence_length",
        "requested_output_sequence_length",
        "effective_decode_throughput",
        "active_decode_throughput",
        "effective_prefill_throughput",
        "goodput",
        "num_images",
        "effective_image_samples_per_second",
    ] {
        assert!(
            summary[tag].is_null(),
            "inapplicable transcription metric {tag}: {summary}"
        );
    }
    assert!(
        !summary["audio_duration"].is_null(),
        "real audio measurement must remain: {summary}"
    );
    let console =
        std::fs::read_to_string(r.artifacts.dir.join("profile_export_console.txt")).unwrap();
    assert!(!console.contains("Output Sequence Length"));
    assert!(!console.contains("Effective Decode Throughput"));
    for row in r.artifacts.jsonl() {
        assert!(row["metrics"]["input_sequence_length"].is_null(), "{row}");
        assert!(row["metrics"]["output_sequence_length"].is_null(), "{row}");
    }

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 4, "expected 4 raw records");
    for (index, record) in records.iter().enumerate() {
        assert_eq!(
            record.get("status").and_then(Value::as_u64),
            Some(200),
            "record {index}: status not 200\n{record}"
        );
        assert!(
            record["request_headers"]["content-type"]
                .as_str()
                .is_some_and(|value| value.starts_with("multipart/form-data; boundary=")),
            "record {index}: request did not go over native multipart\n{record}"
        );
        let body = non_streaming_body(record)
            .unwrap_or_else(|| panic!("record {index}: no parseable response body\n{record}"));
        // Oracle-aligned content: the seeded prompt-cycle echo of
        // the fixed "transcribe" prompt in --no-tokenizer mode (deterministic
        // for this request profile), not a static string.
        assert_eq!(body["text"], "transcri", "record {index}");
        assert_eq!(body["language"], "en", "record {index}");
        assert_eq!(body["temperature"], 0.0, "record {index}");
        // The oracle's audio usage shape: audio input is
        // not token-billed, so there is no `input_tokens` key — usage is
        // {prompt_tokens: 0, completion_tokens: N, total_tokens: N}.
        assert!(
            body["usage"].get("input_tokens").is_none(),
            "record {index}: the oracle's audio usage has no input_tokens key\n{body}"
        );
        assert_eq!(body["usage"]["prompt_tokens"], 0, "record {index}");
        let completion_tokens = body["usage"]["completion_tokens"]
            .as_u64()
            .unwrap_or_else(|| panic!("record {index}: no completion_tokens\n{body}"));
        assert!(completion_tokens > 0, "record {index}");
        assert_eq!(
            body["usage"]["total_tokens"], completion_tokens,
            "record {index}"
        );
        // The drained upload size is echoed.
        assert!(
            body["input_audio_bytes"].as_u64().unwrap_or(0) > 0,
            "record {index}: input_audio_bytes echo missing\n{body}"
        );
    }
}

#[tokio::test]
async fn test_audio_transcription_uses_each_authored_turns_self_reported_duration() {
    let h = AIPerfHarness::new().await;
    let audio_path = h.artifact_path().join("self-reported-duration.wav");
    std::fs::write(&audio_path, short_wav()).expect("write the short WAV fixture");
    let audio = audio_path.to_string_lossy().into_owned();
    let fixture = serde_json::json!({
        "session_id": "self-reported-audio-durations",
        "turns": [
            {"audio": audio, "audio_duration_seconds": 10.0},
            {"audio": audio, "audio_duration_seconds": 25.0}
        ]
    });
    let input = write_jsonl(
        h.artifact_path(),
        "self-reported-audio-durations.jsonl",
        &[fixture],
    );
    let r = h.run_without_tokenizer(&format!(
        "--model openai/whisper-1 \
         --url {} \
         --endpoint-type audio_transcription \
         --input-file {} \
         --custom-dataset-type multi_turn \
         --num-conversations 1 \
         --concurrency 1 \
         --workers-max 1 \
         --no-server-metrics --no-gpu-telemetry \
         --export-level raw \
         --ui simple",
        h.mock.url,
        input.display()
    ));
    assert!(
        r.success(),
        "self-reported multi-turn audio run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 2, "one raw record per authored turn");
    for record in &raw {
        assert_eq!(record["status"], 200, "{record}");
    }

    let mut records = r.artifacts.jsonl();
    records.sort_by_key(|record| record["metadata"]["turn_index"].as_u64().unwrap());
    assert_eq!(records.len(), 2, "one exported record per authored turn");
    for (index, (record, duration)) in records.iter().zip([10.0_f64, 25.0]).enumerate() {
        assert_eq!(
            record["metadata"]["turn_index"].as_u64(),
            Some(index as u64)
        );
        let metrics = &record["metrics"];
        assert_eq!(metrics["audio_duration"]["unit"], "sec", "{record}");
        assert_eq!(
            metrics["audio_duration"]["value"].as_f64(),
            Some(duration),
            "the 0.01-second WAV must not override the authored duration: {record}"
        );
        let latency_ms = metrics["request_latency"]["value"]
            .as_f64()
            .expect("successful transcription has request latency");
        assert!(latency_ms.is_finite() && latency_ms > 0.0, "{record}");
        assert_eq!(metrics["rtfx"]["unit"], "ratio", "{record}");
        let rtfx = metrics["rtfx"]["value"]
            .as_f64()
            .expect("authored audio duration produces RTFx");
        let expected = duration / (latency_ms / 1_000.0);
        assert!(
            rtfx.is_finite() && rtfx > 0.0 && (rtfx - expected).abs() <= 1e-8 * expected.max(1.0),
            "RTFx must use this turn's authored duration and latency: {record}"
        );
    }

    let summary = r.artifacts.json();
    assert_eq!(summary["audio_duration"]["count"], 2, "{summary}");
    assert_eq!(summary["audio_duration"]["avg"].as_f64(), Some(17.5));
    assert!(
        summary["rtfx"]["avg"]
            .as_f64()
            .is_some_and(|value| value.is_finite() && value > 0.0),
        "{summary}"
    );
}

#[tokio::test]
async fn test_audio_transcription_repeated_list_fields_reach_the_server() {
    // Upstream ai-dynamo/aiperf#1411: an array-valued multipart
    // parameter goes out as one form part per element under the verbatim key,
    // so a Whisper-compatible server sees both timestamp granularities.
    let h = AIPerfHarness::new().await;
    let r = h.run_without_tokenizer(&format!(
        "--model openai/whisper-1 \
         --url {} \
         --endpoint-type audio_transcription \
         --audio-length-mean 0.1 \
         --audio-format wav \
         --extra-inputs '{{\"response_format\":\"verbose_json\",\"timestamp_granularities[]\":[\"word\",\"segment\"]}}' \
         --request-count 4 \
         --concurrency 2 \
         --workers-max 1 \
         --export-level raw \
         --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "audio transcription run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 4, "expected 4 raw records");
    for (index, record) in records.iter().enumerate() {
        assert_eq!(
            record.get("status").and_then(Value::as_u64),
            Some(200),
            "record {index}: status not 200\n{record}"
        );
        let body = non_streaming_body(record)
            .unwrap_or_else(|| panic!("record {index}: no parseable response body\n{record}"));
        assert_eq!(
            body["timestamp_granularities"],
            serde_json::json!(["word", "segment"]),
            "record {index}: the mock echoed the repeated timestamp_granularities[] parts\n{record}"
        );
    }
}
