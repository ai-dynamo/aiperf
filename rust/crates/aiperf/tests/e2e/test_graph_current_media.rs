// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native multipart oracles for held current-authored graph media.
//!
//! The entry witnesses establish their upload premises and scheduled route
//! controls first. Current-delta lifecycle cases additionally join exact
//! received bytes to each authored node through multipart model and record UUIDs.
//! Requested graph switches do not establish which executor actually ran.
//!
//! The `current_authored_wav_transcription_records_measured_*` and
//! `current_authored_wav_transcription_measurement_*` selectors are the
//! oracle for graph-held WAV transcription measurement: every real-upload
//! premise (exact captured bytes, request-id record join, 200/nonempty
//! response, finite positive per-record latency) is established before the
//! metric assertions, and the duration derives from the captured multipart WAV
//! bytes. The `distributed_graph_*_metrics_keep_worker_ownership` selectors
//! additionally cover the existing embedded Chat/Responses WAV and held
//! transcription slices on two native worker groups, joining closed group
//! artifacts captured at the existing terminal gate to received request UUIDs
//! and controller phase/run metrics, not treating local reactor IDs as group
//! IDs. Successful non-WAV controls retain absent duration/RTFx; neither
//! suite establishes complete audio-population coverage.

use crate::common;
use common::*;

use aiperf_mock_server::RequestCapture;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Read;

const PROMPT: &str = "edit only this current authored PNG";

fn held_wav() -> Vec<u8> {
    held_wav_with_data_bytes(160)
}

/// The held 8 kHz 16-bit mono WAV with `data_bytes` of PCM payload.
fn held_wav_with_data_bytes(data_bytes: u32) -> Vec<u8> {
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

// The held 1x1 PNG also used by the runtime's online endpoint fixtures. No
// image generator, resolver, path open or codec process supplies the graph input.
const PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00, 0x00, 0xb5, 0x1c, 0x0c,
    0x02, 0x00, 0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x64, 0xf8, 0x0f, 0x00,
    0x01, 0x05, 0x01, 0x01, 0x27, 0x18, 0xe3, 0x66, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44,
    0xae, 0x42, 0x60, 0x82,
];

#[derive(Clone, Copy)]
struct Upload {
    endpoint: &'static str,
    route: &'static str,
    field: &'static str,
    filename: &'static str,
    content_type: &'static str,
    synthetic: &'static str,
}

const AUDIO: Upload = Upload {
    endpoint: "audio_transcription",
    route: "/v1/audio/transcriptions",
    field: "file",
    filename: "audio.wav",
    content_type: "audio/wav",
    synthetic: "--audio-length-mean 0.1 --audio-format wav --audio-batch-size 1",
};
const IMAGE: Upload = Upload {
    endpoint: "image_edit",
    route: "/v1/images/edits",
    field: "image",
    filename: "image.png",
    content_type: "image/png",
    synthetic: "--image-batch-size 1 --image-format png --image-width-mean 64 --image-height-mean 64",
};

#[derive(Debug)]
struct FormPart {
    headers: BTreeMap<String, String>,
    name: String,
    filename: Option<String>,
    bytes: Vec<u8>,
}

fn offset_of(bytes: &[u8], delimiter: &[u8]) -> usize {
    bytes
        .windows(delimiter.len())
        .position(|window| window == delimiter)
        .expect("complete multipart delimiter")
}

fn quoted_parameter(value: &str) -> &str {
    value
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .expect("fixed fixture multipart parameter is quoted")
}

fn multipart_parts(capture: &RequestCapture) -> Vec<FormPart> {
    let content_type = std::str::from_utf8(capture.header("content-type").unwrap()).unwrap();
    let mut parameters = content_type.split(';');
    assert_eq!(parameters.next().unwrap().trim(), "multipart/form-data");
    let mut boundaries = parameters.filter_map(|parameter| {
        let (name, value) = parameter.trim().split_once('=')?;
        name.eq_ignore_ascii_case("boundary").then_some(value)
    });
    let boundary = boundaries.next().expect("actual request boundary");
    assert!(boundaries.next().is_none(), "exactly one boundary");
    let boundary = if boundary.starts_with('"') {
        quoted_parameter(boundary)
    } else {
        boundary
    };
    assert!(!boundary.is_empty() && boundary.len() <= 70);
    assert!(!boundary.contains(['\r', '\n']));
    let start = format!("--{boundary}\r\n");
    let delimiter = format!("\r\n--{boundary}");
    let mut remaining = capture
        .body
        .strip_prefix(start.as_bytes())
        .expect("multipart body begins at its declared boundary");
    let mut parts = Vec::new();
    loop {
        let header_end = offset_of(remaining, b"\r\n\r\n");
        let header_block = std::str::from_utf8(&remaining[..header_end]).unwrap();
        let mut headers = BTreeMap::new();
        for line in header_block.split("\r\n") {
            let (name, value) = line.split_once(':').expect("complete part header");
            assert!(
                headers
                    .insert(name.to_ascii_lowercase(), value.trim().to_string())
                    .is_none(),
                "duplicate part header"
            );
        }
        let mut disposition = headers["content-disposition"].split(';');
        assert_eq!(disposition.next().unwrap().trim(), "form-data");
        let mut attributes = BTreeMap::new();
        for parameter in disposition {
            let (name, value) = parameter.trim().split_once('=').unwrap();
            assert!(
                attributes
                    .insert(name.to_string(), quoted_parameter(value).to_string())
                    .is_none(),
                "duplicate disposition parameter"
            );
        }
        let name = attributes.remove("name").expect("named form part");
        let filename = attributes.remove("filename");
        assert!(
            attributes.is_empty(),
            "fixed fixture disposition attributes"
        );
        let body = &remaining[header_end + 4..];
        let body_end = offset_of(body, delimiter.as_bytes());
        let bytes = body[..body_end].to_vec();
        parts.push(FormPart {
            headers,
            name,
            filename,
            bytes,
        });
        remaining = &body[body_end + delimiter.len()..];
        if remaining == b"--\r\n" {
            break;
        }
        remaining = remaining
            .strip_prefix(b"\r\n")
            .expect("next complete boundary or final closing boundary");
    }
    parts
}

fn one_part<'a>(parts: &'a [FormPart], name: &str) -> &'a FormPart {
    let mut selected = parts.iter().filter(|part| part.name == name);
    let part = selected.next().expect("required multipart field");
    assert!(
        selected.next().is_none(),
        "duplicate multipart field {name}"
    );
    part
}

fn redacted(text: &str) -> String {
    aiperf_core::model::exchange::redact::redact_diagnostic(text)
        .chars()
        .take(65_536)
        .collect()
}

fn retained_diagnostics(result: &RunResult) -> Value {
    let artifacts: Vec<_> = [
        "**/*profile_export_raw.jsonl",
        "**/*profile_export.jsonl",
        "**/*error*.jsonl",
        "**/profile_export_aiperf.json",
        "**/aiperf-v2.json",
        "**/aiperf.log",
    ]
    .into_iter()
    .map(|pattern| {
        let Some(path) = result.artifacts.find_file(pattern) else {
            return json!({"pattern":pattern,"status":"missing"});
        };
        let read = (|| -> std::io::Result<Vec<u8>> {
            let mut bytes = Vec::new();
            std::fs::File::open(&path)?
                .take(262_145)
                .read_to_end(&mut bytes)?;
            Ok(bytes)
        })();
        match read {
            Ok(bytes) if bytes.len() <= 262_144 => json!({
                "pattern":pattern,"status":"read","path":path,
                "text_truncated":String::from_utf8_lossy(&bytes).chars().count() > 65_536,
                "text":redacted(&String::from_utf8_lossy(&bytes))
            }),
            Ok(_) => json!({"pattern":pattern,"status":"oversized_not_retained"}),
            Err(error) => json!({"pattern":pattern,"status":"read_failed","error":redacted(&error.to_string())}),
        }
    })
    .collect();
    json!({
        "exit_code":result.exit_code,"stdout":redacted(&result.stdout),
        "stdout_truncated":result.stdout.chars().count() > 65_536,
        "stderr":redacted(&result.stderr),"stderr_truncated":result.stderr.chars().count() > 65_536,
        "artifacts":artifacts
    })
}

fn retain_witness(arm: &str, fixture: &Value, result: &RunResult, captures: &[RequestCapture]) {
    assert!(
        captures.len() < 32,
        "fixture capture capacity must not evict requests"
    );
    eprintln!(
        "canonical-current-media native witness {}",
        json!({
            "arm":arm,"authored_fixture":fixture,"diagnostics":retained_diagnostics(result),
            "capture_count":captures.len(),"received":captures.iter().map(|capture| {
                assert!(capture.body.len() <= 131_072, "bounded complete fixture body");
                json!({
                    "method":capture.method,"route":capture.route,
                    "request_id":capture.header("x-request-id").map(|value| std::str::from_utf8(value).unwrap()),
                    "content_type":capture.header("content-type").map(|value| std::str::from_utf8(value).unwrap()),
                    "body_base64":STANDARD.encode(&capture.body)
                })
            }).collect::<Vec<_>>()
        })
    );
}

fn assert_upload(
    result: &RunResult,
    captures: &[RequestCapture],
    upload: Upload,
    expected_bytes: Option<&[u8]>,
    expected_prompt: Option<&str>,
) {
    let records = result.artifacts.jsonl();
    let raw = result.artifacts.raw_records();
    let posts: Vec<_> = captures
        .iter()
        .filter(|capture| capture.method == "POST")
        .collect();
    assert_eq!(records.len(), 1);
    assert_eq!(raw.len(), 1);
    assert_eq!(posts.len(), 1);
    let record = &records[0];
    assert!(record.get("error").is_none_or(Value::is_null), "{record}");
    assert_eq!(record["metadata"]["benchmark_phase"], "profiling");
    let request_id = record["metadata"]["x_request_id"].as_str().unwrap();
    assert_eq!(raw[0]["metadata"]["x_request_id"], request_id);
    assert_eq!(raw[0]["metadata"]["benchmark_phase"], "profiling");
    assert_eq!(raw[0]["status"], 200);
    let capture = posts[0];
    assert_eq!(capture.route, upload.route);
    assert_eq!(capture.header("x-request-id"), Some(request_id.as_bytes()));
    assert_eq!(
        raw[0]["request_headers"]["content-type"]
            .as_str()
            .unwrap()
            .as_bytes(),
        capture.header("content-type").unwrap()
    );
    let parts = multipart_parts(capture);
    let file = one_part(&parts, upload.field);
    assert_eq!(file.filename.as_deref(), Some(upload.filename));
    assert_eq!(file.headers["content-type"], upload.content_type);
    assert!(!file.bytes.is_empty());
    if let Some(expected) = expected_bytes {
        assert_eq!(
            file.bytes, expected,
            "exact held bytes, not a descriptor or length"
        );
    }
    assert_eq!(one_part(&parts, "model").bytes, DEFAULT_MODEL.as_bytes());
    if let Some(prompt) = expected_prompt {
        assert_eq!(one_part(&parts, "prompt").bytes, prompt.as_bytes());
    }
    let summary = result.artifacts.json();
    assert_eq!(summary["request_latency"]["count"], 1);
    assert!(
        summary["request_latency"]["avg"]
            .as_f64()
            .is_some_and(|value| value.is_finite() && value > 0.0)
    );
    eprintln!(
        "canonical-current-media upload artifact witness {}",
        json!({"route":upload.route,"records":records,"raw":raw,"summary":summary})
    );
}

fn media_run_env_in(
    harness: &AIPerfHarness,
    endpoint: &str,
    args: &str,
    subdir: &str,
    env: &[(&str, &str)],
) -> RunResult {
    if matches!(endpoint, "audio_transcription" | "image_retrieval") {
        harness.run_env_in_without_tokenizer(args, subdir, env)
    } else {
        harness.run_env_in(args, subdir, env)
    }
}

fn media_tokenizer_args(endpoint: &str) -> &'static str {
    if matches!(endpoint, "audio_transcription" | "image_retrieval") {
        ""
    } else {
        "--tokenizer builtin"
    }
}

fn base_args(harness: &AIPerfHarness, upload: Upload) -> String {
    let tokenizer = media_tokenizer_args(upload.endpoint);
    // Omitted warmup bounds mean profiling-only. Zero instead authors a graph
    // phase with a configured bound, which is invalid rather than disabled.
    format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type {} --streaming false \
         --concurrency 1 --workers-max 1 {tokenizer} \
         --export-level raw --no-server-metrics --no-gpu-telemetry --no-auto-plot \
         --ui simple --log-level DEBUG --random-seed 7",
        harness.mock.url, upload.endpoint
    )
}

async fn graph_upload_baseline(
    upload: Upload,
    content: Value,
    expected: &[u8],
    prompt: Option<&str>,
    switch: &str,
    disabled: &str,
) {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    })
    .await;
    let base = base_args(&harness, upload);
    let control = media_run_env_in(
        &harness,
        upload.endpoint,
        &format!(
            "{base} --request-count 1 --synthetic-input-tokens-mean 4 --synthetic-input-tokens-stddev 0 {}",
            upload.synthetic
        ),
        "scheduled-route-control",
        &[],
    );
    let captures = harness.mock.state.request_captures();
    retain_witness(
        "scheduled-route-control",
        &json!({"endpoint":upload.endpoint,"source":"scheduled-synthetic-control"}),
        &control,
        &captures,
    );
    assert!(
        control.success(),
        "same-route native control failed; not a graph feature negative"
    );
    assert_upload(&control, &captures, upload, None, None);

    let fixture = json!({
        "session_id":"current-held-media",
        "turns":[{"model":DEFAULT_MODEL,"messages":[{"role":"user","content":content}],"streaming":false,"max_tokens":4}]
    });
    let input = write_jsonl(
        harness.artifact_path(),
        "current-held-media.dag.jsonl",
        std::slice::from_ref(&fixture),
    );
    let arm = format!("{}-current-held-{switch}", upload.endpoint);
    harness.mock.state.clear_request_captures();
    let result = media_run_env_in(
        &harness,
        upload.endpoint,
        &format!(
            "{base} --input-file {} --custom-dataset-type dag_jsonl --num-conversations 1",
            input.display()
        ),
        &arm,
        &[("AIPERF_DISABLE_FLATGRAPH", disabled)],
    );
    let captures = harness.mock.state.request_captures();
    // Retain the real source/child error and every received multipart body
    // before any success-premise or upload assertion can fail.
    retain_witness(&arm, &fixture, &result, &captures);
    assert!(
        result.success(),
        "{arm}: graph held-media upload required; inspect retained typed-content diagnostic before calling this a feature negative"
    );
    assert_upload(&result, &captures, upload, Some(expected), prompt);
}

async fn wav_baseline(switch: &str, disabled: &str) {
    let wav = held_wav();
    assert_eq!(
        aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(&wav).unwrap(),
        0.01
    );
    let content = json!([
        {"type":"text","text":"transcribe this current held WAV"},
        {"type":"input_audio","input_audio":{"data":STANDARD.encode(&wav),"format":"wav"}}
    ]);
    graph_upload_baseline(AUDIO, content, &wav, None, switch, disabled).await;
}

/// Measurement oracle for graph-held WAV transcription.
///
/// The native child performs a successful real HTTP multipart upload of
/// exactly the selected current-authored WAV bytes, the processed and raw
/// records join on the request id, the response is a nonempty 200, and the
/// record's own request latency is finite and positive; only then must the
/// record expose `audio_duration` measured from the CAPTURED multipart WAV
/// bytes plus `rtfx` computed from that same record's request latency. The
/// measurement comes from the cold formatter-retained body receipt bound to
/// the published current-media carrier; the scheduled control keeps its
/// existing first-clip duration, isolating the graph path under test. Both
/// flat-graph switch arms run the same oracle; running both arms is not a
/// flat-parity claim.
async fn wav_measurement_baseline(switch: &str, disabled: &str) {
    let wav = held_wav();
    assert_eq!(
        aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(&wav).unwrap(),
        0.01,
        "fixture premise: the held WAV is the known 0.01s clip"
    );
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    })
    .await;
    let base = base_args(&harness, AUDIO);
    let control = media_run_env_in(
        &harness,
        AUDIO.endpoint,
        &format!(
            "{base} --request-count 1 --synthetic-input-tokens-mean 4 --synthetic-input-tokens-stddev 0 {}",
            AUDIO.synthetic
        ),
        "scheduled-route-control",
        &[],
    );
    let captures = harness.mock.state.request_captures();
    retain_witness(
        "scheduled-route-control",
        &json!({"endpoint":AUDIO.endpoint,"source":"scheduled-synthetic-control"}),
        &control,
        &captures,
    );
    assert!(
        control.success(),
        "same-route native control failed; not a graph feature negative"
    );
    assert_upload(&control, &captures, AUDIO, None, None);
    // The scheduled synthetic source already retains the first clip's
    // duration; its presence here isolates the graph gap to the missing
    // source observation rather than the metric pipeline.
    for record in control.artifacts.jsonl() {
        assert_eq!(
            record["metrics"]["audio_duration"]["unit"], "sec",
            "scheduled control keeps its existing measured audio_duration: {record}"
        );
    }
    let control_summary = control.artifacts.json();
    assert!(
        control_summary["audio_duration"]["avg"]
            .as_f64()
            .is_some_and(|value| value.is_finite() && value > 0.0),
        "scheduled control summary keeps audio_duration: {control_summary}"
    );

    let content = json!([
        {"type":"text","text":"transcribe this current held WAV"},
        {"type":"input_audio","input_audio":{"data":STANDARD.encode(&wav),"format":"wav"}}
    ]);
    let fixture = json!({
        "session_id":"current-held-media-measurement",
        "turns":[{"model":DEFAULT_MODEL,"messages":[{"role":"user","content":content}],"streaming":false,"max_tokens":4,"extra":{"language":"en"}}]
    });
    let input = write_jsonl(
        harness.artifact_path(),
        "current-held-media-measurement.dag.jsonl",
        std::slice::from_ref(&fixture),
    );
    let arm = format!("audio_transcription-measurement-{switch}");
    harness.mock.state.clear_request_captures();
    let result = media_run_env_in(
        &harness,
        AUDIO.endpoint,
        &format!(
            "{base} --input-file {} --custom-dataset-type dag_jsonl --num-conversations 1",
            input.display()
        ),
        &arm,
        &[("AIPERF_DISABLE_FLATGRAPH", disabled)],
    );
    let captures = harness.mock.state.request_captures();
    // Retain the real source/child error and every received multipart body
    // before any success-premise or measurement assertion can fail.
    retain_witness(&arm, &fixture, &result, &captures);
    assert!(
        result.success(),
        "{arm}: graph held-media upload required; inspect retained typed-content diagnostic before calling this a feature negative"
    );
    // Premise chain first: one successful real multipart upload of exactly the
    // held WAV bytes, joined by request id across processed and raw records.
    assert_upload(&result, &captures, AUDIO, Some(&wav), None);
    let records = result.artifacts.jsonl();
    let raw = result.artifacts.raw_records();
    let record = &records[0];
    let request_id = record["metadata"]["x_request_id"].as_str().unwrap();
    let wire = raw
        .iter()
        .find(|row| row["metadata"]["x_request_id"] == request_id)
        .expect("raw record joined by request id");
    assert_eq!(wire["status"], 200);
    let responses = wire["responses"].as_array().unwrap();
    assert_eq!(responses.len(), 1, "exactly one raw response: {wire}");
    let raw_body = responses[0]["text"].as_str().unwrap();
    assert!(!raw_body.is_empty(), "nonempty raw response body: {wire}");
    let body: Value = serde_json::from_str(raw_body).unwrap();
    assert!(
        body.get("text").is_some_and(Value::is_string),
        "successful transcription reply shape: {body}"
    );
    let metrics = &record["metrics"];
    assert_eq!(metrics["request_latency"]["unit"], "ms", "{record}");
    let latency_ms = metrics["request_latency"]["value"].as_f64().unwrap();
    assert!(
        latency_ms.is_finite() && latency_ms > 0.0,
        "finite positive per-record request latency precedes any RTFx claim: {record}"
    );
    // The duration oracle derives from the WAV bytes actually captured on the
    // wire, independently of the authored fixture value.
    let capture = captures
        .iter()
        .find(|capture| capture.method == "POST")
        .unwrap();
    let parts = multipart_parts(capture);
    let file = one_part(&parts, AUDIO.field);
    let duration =
        aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(&file.bytes)
            .expect("duration of the captured multipart WAV bytes");
    assert_eq!(duration, 0.01, "captured upload is the known 0.01s clip");
    assert_eq!(
        one_part(&parts, "language").bytes,
        b"en",
        "the authored non-reserved extra survives the receipt body exactly"
    );
    let summary = result.artifacts.json();
    eprintln!(
        "canonical-current-media measurement witness {}",
        json!({
            "arm":arm,"request_id":request_id,"captured_duration_s":duration,
            "request_latency_ms":latency_ms,"record":record,"raw":wire,
            "summary_audio_duration":summary["audio_duration"],
            "summary_rtfx":summary["rtfx"]
        })
    );
    // Metric oracle: measured duration of the captured clip and RTFx from
    // this record's own request latency.
    assert_eq!(
        metrics["audio_duration"]["unit"], "sec",
        "graph held-WAV transcription must expose measured audio_duration: {record}"
    );
    assert_eq!(
        metrics["audio_duration"]["value"].as_f64(),
        Some(duration),
        "{record}"
    );
    assert_eq!(metrics["rtfx"]["unit"], "ratio", "{record}");
    let rtfx = metrics["rtfx"]["value"].as_f64().unwrap();
    let expected = duration / (latency_ms / 1_000.0);
    assert!(
        rtfx.is_finite() && rtfx > 0.0 && (rtfx - expected).abs() <= 1e-8 * expected.max(1.0),
        "{record}"
    );
    assert_eq!(
        summary["audio_duration"]["avg"].as_f64(),
        Some(duration),
        "{summary}"
    );
    assert_eq!(summary["audio_duration"]["count"], 1, "{summary}");
    assert!(
        summary["rtfx"]["avg"]
            .as_f64()
            .is_some_and(|value| value.is_finite() && value > 0.0),
        "{summary}"
    );
}

/// Measurement oracle across phases and unequal clips: one warmup and two
/// profiling dispatches each carry their own captured WAV bytes, every record's
/// `audio_duration` matches the duration derived from ITS captured multipart
/// file, `rtfx` uses that record's own latency, and the profiling summary
/// excludes warmup while averaging the unequal durations. Both flat-graph
/// switch arms run the same oracle without claiming flat parity.
async fn wav_measurement_phase_and_unequal_baseline(switch: &str, disabled: &str) {
    let wav_a = held_wav();
    let wav_b = held_wav_with_data_bytes(320);
    let duration_a =
        aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(&wav_a).unwrap();
    let duration_b =
        aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(&wav_b).unwrap();
    assert_eq!(duration_a, 0.01, "fixture premise: known 0.01s clip");
    assert_eq!(duration_b, 0.02, "fixture premise: known 0.02s clip");
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    })
    .await;
    let session = |tag: &str, wav: &[u8]| {
        json!({
            "session_id":format!("current-held-media-measurement-{tag}"),
            "turns":[{"model":DEFAULT_MODEL,"messages":[{"role":"user","content":[
                {"type":"text","text":format!("transcribe current held WAV {tag}")},
                {"type":"input_audio","input_audio":{"data":STANDARD.encode(wav),"format":"wav"}}
            ]}],"streaming":false,"max_tokens":4}]
        })
    };
    let fixtures = [session("a", &wav_a), session("b", &wav_b)];
    let input = write_jsonl(
        harness.artifact_path(),
        "current-held-media-measurement-phases.dag.jsonl",
        &fixtures,
    );
    let arm = format!("audio_transcription-measurement-phases-{switch}");
    let base = base_args(&harness, AUDIO);
    let result = media_run_env_in(
        &harness,
        AUDIO.endpoint,
        &format!(
            "{base} --input-file {} --custom-dataset-type dag_jsonl --num-conversations 2 --warmup-request-count 1",
            input.display()
        ),
        &arm,
        &[("AIPERF_DISABLE_FLATGRAPH", disabled)],
    );
    let captures = harness.mock.state.request_captures();
    retain_witness(&arm, &json!(fixtures), &result, &captures);
    assert!(result.success(), "{arm}: {}", result.output());
    let records = result.artifacts.jsonl();
    let raw = result.artifacts.raw_records();
    let posts: Vec<_> = captures
        .iter()
        .filter(|capture| capture.method == "POST")
        .collect();
    assert_eq!(
        records.len(),
        3,
        "one warmup and two profiling records: {records:?}"
    );
    assert_eq!(raw.len(), 3);
    assert_eq!(posts.len(), 3);
    assert_eq!(
        records
            .iter()
            .filter(|row| row["metadata"]["benchmark_phase"] == "warmup")
            .count(),
        1
    );
    assert_eq!(
        records
            .iter()
            .filter(|row| row["metadata"]["benchmark_phase"] == "profiling")
            .count(),
        2
    );
    let mut profiling_durations = Vec::new();
    for record in &records {
        assert!(record.get("error").is_none_or(Value::is_null), "{record}");
        let request_id = record["metadata"]["x_request_id"].as_str().unwrap();
        let wire = raw
            .iter()
            .find(|row| row["metadata"]["x_request_id"] == request_id)
            .expect("raw record joined by request id");
        assert_eq!(wire["status"], 200);
        let responses = wire["responses"].as_array().unwrap();
        assert_eq!(responses.len(), 1, "{wire}");
        let raw_body = responses[0]["text"].as_str().unwrap();
        assert!(!raw_body.is_empty(), "nonempty raw response body: {wire}");
        let body: Value = serde_json::from_str(raw_body).unwrap();
        assert!(body.get("text").is_some_and(Value::is_string), "{body}");
        let capture = posts
            .iter()
            .find(|capture| capture.header("x-request-id") == Some(request_id.as_bytes()))
            .expect("captured request joined by request id");
        assert_eq!(capture.route, AUDIO.route);
        let parts = multipart_parts(capture);
        let file = one_part(&parts, AUDIO.field);
        // The duration oracle derives from the WAV bytes actually captured on
        // the wire for THIS record, independently of the authored fixtures.
        let duration =
            aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(&file.bytes)
                .expect("duration of the captured multipart WAV bytes");
        assert!(
            file.bytes == wav_a || file.bytes == wav_b,
            "each dispatch carries one authored clip exactly"
        );
        let metrics = &record["metrics"];
        assert_eq!(metrics["request_latency"]["unit"], "ms", "{record}");
        let latency_ms = metrics["request_latency"]["value"].as_f64().unwrap();
        assert!(
            latency_ms.is_finite() && latency_ms > 0.0,
            "finite positive per-record request latency precedes any RTFx claim: {record}"
        );
        assert_eq!(metrics["audio_duration"]["unit"], "sec", "{record}");
        assert_eq!(
            metrics["audio_duration"]["value"].as_f64(),
            Some(duration),
            "{record}"
        );
        assert_eq!(metrics["rtfx"]["unit"], "ratio", "{record}");
        let rtfx = metrics["rtfx"]["value"].as_f64().unwrap();
        let expected = duration / (latency_ms / 1_000.0);
        assert!(
            rtfx.is_finite() && rtfx > 0.0 && (rtfx - expected).abs() <= 1e-8 * expected.max(1.0),
            "{record}"
        );
        if record["metadata"]["benchmark_phase"] == "profiling" {
            profiling_durations.push(duration);
        }
    }
    profiling_durations.sort_by(f64::total_cmp);
    assert_eq!(
        profiling_durations,
        vec![duration_a, duration_b],
        "unequal clips are measured per record, not merged into one identity"
    );
    let summary = result.artifacts.json();
    assert_eq!(
        summary["audio_duration"]["count"], 2,
        "warmup must not enter the profiling summary: {summary}"
    );
    let expected_avg = (duration_a + duration_b) / 2.0;
    let avg = summary["audio_duration"]["avg"].as_f64().unwrap();
    assert!(
        (avg - expected_avg).abs() <= 1e-8 * expected_avg.max(1.0),
        "{summary}"
    );
    assert!(
        summary["rtfx"]["avg"]
            .as_f64()
            .is_some_and(|value| value.is_finite() && value > 0.0),
        "{summary}"
    );
    eprintln!(
        "canonical-current-media measurement phase witness {}",
        json!({
            "arm":arm,"records":records,
            "summary_audio_duration":summary["audio_duration"],
            "summary_rtfx":summary["rtfx"]
        })
    );
}

/// Use the existing harness's explicit artifact root to preserve complete native
/// files when the parent supplies a fresh evidence directory. This test-only
/// environment variable is not forwarded as a product configuration option.
fn distributed_metric_artifact_dir(harness: &AIPerfHarness, arm: &str) -> std::path::PathBuf {
    let Some(parent) = std::env::var_os("AIPERF_GRAPH_METRIC_EVIDENCE_DIR") else {
        return harness.artifact_path().join(arm);
    };
    let parent = std::path::PathBuf::from(parent);
    assert!(parent.is_absolute() && parent.is_dir());
    assert!(aiperf_core::fsio::path::first_symlink_component(&parent).is_none());
    // The parent owns this directory. Each arm gets a fresh private child;
    // neither prior receipts nor a previous run can satisfy this run's oracle.
    tempfile::Builder::new()
        .prefix(&format!("{arm}-"))
        .tempdir_in(parent)
        .unwrap()
        .keep()
}

fn metric_close(actual: &Value, expected: f64) {
    let actual = actual.as_f64().expect("finite observed metric");
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-8 * expected.abs().max(1.0),
        "actual={actual}, expected={expected}"
    );
}

/// Check each controller phase/run distribution against worker-node samples,
/// not against controller trace-credit issuance or an invented fleet clock.
fn assert_metric_population(metrics: &Value, tag: &str, unit: &str, samples: &[f64]) {
    if samples.is_empty() {
        assert!(metrics.get(tag).is_none(), "unobserved {tag}: {metrics}");
        return;
    }
    let metric = &metrics[tag];
    assert_eq!(metric["unit"], unit);
    assert_eq!(metric["type"], "distribution");
    let series = metric["series"].as_array().unwrap();
    let aggregate: Vec<_> = series
        .iter()
        .filter(|row| row["labels"].is_null() && row["endpoint_url"].is_null())
        .collect();
    assert_eq!(aggregate.len(), 1, "one unlabelled aggregate: {metric}");
    let stats = &aggregate[0]["stats"];
    metric_close(
        &stats["avg"],
        samples.iter().sum::<f64>() / samples.len() as f64,
    );
    metric_close(
        &stats["min"],
        samples.iter().copied().reduce(f64::min).unwrap(),
    );
    metric_close(
        &stats["max"],
        samples.iter().copied().reduce(f64::max).unwrap(),
    );
    // Derived latency distributions need not publish a count. Audio duration
    // and RTFx do, so they also pin the exact contributing population.
    if matches!(tag, "audio_duration" | "rtfx") {
        assert_eq!(stats["count"], samples.len());
    }
}

struct WorkerMetricRecord {
    group: usize,
    record: Value,
    raw: Value,
}

#[derive(Default)]
struct WorkerMetricWitness {
    by_request: BTreeMap<String, WorkerMetricRecord>,
    groups: Vec<Value>,
}

/// Read only bounded regular files without symlink components in our private
/// scratch. The terminal gate follows exporter close and artifact shipping.
fn read_metric_witness_file(path: &std::path::Path, limit: u64) -> Result<String, String> {
    let read = || -> std::io::Result<String> {
        if aiperf_core::fsio::path::first_symlink_component(path).is_some() {
            return Err(std::io::Error::other("symlink in witness path"));
        }
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        let file = options.open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.len() > limit {
            return Err(std::io::Error::other(
                "witness is not a bounded regular file",
            ));
        }
        let mut text = String::new();
        file.take(limit + 1).read_to_string(&mut text)?;
        if text.len() as u64 > limit {
            return Err(std::io::Error::other("witness exceeded read bound"));
        }
        Ok(text)
    };
    read().map_err(|error| format!("read terminal witness {}: {error}", path.display()))
}

/// Observe actual partition-owned records before releasing worker scratch; no
/// placement, clip identity, startup log or local reactor ID supplies ownership.
async fn run_distributed_metric_profile(
    harness: &AIPerfHarness,
    args: Vec<String>,
    extra_env: &[(&str, &str)],
    artifact_dir: &std::path::Path,
) -> (RunResult, WorkerMetricWitness) {
    struct ReleaseTerminalGate(std::path::PathBuf);
    impl Drop for ReleaseTerminalGate {
        fn drop(&mut self) {
            let _ = std::fs::write(self.0.join("release"), b"release");
        }
    }

    let gate = tempfile::Builder::new()
        .prefix("metric-terminal-gate-")
        .tempdir_in(harness.artifact_path())
        .unwrap();
    let scratch = tempfile::Builder::new()
        .prefix("metric-worker-scratch-")
        .tempdir_in(harness.artifact_path())
        .unwrap();
    let scratch_path = std::fs::canonicalize(scratch.path()).unwrap();
    assert!(aiperf_core::fsio::path::first_symlink_component(&scratch_path).is_none());
    let mut env = extra_env.to_vec();
    env.extend([
        ("AIPERF_E2E_FAULTS", "1"),
        ("AIPERF_DISTRIBUTED_FINALIZE_TIMEOUT_SECS", "90"),
        (
            "AIPERF_E2E_WORKER_TERMINAL_GATE",
            gate.path().to_str().unwrap(),
        ),
        ("TMPDIR", scratch_path.to_str().unwrap()),
    ]);
    let startup_deadline =
        std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(180));
    let mut profile = common::spawn_child_with_binary(
        std::path::Path::new(&exec_binary()),
        args,
        &env,
        &["AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME"],
        180,
        artifact_dir,
        None,
    );
    // Drop order releases on unwind before RunningProfile cancels/reaps the child.
    let release = ReleaseTerminalGate(gate.path().to_path_buf());
    let mut witness = WorkerMetricWitness::default();
    let observation = async {
        let ready = [gate.path().join("ready-0"), gate.path().join("ready-1")];
        let mut hold_deadline = None;
        let deadline = loop {
            let observed = ready.each_ref().map(|path| path.is_file());
            let now = std::time::Instant::now();
            if observed.iter().any(|ready| *ready) && hold_deadline.is_none() {
                // The worker's 60-second gate hold does not scale with CI startup.
                hold_deadline = Some(now + std::time::Duration::from_secs(45));
            }
            let deadline =
                hold_deadline.map_or(startup_deadline, |hold| hold.min(startup_deadline));
            if now >= deadline {
                return Err("terminal readiness exceeded startup/hold budget".to_owned());
            }
            if profile
                .try_wait()
                .map_err(|error| error.to_string())?
                .is_some()
            {
                return Err("native profile exited before terminal inspection".to_owned());
            }
            if observed.iter().all(|ready| *ready) {
                break deadline;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        };
        let mut directories = std::collections::BTreeSet::new();
        for (group, ready) in ready.iter().enumerate() {
            if std::time::Instant::now() >= deadline {
                return Err("terminal hold expired before group inspection".to_owned());
            }
            let directory = std::path::PathBuf::from(read_metric_witness_file(ready, 4096)?);
            if !directory.is_absolute()
                || aiperf_core::fsio::path::first_symlink_component(&directory).is_some()
            {
                return Err(format!(
                    "group {group} directory is not absolute/non-symlink"
                ));
            }
            let directory = std::fs::canonicalize(directory).map_err(|error| error.to_string())?;
            if !directory.is_dir()
                || directory == scratch_path
                || !directory.starts_with(&scratch_path)
                || !directories.insert(directory.clone())
            {
                return Err(format!(
                    "group {group} directory is not distinct/confined: {directory:?}"
                ));
            }
            let records_text =
                read_metric_witness_file(&directory.join("profile_export.jsonl"), 1_048_576)?;
            let raw_text =
                read_metric_witness_file(&directory.join("profile_export_raw.jsonl"), 1_048_576)?;
            let parse = |text: &str| -> Result<Vec<Value>, String> {
                text.lines()
                    .map(|line| serde_json::from_str(line).map_err(|error| error.to_string()))
                    .collect()
            };
            let records = parse(&records_text)?;
            let raw = parse(&raw_text)?;
            if records.len() != 2 || raw.len() != 2 {
                return Err(format!(
                    "group {group} needs two closed record/raw rows: {records:?}, {raw:?}"
                ));
            }
            let mut phases = BTreeMap::<String, usize>::new();
            let mut raw_ids = std::collections::BTreeSet::new();
            for record in records {
                let metadata = &record["metadata"];
                let id = metadata["x_request_id"]
                    .as_str()
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| format!("group {group} lacks actual request UUID"))?;
                let phase = metadata["benchmark_phase"]
                    .as_str()
                    .filter(|phase| matches!(*phase, "warmup" | "profiling"))
                    .ok_or_else(|| format!("group {group} lacks expected phase"))?;
                if !record.get("error").is_none_or(Value::is_null)
                    || metadata["was_cancelled"] != false
                    || metadata["request_end_ns"].as_i64().is_none()
                {
                    return Err(format!(
                        "group {group} record is not a successful completion: {record}"
                    ));
                }
                let joined: Vec<_> = raw
                    .iter()
                    .filter(|row| row["metadata"]["x_request_id"] == id)
                    .collect();
                if joined.len() != 1 || joined[0]["status"] != 200 || !raw_ids.insert(id.to_owned())
                {
                    return Err(format!(
                        "group {group} lacks unique successful raw UUID join: {id}"
                    ));
                }
                *phases.entry(phase.to_owned()).or_default() += 1;
                if witness
                    .by_request
                    .insert(
                        id.to_owned(),
                        WorkerMetricRecord {
                            group,
                            raw: joined[0].clone(),
                            record,
                        },
                    )
                    .is_some()
                {
                    return Err("request UUID belongs to multiple group records".to_owned());
                }
            }
            if phases != BTreeMap::from([("warmup".to_owned(), 1), ("profiling".to_owned(), 1)]) {
                return Err(format!(
                    "group {group} must own one success in each phase: {phases:?}"
                ));
            }
            // Preserve complete closed source copies, not inferred group labels on
            // merged records. The optional create_new request receipt retains these.
            witness.groups.push(json!({
                "worker_group_id":group,"source_directory":directory,
                "profile_export.jsonl":records_text,"profile_export_raw.jsonl":raw_text
            }));
        }
        if witness.by_request.len() != 4 {
            return Err("actual group record union must contain all four UUIDs".to_owned());
        }
        if std::time::Instant::now() >= deadline {
            return Err("terminal hold expired before release".to_owned());
        }
        if profile
            .try_wait()
            .map_err(|error| error.to_string())?
            .is_some()
        {
            return Err("native profile exited during terminal inspection".to_owned());
        }
        Ok(())
    }
    .await;
    let released = std::fs::write(gate.path().join("release"), b"release")
        .map_err(|error| format!("release terminal gate: {error}"));
    drop(release);
    let result = profile.finish();
    if let Err(error) = observation.and(released) {
        panic!(
            "{error}; exit={}; output={}\ngroups={:?}",
            result.exit_code,
            result.output(),
            witness.groups
        );
    }
    assert!(
        !result.output().contains("AIPERF_E2E_HARNESS_TIMEOUT"),
        "native cleanup exceeded harness deadline: {}",
        result.output()
    );
    (result, witness)
}

async fn distributed_graph_metric_ownership(endpoint: &str, route: &str, measured: bool) {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    })
    .await;
    let clips = if measured {
        [held_wav(), held_wav_with_data_bytes(320)]
    } else {
        // Accepted by the existing endpoint mock, but not a WAV measurement.
        // No metric may introduce ffprobe, path acquisition or synthetic zeroes.
        [
            b"unmeasured clip a".to_vec(),
            b"unmeasured clip bb".to_vec(),
        ]
    };
    let fixtures: Vec<_> = clips.iter().enumerate().map(|(index, clip)| json!({
        "session_id":format!("ownership-{index}"),
        "turns":[{"model":DEFAULT_MODEL,"messages":[{"role":"user","content":[
            {"type":"text","text":format!("held ownership clip {index}")},
            {"type":"input_audio","input_audio":{"data":STANDARD.encode(clip),"format":"wav"}}
        ]}],"streaming":false,"max_tokens":4}]
    })).collect();
    let input = write_jsonl(harness.artifact_path(), "ownership.dag.jsonl", &fixtures);
    let config = json!({
        "schemaVersion":"2.0", "randomSeed":7,
        "benchmark":{
            "model":DEFAULT_MODEL,
            "endpoint":{"type":endpoint,"url":harness.mock.url,"streaming":false},
            "dataset":{"type":"file","path":input,"format":"dag_jsonl"},
            "phases":[
                {"name":"warmup","kind":"warmup","exclude_from_results":true,
                    "type":"concurrency","concurrency":2,"sessions":2},
                {"name":"profiling","type":"concurrency","concurrency":2,"sessions":2}
            ],
            "artifacts":{"records":["jsonl"],"raw":true}
        }
    });
    let config_path = harness.artifact_path().join("ownership.json");
    std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let arm = format!("distributed-graph-metrics-{endpoint}-measured-{measured}");
    let artifact_dir = distributed_metric_artifact_dir(&harness, &arm);
    // Positive arms expose internal per-node metrics. Negative arms retain the
    // normal record gate while the controller summary still observes issuance.
    let developer = if measured { "true" } else { "false" };
    let (result, worker_witness) = run_distributed_metric_profile(
        &harness,
        vec![
            "profile".to_owned(),
            "--config".to_owned(),
            config_path.display().to_string(),
            "--worker-groups".to_owned(),
            "2".to_owned(),
            "--max-workers".to_owned(),
            "2".to_owned(),
            "--no-server-metrics".to_owned(),
            "--no-gpu-telemetry".to_owned(),
            "--no-auto-plot".to_owned(),
            "--ui".to_owned(),
            "simple".to_owned(),
            "--artifact-dir".to_owned(),
            artifact_dir.display().to_string(),
        ]
        .into_iter()
        .chain(
            (endpoint != AUDIO.endpoint)
                .then(|| ["--tokenizer".to_owned(), "builtin".to_owned()])
                .into_iter()
                .flatten(),
        )
        .collect(),
        &[
            ("AIPERF_DISABLE_FLATGRAPH", "1"),
            ("AIPERF_RUNTIME_EXACT_FOLD", "1"),
            ("AIPERF_DEV_MODE", developer),
            ("AIPERF_DEV_SHOW_INTERNAL_METRICS", developer),
            ("AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS", "false"),
        ],
        &artifact_dir,
    )
    .await;
    let captures = harness.mock.state.request_captures();
    retain_witness(&arm, &json!(fixtures), &result, &captures);
    let receipt = json!({
        "arm":arm,"config":config,"fixtures":fixtures,"exit_code":result.exit_code,
        "worker_groups":worker_witness.groups,
        "request_worker_groups":worker_witness.by_request.iter()
            .map(|(id, row)| (id.clone(), row.group)).collect::<BTreeMap<_, _>>(),
        "received":captures.iter().map(|capture| json!({
            "method":capture.method,"route":capture.route,
            "request_id":capture.header("x-request-id").map(|value| std::str::from_utf8(value).unwrap()),
            "content_type":capture.header("content-type").map(|value| std::str::from_utf8(value).unwrap()),
            "body_base64":STANDARD.encode(&capture.body)
        })).collect::<Vec<_>>()
    });
    if std::env::var_os("AIPERF_GRAPH_METRIC_EVIDENCE_DIR").is_some() {
        use std::io::Write;
        let path = artifact_dir.join("graph-metric-request-receipt.json");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        file.write_all(&serde_json::to_vec_pretty(&receipt).unwrap())
            .unwrap();
        file.sync_all().unwrap();
        eprintln!(
            "graph metric retained artifact directory {}",
            artifact_dir.display()
        );
    }
    assert!(result.success(), "{arm}: {}", result.output());
    let records = result.artifacts.jsonl();
    let raw = result.artifacts.raw_records();
    let report = result.artifacts.native_json();
    let summary = result.artifacts.json();
    let heartbeat = result
        .artifacts
        .read_json_file("**/distributed-heartbeat.json");
    // Complete, untruncated parsed artifacts also survive in the parent's test
    // log, including when the optional durable artifact root is not supplied.
    eprintln!(
        "distributed graph metric artifact witness {}",
        json!({
            "receipt":receipt,"records":records,"raw":raw,"report":report,"summary":summary,"heartbeat":heartbeat
        })
    );
    assert_eq!(records.len(), 4, "two warmup and two profiling rows");
    assert_eq!(raw.len(), 4);
    let posts: Vec<_> = captures
        .iter()
        .filter(|capture| capture.method == "POST")
        .collect();
    assert_eq!(posts.len(), 4);
    assert_eq!(heartbeat["counters"]["issued"], 4);
    assert_eq!(heartbeat["counters"]["completed"], 4);
    assert_eq!(heartbeat["counters"]["errored"], 0);
    // Final heartbeat timings are report-equivalent, not the empty sketches
    // that would distinguish exact-fold shipping from retained records.
    assert_eq!(heartbeat["schema_version"], 2);
    assert!(report["metrics"].get("request_latency").is_some());
    for metric in [
        "time_to_first_token",
        "inter_token_latency",
        "request_latency",
    ] {
        assert_eq!(
            heartbeat["metrics"].get(metric),
            report["metrics"].get(metric),
            "{arm}: {metric}"
        );
    }
    assert_eq!(summary["request_latency"]["count"], 2);
    let mut ids = std::collections::BTreeSet::new();
    let mut owners = BTreeMap::<(String, usize), usize>::new();
    let mut clip_ids = BTreeMap::<String, std::collections::BTreeSet<usize>>::new();
    let mut populations = BTreeMap::<(String, String), Vec<f64>>::new();
    for record in &records {
        assert!(record.get("error").is_none_or(Value::is_null), "{record}");
        let metadata = &record["metadata"];
        assert_eq!(metadata["was_cancelled"], false);
        let id = metadata["x_request_id"].as_str().unwrap();
        assert!(ids.insert(id), "duplicate request id");
        let joined: Vec<_> = raw
            .iter()
            .filter(|row| row["metadata"]["x_request_id"] == id)
            .collect();
        assert_eq!(joined.len(), 1);
        let wire = joined[0];
        assert_eq!(wire["status"], 200);
        let received: Vec<_> = posts
            .iter()
            .filter(|capture| capture.header("x-request-id") == Some(id.as_bytes()))
            .collect();
        assert_eq!(received.len(), 1);
        let capture = received[0];
        assert_eq!(capture.route, route);
        let phase = metadata["benchmark_phase"].as_str().unwrap();
        assert!(matches!(phase, "warmup" | "profiling"));
        assert_eq!(
            metadata["phase_index"],
            if phase == "warmup" { 0 } else { 1 }
        );
        let worker = worker_witness
            .by_request
            .get(id)
            .expect("merged UUID belongs to an independently captured actual group");
        assert_eq!(
            *record, worker.record,
            "merged record preserves actual group content"
        );
        assert_eq!(
            *wire, worker.raw,
            "merged raw preserves actual group content"
        );
        // One reactor slot in EACH group: this field is intentionally local,
        // and cannot distinguish the two independently observed group owners.
        assert_eq!(metadata["worker_id"], "0");
        *owners.entry((phase.to_string(), worker.group)).or_default() += 1;
        for field in [
            "worker_id",
            "conversation_id",
            "benchmark_phase",
            "phase_index",
            "credit_issued_monotonic_ns",
            "request_start_monotonic_ns",
            "request_end_monotonic_ns",
        ] {
            assert_eq!(wire["metadata"][field], metadata[field], "raw join {field}");
        }
        let conversation = metadata["conversation_id"].as_str().unwrap();
        let template =
            aiperf_core::model::graph::model::graph_trace_instance_template_id(conversation)
                .unwrap();
        let index: usize = template
            .strip_prefix("ownership-")
            .unwrap()
            .parse()
            .unwrap();
        assert!(clip_ids.entry(phase.to_string()).or_default().insert(index));
        let clip = if endpoint == AUDIO.endpoint {
            let parts = multipart_parts(capture);
            let file = one_part(&parts, AUDIO.field);
            assert_eq!(file.filename.as_deref(), Some(AUDIO.filename));
            assert_eq!(file.headers["content-type"], AUDIO.content_type);
            assert_eq!(one_part(&parts, "model").bytes, DEFAULT_MODEL.as_bytes());
            file.bytes.clone()
        } else {
            let body: Value = serde_json::from_slice(&capture.body).unwrap();
            assert_eq!(body, wire["payload"], "retained and actually received JSON");
            let messages = if endpoint == "responses" {
                &body["input"]
            } else {
                &body["messages"]
            };
            assert_eq!(*messages, fixtures[index]["turns"][0]["messages"]);
            STANDARD
                .decode(
                    messages[0]["content"][1]["input_audio"]["data"]
                        .as_str()
                        .unwrap(),
                )
                .unwrap()
        };
        assert_eq!(clip, clips[index], "captured bytes belong to this node");
        let responses = wire["responses"].as_array().unwrap();
        assert_eq!(responses.len(), 1, "nonstreaming real response");
        assert!(!responses[0]["text"].as_str().unwrap().is_empty());
        let issue = metadata["credit_issued_monotonic_ns"]
            .as_i64()
            .expect("accepted node tick");
        let start = metadata["request_start_monotonic_ns"].as_i64().unwrap();
        let end = metadata["request_end_monotonic_ns"].as_i64().unwrap();
        assert!(issue <= start && start <= end);
        let offset =
            responses[0]["perf_ns"].as_i64().unwrap() - wire["start_perf_ns"].as_i64().unwrap();
        assert!((0..=end - start).contains(&offset));
        let credit = (start - issue) as f64 / 1e6;
        let effective = (start + offset - issue) as f64 / 1e6;
        let metrics = &record["metrics"];
        for (tag, expected) in [
            ("credit_to_start_latency", credit),
            ("effective_latency", effective),
        ] {
            if measured {
                assert_eq!(metrics[tag]["unit"], "ms");
                metric_close(&metrics[tag]["value"], expected);
            } else {
                assert!(
                    metrics.get(tag).is_none(),
                    "normal internal record gate: {record}"
                );
            }
            populations
                .entry((phase.to_string(), tag.to_string()))
                .or_default()
                .push(expected);
        }
        let utc_issue = metadata["credit_issued_ns"].as_f64().unwrap();
        let utc_start = metadata["request_start_ns"].as_f64().unwrap();
        let utc_end = metadata["request_end_ns"].as_f64().unwrap();
        assert!(((utc_start - utc_issue) - (start - issue) as f64).abs() <= 1024.0);
        assert!(((utc_end - utc_start) - offset as f64).abs() <= 1024.0);
        let latency = metrics["request_latency"]["value"].as_f64().unwrap();
        assert_eq!(metrics["request_latency"]["unit"], "ms");
        assert!(latency.is_finite() && latency > 0.0);
        metric_close(&metrics["request_latency"]["value"], offset as f64 / 1e6);
        if measured {
            // This fixed PCM header gives an independent duration calculation
            // from the captured byte length, not a copied metric or fixture scalar.
            assert_eq!(&clip[..44], &clips[index][..44]);
            let duration = (clip.len() - 44) as f64 / 16_000.0;
            for (tag, unit, expected) in [
                ("audio_duration", "sec", duration),
                ("rtfx", "ratio", duration / (latency / 1000.0)),
            ] {
                assert_eq!(metrics[tag]["unit"], unit);
                metric_close(&metrics[tag]["value"], expected);
                populations
                    .entry((phase.to_string(), tag.to_string()))
                    .or_default()
                    .push(expected);
            }
        } else {
            for tag in ["audio_duration", "rtfx"] {
                assert!(
                    metrics.get(tag).is_none(),
                    "successful unmeasured input: {record}"
                );
            }
        }
    }
    for phase in ["warmup", "profiling"] {
        assert_eq!(
            clip_ids[phase],
            std::collections::BTreeSet::from([0, 1]),
            "each phase must actually dispatch both distinct clips"
        );
        // Configuring two groups is not proof: BOTH must own a real received,
        // UUID-joined raw record in EACH phase. No controller record is invented.
        for group in [0, 1] {
            assert_eq!(owners.get(&(phase.to_string(), group)), Some(&1));
        }
        let metrics = if phase == "warmup" {
            &report["warmup_metrics"]
        } else {
            &report["metrics"]
        };
        assert!(metrics.is_object(), "actual {phase} report");
        assert_eq!(
            metrics["request_count"]["series"][0]["stats"]["total"].as_f64(),
            Some(2.0)
        );
        for (tag, unit) in [
            ("credit_to_start_latency", "ms"),
            ("effective_latency", "ms"),
            ("audio_duration", "sec"),
            ("rtfx", "ratio"),
        ] {
            let samples = populations
                .get(&(phase.to_string(), tag.to_string()))
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            assert_metric_population(metrics, tag, unit, samples);
            if phase == "profiling" {
                if samples.is_empty() {
                    assert!(summary.get(tag).is_none());
                } else {
                    assert_eq!(summary[tag]["unit"], unit);
                    metric_close(
                        &summary[tag]["avg"],
                        samples.iter().sum::<f64>() / samples.len() as f64,
                    );
                    metric_close(
                        &summary[tag]["min"],
                        samples.iter().copied().reduce(f64::min).unwrap(),
                    );
                    metric_close(
                        &summary[tag]["max"],
                        samples.iter().copied().reduce(f64::max).unwrap(),
                    );
                    if matches!(tag, "audio_duration" | "rtfx") {
                        assert_eq!(summary[tag]["count"].as_f64(), Some(samples.len() as f64));
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn distributed_graph_issue_and_embedded_wav_metrics_keep_worker_ownership() {
    for (endpoint, route) in [
        ("chat", "/v1/chat/completions"),
        ("responses", "/v1/responses"),
    ] {
        for measured in [true, false] {
            distributed_graph_metric_ownership(endpoint, route, measured).await;
        }
    }
}

#[tokio::test]
async fn distributed_graph_held_wav_transcription_metrics_keep_worker_ownership() {
    for measured in [true, false] {
        distributed_graph_metric_ownership(AUDIO.endpoint, AUDIO.route, measured).await;
    }
}

async fn png_baseline(switch: &str, disabled: &str) {
    assert_eq!(&PNG[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&PNG[16..24], &[0, 0, 0, 1, 0, 0, 0, 1]);
    let content = json!([
        {"type":"text","text":PROMPT},
        {"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}", STANDARD.encode(PNG))}}
    ]);
    graph_upload_baseline(IMAGE, content, PNG, Some(PROMPT), switch, disabled).await;
}

fn distinct_held(upload: Upload, tag: u8) -> Vec<u8> {
    if upload.endpoint == AUDIO.endpoint {
        let mut wav = held_wav();
        wav[44..46].copy_from_slice(&i16::from(tag).to_le_bytes());
        return wav;
    }
    // A valid ancillary PNG text chunk distinguishes exact bytes without a codec
    // generator or transcode. Keep IHDR/IDAT/IEND and the 1x1 image unchanged.
    let mut chunk = b"tEXtcase\0".to_vec();
    chunk.push(tag);
    let mut crc = u32::MAX;
    for byte in &chunk {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & 0_u32.wrapping_sub(crc & 1));
        }
    }
    let mut png = PNG[..PNG.len() - 12].to_vec();
    png.extend_from_slice(&((chunk.len() - 4) as u32).to_be_bytes());
    png.extend_from_slice(&chunk);
    png.extend_from_slice(&(!crc).to_be_bytes());
    png.extend_from_slice(&PNG[PNG.len() - 12..]);
    png
}

fn current_turn(upload: Upload, tag: &str, bytes: &[u8]) -> Value {
    let part = if upload.endpoint == AUDIO.endpoint {
        json!({"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(bytes)}})
    } else {
        json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}", STANDARD.encode(bytes))}})
    };
    json!({"model":format!("current-node-{tag}"),"streaming":false,"max_tokens":4,
        "messages":[{"role":"user","content":[{"type":"text","text":format!("current prompt {tag}")},part]}]})
}

struct ExpectedCurrent {
    tag: &'static str,
    session: &'static str,
    turn: u64,
    depth: u64,
    bytes: Vec<u8>,
}

fn assert_lifecycle_uploads(
    result: &RunResult,
    captures: &[RequestCapture],
    upload: Upload,
    expected: &[ExpectedCurrent],
) {
    let records = result.artifacts.jsonl();
    let raw = result.artifacts.raw_records();
    let posts: Vec<_> = captures
        .iter()
        .filter(|capture| capture.method == "POST")
        .collect();
    assert_eq!(posts.len(), expected.len());
    assert_eq!(records.len(), expected.len());
    assert_eq!(raw.len(), expected.len());
    let mut seen = std::collections::BTreeSet::new();
    for capture in posts {
        assert_eq!(capture.route, upload.route);
        let parts = multipart_parts(capture);
        let model = std::str::from_utf8(&one_part(&parts, "model").bytes).unwrap();
        let expected = expected
            .iter()
            .find(|item| model == format!("current-node-{}", item.tag))
            .unwrap();
        assert!(
            seen.insert(expected.tag),
            "each authored node must be seen once"
        );
        let file = one_part(&parts, upload.field);
        assert_eq!(file.filename.as_deref(), Some(upload.filename));
        assert_eq!(file.headers["content-type"], upload.content_type);
        assert_eq!(
            file.bytes, expected.bytes,
            "node {}, not an unordered upload multiset",
            expected.tag
        );
        if upload.endpoint == IMAGE.endpoint {
            assert_eq!(
                one_part(&parts, "prompt").bytes,
                format!("current prompt {}", expected.tag).as_bytes()
            );
        }
        let uuid = std::str::from_utf8(capture.header("x-request-id").unwrap()).unwrap();
        let matching_records: Vec<_> = records
            .iter()
            .filter(|row| row["metadata"]["x_request_id"] == uuid)
            .collect();
        let matching_raw: Vec<_> = raw
            .iter()
            .filter(|row| row["metadata"]["x_request_id"] == uuid)
            .collect();
        assert_eq!(matching_records.len(), 1);
        assert_eq!(matching_raw.len(), 1);
        for row in [matching_records[0], matching_raw[0]] {
            assert!(row.get("error").is_none_or(Value::is_null), "{row}");
            let metadata = &row["metadata"];
            assert_eq!(metadata["benchmark_phase"], "profiling");
            assert_eq!(metadata["turn_index"], expected.turn);
            assert_eq!(metadata["agent_depth"], expected.depth);
            assert!(
                metadata["x_correlation_id"]
                    .as_str()
                    .unwrap()
                    .ends_with(&format!(":{}", expected.session)),
                "{metadata}"
            );
            if expected.depth == 1 {
                assert!(
                    metadata["parent_correlation_id"]
                        .as_str()
                        .unwrap()
                        .ends_with(":root")
                );
                assert_eq!(
                    metadata["root_correlation_id"],
                    metadata["parent_correlation_id"]
                );
            }
        }
        let raw = matching_raw[0];
        assert_eq!(raw["status"], 200);
        assert_eq!(
            raw["request_headers"]["content-type"]
                .as_str()
                .unwrap()
                .as_bytes(),
            capture.header("content-type").unwrap()
        );
    }
    assert_eq!(seen.len(), expected.len());
    let summary = result.artifacts.json();
    assert_eq!(summary["request_latency"]["count"], expected.len());
    assert!(
        summary["request_latency"]["avg"]
            .as_f64()
            .is_some_and(|v| v.is_finite() && v > 0.0)
    );
    eprintln!(
        "canonical-current-media lifecycle artifact witness {}",
        json!({"records":records,"raw":raw,"summary":summary})
    );
}

async fn current_chain_and_fork(upload: Upload, disabled: &str) {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        fixed_output_tokens: Some(0),
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    })
    .await;
    let bytes: Vec<_> = (*b"abcde")
        .into_iter()
        .map(|tag| distinct_held(upload, tag))
        .collect();
    for pair in bytes.windows(2) {
        assert_eq!(pair[0].len(), pair[1].len());
        assert_ne!(pair[0], pair[1]);
    }
    let a = current_turn(upload, "a", &bytes[0]);
    let mut b = current_turn(upload, "b", &bytes[1]);
    b["forks"] = json!([{"child":"child-c"},{"child":"child-d"}]);
    if upload.endpoint == AUDIO.endpoint {
        b["messages"][0]["content"].as_array_mut().unwrap().push(json!({"type":"input_audio","input_audio":{"format":"wav","data":STANDARD.encode(&bytes[4])}}));
    }
    let fixtures = vec![
        json!({"session_id":"root","turns":[a,b]}),
        json!({"session_id":"child-c","turns":[current_turn(upload,"c",&bytes[2])]}),
        json!({"session_id":"child-d","turns":[current_turn(upload,"d",&bytes[3])]}),
    ];
    let input = write_jsonl(
        harness.artifact_path(),
        "current-lifecycle.dag.jsonl",
        &fixtures,
    );
    let arm = format!("{}-chain-fork-switch-{disabled}", upload.endpoint);
    let result = media_run_env_in(
        &harness,
        upload.endpoint,
        &format!(
            "{} --input-file {} --custom-dataset-type dag_jsonl --num-conversations 1",
            base_args(&harness, upload),
            input.display()
        ),
        &arm,
        &[("AIPERF_DISABLE_FLATGRAPH", disabled)],
    );
    let captures = harness.mock.state.request_captures();
    retain_witness(&arm, &json!(fixtures), &result, &captures);
    if upload.endpoint == AUDIO.endpoint {
        // The mock is pinned to zero output tokens, so the transcript is empty.
        // An empty transcript is a contentless failure under the
        // endpoint contract, not a successful empty delta: the client rejects
        // it and graph execution aborts on the failed first node, so B and both
        // forks never fire.
        assert!(
            !result.success(),
            "{arm}: an empty transcript must fail the run"
        );
        let posts: Vec<_> = captures
            .iter()
            .filter(|capture| capture.method == "POST")
            .collect();
        assert_eq!(posts.len(), 1, "failed A must not unlock B or its forks");
        assert_eq!(posts[0].route, AUDIO.route);
        let parts = multipart_parts(posts[0]);
        assert_eq!(one_part(&parts, "file").bytes, bytes[0]);
        let raw = result.artifacts.raw_records();
        assert_eq!(raw.len(), 1);
        assert_eq!(raw[0]["status"], 200);
        assert!(raw[0]["error"].is_object(), "{raw:?}");
        let responses = raw[0]["responses"].as_array().unwrap();
        assert_eq!(responses.len(), 1);
        let body: Value = serde_json::from_str(responses[0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(body["text"], "");
        return;
    }
    assert!(result.success(), "{arm}: {}", result.output());
    let expected = vec![
        ExpectedCurrent {
            tag: "a",
            session: "root",
            turn: 0,
            depth: 0,
            bytes: bytes[0].clone(),
        },
        ExpectedCurrent {
            tag: "b",
            session: "root",
            turn: 1,
            depth: 0,
            bytes: bytes[1].clone(),
        },
        ExpectedCurrent {
            tag: "c",
            session: "child-c",
            turn: 0,
            depth: 1,
            bytes: bytes[2].clone(),
        },
        ExpectedCurrent {
            tag: "d",
            session: "child-d",
            turn: 0,
            depth: 1,
            bytes: bytes[3].clone(),
        },
    ];
    assert_lifecycle_uploads(&result, &captures, upload, &expected);
}

async fn current_text_only_after_media(upload: Upload, disabled: &str) {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    })
    .await;
    let bytes = distinct_held(upload, b'a');
    let fixture = json!({"session_id":"root","turns":[current_turn(upload,"a",&bytes),
        {"model":"current-node-refusal","streaming":false,"max_tokens":4,"messages":[{"role":"user","content":"current text only; no earlier-turn fallback"}]}]});
    let input = write_jsonl(
        harness.artifact_path(),
        "current-text-only.dag.jsonl",
        std::slice::from_ref(&fixture),
    );
    let arm = format!("{}-text-only-after-a-switch-{disabled}", upload.endpoint);
    let result = media_run_env_in(
        &harness,
        upload.endpoint,
        &format!(
            "{} --input-file {} --custom-dataset-type dag_jsonl --num-conversations 1",
            base_args(&harness, upload),
            input.display()
        ),
        &arm,
        &[("AIPERF_DISABLE_FLATGRAPH", disabled)],
    );
    let captures = harness.mock.state.request_captures();
    retain_witness(&arm, &fixture, &result, &captures);
    assert!(
        !result.success(),
        "the offending current text-only successor must refuse"
    );
    let diagnostic = format!("{} {}", result.output(), retained_diagnostics(&result));
    assert!(diagnostic.contains("endpoint_materialize"), "{diagnostic}");
    assert!(
        diagnostic.contains(if upload.endpoint == AUDIO.endpoint {
            "requires audio content"
        } else {
            "requires a reference image"
        }),
        "{diagnostic}"
    );
    assert_lifecycle_uploads(
        &result,
        &captures,
        upload,
        &[ExpectedCurrent {
            tag: "a",
            session: "root",
            turn: 0,
            depth: 0,
            bytes,
        }],
    );
}

#[tokio::test]
async fn current_wav_chain_empty_reply_first_clip_and_forks_with_flat_switch_enabled() {
    current_chain_and_fork(AUDIO, "0").await;
}
#[tokio::test]
async fn current_wav_chain_empty_reply_first_clip_and_forks_with_flat_switch_disabled() {
    current_chain_and_fork(AUDIO, "1").await;
}
#[tokio::test]
async fn current_png_chain_text_and_forks_with_flat_switch_enabled() {
    current_chain_and_fork(IMAGE, "0").await;
}
#[tokio::test]
async fn current_png_chain_text_and_forks_with_flat_switch_disabled() {
    current_chain_and_fork(IMAGE, "1").await;
}
#[tokio::test]
async fn current_text_only_after_wav_refuses_without_stale_upload_with_flat_switch_enabled() {
    current_text_only_after_media(AUDIO, "0").await;
}
#[tokio::test]
async fn current_text_only_after_wav_refuses_without_stale_upload_with_flat_switch_disabled() {
    current_text_only_after_media(AUDIO, "1").await;
}
#[tokio::test]
async fn current_text_only_after_png_refuses_without_stale_upload_with_flat_switch_enabled() {
    current_text_only_after_media(IMAGE, "0").await;
}
#[tokio::test]
async fn current_text_only_after_png_refuses_without_stale_upload_with_flat_switch_disabled() {
    current_text_only_after_media(IMAGE, "1").await;
}

#[tokio::test]
async fn current_authored_wav_reaches_transcription_with_flat_switch_enabled() {
    wav_baseline("flat-enabled", "0").await;
}

#[tokio::test]
async fn current_authored_wav_reaches_transcription_with_flat_switch_disabled() {
    wav_baseline("general", "1").await;
}

#[tokio::test]
async fn current_authored_wav_transcription_records_measured_audio_duration_and_rtfx_with_flat_switch_enabled()
 {
    wav_measurement_baseline("flat-enabled", "0").await;
}

#[tokio::test]
async fn current_authored_wav_transcription_records_measured_audio_duration_and_rtfx_with_flat_switch_disabled()
 {
    wav_measurement_baseline("general", "1").await;
}

#[tokio::test]
async fn current_authored_wav_transcription_measurement_excludes_warmup_and_binds_unequal_durations_with_flat_switch_enabled()
 {
    wav_measurement_phase_and_unequal_baseline("flat-enabled", "0").await;
}

#[tokio::test]
async fn current_authored_wav_transcription_measurement_excludes_warmup_and_binds_unequal_durations_with_flat_switch_disabled()
 {
    wav_measurement_phase_and_unequal_baseline("general", "1").await;
}

#[tokio::test]
async fn current_authored_png_and_text_reach_image_edit_with_flat_switch_enabled() {
    png_baseline("flat-enabled", "0").await;
}

#[tokio::test]
async fn current_authored_png_and_text_reach_image_edit_with_flat_switch_disabled() {
    png_baseline("general", "1").await;
}

/// Assert an actual successful request before comparing consumer-specific media.
/// The retained witness precedes this helper, including for a materialization refusal.
fn assert_broader_json_wire(
    result: &RunResult,
    captures: &[RequestCapture],
    route: &str,
    expected: &Value,
    expected_image_count: Option<f64>,
) {
    assert!(
        result.success(),
        "native media run failed: exit={} stderr={}",
        result.exit_code,
        redacted(&result.stderr)
    );
    let posts: Vec<_> = captures
        .iter()
        .filter(|capture| capture.method == "POST")
        .collect();
    assert_eq!(posts.len(), 1, "exactly one real inference POST");
    let capture = posts[0];
    assert_eq!(capture.route, route);
    let body: Value = serde_json::from_slice(&capture.body).expect("captured JSON request");
    let records = result.artifacts.jsonl();
    let raw = result.artifacts.raw_records();
    assert_eq!(records.len(), 1);
    assert_eq!(raw.len(), 1);
    assert!(
        records[0].get("error").is_none_or(Value::is_null),
        "{}",
        records[0]
    );
    assert_eq!(raw[0]["status"], 200);
    let id = records[0]["metadata"]["x_request_id"].as_str().unwrap();
    assert_eq!(capture.header("x-request-id"), Some(id.as_bytes()));
    assert_eq!(raw[0]["metadata"]["x_request_id"], id);
    assert_eq!(
        records[0]["metrics"]["num_images"]["value"].as_f64(),
        expected_image_count,
        "same-record image evidence must not reuse replaced typed input counts"
    );
    if expected_image_count.is_none() {
        assert!(
            records[0]["metrics"]
                .get("num_images")
                .is_none_or(Value::is_null),
            "unowned replacement count remains absent, not zero or the stale sample count"
        );
    }
    assert_eq!(
        raw[0]["payload"], body,
        "raw artifact matches the actual received request"
    );
    for (field, value) in expected.as_object().unwrap() {
        assert_eq!(&body[field], value, "exact {field} on the received wire");
    }
}

async fn broader_current_images_baseline(endpoint: &str, texts: &[&str]) {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    })
    .await;
    let images: Vec<String> = (*b"AB")
        .into_iter()
        .map(|tag| {
            format!(
                "data:image/png;base64,{}",
                STANDARD.encode(distinct_held(IMAGE, tag))
            )
        })
        .collect();
    assert_ne!(
        images[0], images[1],
        "ordered equal-length distinct held PNGs"
    );
    let joined = texts.join(" ");
    // KServe's model occupies one path segment; the shared default has a slash.
    let model = if endpoint == "kserve_v2_vlm" {
        "gpt-4"
    } else {
        DEFAULT_MODEL
    };
    let vlm_route = format!("/v2/models/{model}/infer");
    let (route, expected) = match endpoint {
        "image_retrieval" => (
            "/v1/infer",
            json!({"input": images.iter().map(|image| {
            json!({"type":"image_url","url":image})
        }).collect::<Vec<_>>()}),
        ),
        "nim_embeddings" => {
            // Both image-only and equal-length paired text/image inputs are
            // supported by the local formatter. Do not invent provider pairing.
            assert!(texts.is_empty() || texts.len() == images.len());
            let input: Vec<String> = images
                .iter()
                .enumerate()
                .map(|(index, image)| {
                    if texts.is_empty() {
                        image.clone()
                    } else {
                        format!("{} {image}", texts[index])
                    }
                })
                .collect();
            (
                "/v1/embeddings",
                json!({"model":DEFAULT_MODEL,"input":input}),
            )
        }
        "ollama_generate" => (
            "/api/generate",
            json!({
                "model":DEFAULT_MODEL,"prompt":joined,"stream":false,
                "images":images,"options":{"num_predict":4}
            }),
        ),
        "ollama_chat" => (
            "/api/chat",
            json!({
                "model":DEFAULT_MODEL,"messages":[{"role":"user","content":joined,"images":images}],
                "stream":false,"options":{"num_predict":4}
            }),
        ),
        "kserve_v2_vlm" => (
            vlm_route.as_str(),
            json!({"inputs":[
                {"name":"text_input","datatype":"BYTES","shape":[1],"data":[joined]},
                {"name":"image","datatype":"BYTES","shape":[2],"data":images},
                {"name":"max_tokens","datatype":"INT32","shape":[1],"data":[4]}
            ]}),
        ),
        _ => panic!("unsupported baseline endpoint {endpoint}"),
    };
    let tokenizer = media_tokenizer_args(endpoint);
    let base = format!(
        "--model {model} --url {} --endpoint-type {endpoint} --streaming false \
         --concurrency 1 --workers-max 1 {tokenizer} --export-level raw \
         --no-server-metrics --no-gpu-telemetry --no-auto-plot --ui simple --random-seed 7",
        harness.mock.url,
    );
    // An absent text modality is not an authored empty Text content group.
    let mut control_row = json!({"images":images,"output_length":4});
    if !texts.is_empty() {
        control_row["texts"] = json!(texts);
    }
    let control_input = write_jsonl(
        harness.artifact_path(),
        "broader-media.single.jsonl",
        std::slice::from_ref(&control_row),
    );
    let control = media_run_env_in(
        &harness,
        endpoint,
        &format!(
            "{base} --input-file {} --custom-dataset-type single_turn --num-conversations 1",
            control_input.display()
        ),
        "broader-scheduled-exact-control",
        &[],
    );
    let captures = harness.mock.state.request_captures();
    retain_witness(
        "broader-scheduled-exact-control",
        &control_row,
        &control,
        &captures,
    );
    assert_broader_json_wire(&control, &captures, route, &expected, Some(2.0));

    let mut parts: Vec<Value> = texts
        .iter()
        .map(|text| json!({"type":"text","text":text}))
        .collect();
    parts.extend(
        images
            .iter()
            .map(|image| json!({"type":"image_url","image_url":{"url":image}})),
    );
    let fixture = json!({"session_id":"broader-current-media","turns":[{
        "model":model,"streaming":false,"max_tokens":4,
        "messages":[{"role":"user","content":parts}]
    }]});
    let graph_input = write_jsonl(
        harness.artifact_path(),
        "broader-media.dag.jsonl",
        std::slice::from_ref(&fixture),
    );
    harness.mock.state.clear_request_captures();
    let graph = media_run_env_in(
        &harness,
        endpoint,
        &format!(
            "{base} --input-file {} --custom-dataset-type dag_jsonl --num-conversations 1",
            graph_input.display()
        ),
        "broader-graph-exact-wire",
        &[("AIPERF_DISABLE_FLATGRAPH", "1")],
    );
    let captures = harness.mock.state.request_captures();
    retain_witness("broader-graph-exact-wire", &fixture, &graph, &captures);
    // The same local endpoint/media control must pass first.
    assert_broader_json_wire(&graph, &captures, route, &expected, Some(2.0));
}

async fn broader_scheduled_ollama_replacement_baseline(endpoint: &str) {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    })
    .await;
    let images: Vec<String> = (*b"ABC")
        .into_iter()
        .map(|tag| {
            format!(
                "data:image/png;base64,{}",
                STANDARD.encode(distinct_held(IMAGE, tag))
            )
        })
        .collect();
    let prompt = "scheduled typed image count control";
    let row = json!({"text":prompt,"images":&images[..2],"output_length":4});
    let (route, expected, replacement) = match endpoint {
        "ollama_generate" => (
            "/api/generate",
            json!({"model":DEFAULT_MODEL,"prompt":prompt,"stream":false,
                "images":&images[..2],"options":{"num_predict":4}}),
            json!({"images":[images[2]]}),
        ),
        "ollama_chat" => (
            "/api/chat",
            json!({"model":DEFAULT_MODEL,"stream":false,"options":{"num_predict":4},
                "messages":[{"role":"user","content":prompt,"images":&images[..2]}]}),
            json!({"messages":[{"role":"user","content":"replacement only",
                "images":[images[2]]}]}),
        ),
        _ => panic!("unsupported scheduled replacement endpoint {endpoint}"),
    };
    let base = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type {endpoint} --streaming false \
         --custom-dataset-type single_turn --num-conversations 1 \
         --concurrency 1 --workers-max 1 --tokenizer builtin --export-level raw \
         --no-server-metrics --no-gpu-telemetry --no-auto-plot --ui simple --random-seed 7",
        harness.mock.url,
    );
    let control_input = write_jsonl(
        harness.artifact_path(),
        "ollama-replacement-control.single.jsonl",
        std::slice::from_ref(&row),
    );
    let control = harness.run_env_in(
        &format!("{base} --input-file {}", control_input.display()),
        "ollama-scheduled-two-image-control",
        &[],
    );
    let captures = harness.mock.state.request_captures();
    retain_witness(
        "ollama-scheduled-two-image-control",
        &row,
        &control,
        &captures,
    );
    assert_broader_json_wire(&control, &captures, route, &expected, Some(2.0));

    // Both supported override surfaces replace two typed images with one
    // distinct held image. Final-body extraction owns Ollama's native image
    // arrays, so the scheduled caller reports one rather than reusing the
    // original sample's two-image count.
    let mut replacement_expected = expected;
    replacement_expected
        .as_object_mut()
        .unwrap()
        .extend(replacement.as_object().unwrap().clone());
    for surface in ["endpoint", "turn"] {
        let mut authored = row.clone();
        let extra_args = if surface == "endpoint" {
            let serialized = serde_json::to_string(&replacement).unwrap();
            assert!(!serialized.contains('\''), "fixed JSON needs no escaping");
            let args = format!(" --extra-inputs '{serialized}'");
            assert_eq!(shell_split(&args), vec!["--extra-inputs", &serialized]);
            args
        } else {
            authored["extra"] = replacement.clone();
            String::new()
        };
        let arm = format!("ollama-scheduled-{surface}-replacement");
        let input = write_jsonl(
            harness.artifact_path(),
            &format!("{arm}.single.jsonl"),
            std::slice::from_ref(&authored),
        );
        harness.mock.state.clear_request_captures();
        let result = harness.run_env_in(
            &format!("{base} --input-file {}{extra_args}", input.display()),
            &arm,
            &[],
        );
        let captures = harness.mock.state.request_captures();
        retain_witness(
            &arm,
            &json!({"row":authored,"replacement":replacement,"surface":surface}),
            &result,
            &captures,
        );
        assert_broader_json_wire(&result, &captures, route, &replacement_expected, Some(1.0));
    }
}

#[tokio::test]
async fn broader_scheduled_ollama_generate_image_replacements_abstain_from_stale_counts() {
    broader_scheduled_ollama_replacement_baseline("ollama_generate").await;
}

#[tokio::test]
async fn broader_scheduled_ollama_chat_message_replacements_abstain_from_stale_counts() {
    broader_scheduled_ollama_replacement_baseline("ollama_chat").await;
}

#[tokio::test]
async fn broader_current_pngs_reach_nim_image_retrieval() {
    broader_current_images_baseline("image_retrieval", &[]).await;
}

#[tokio::test]
async fn broader_current_pngs_reach_nim_embeddings_image_only() {
    broader_current_images_baseline("nim_embeddings", &[]).await;
}

#[tokio::test]
async fn broader_current_pngs_reach_nim_embeddings_paired_text() {
    broader_current_images_baseline("nim_embeddings", &["pair alpha", "pair beta"]).await;
}

#[tokio::test]
async fn broader_current_pngs_reach_ollama_generate() {
    broader_current_images_baseline("ollama_generate", &["current alpha", "current beta"]).await;
}

#[tokio::test]
async fn broader_current_pngs_reach_ollama_chat() {
    broader_current_images_baseline("ollama_chat", &["current alpha", "current beta"]).await;
}

#[tokio::test]
async fn broader_current_pngs_reach_kserve_vlm_http_with_exact_image_counts() {
    broader_current_images_baseline("kserve_v2_vlm", &["current alpha", "current beta"]).await;
}

async fn broader_history_wire(endpoint: &str) {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        fixed_output_tokens: Some(2),
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    })
    .await;
    let images: Vec<_> = (*b"ABC")
        .into_iter()
        .map(|tag| {
            format!(
                "data:image/png;base64,{}",
                STANDARD.encode(distinct_held(IMAGE, tag))
            )
        })
        .collect();
    let own_images = [&images[1], &images[2], &images[1]];
    let image_part = |image: &str| json!({"type":"image_url","image_url":{"url":image}});
    let mut child_parts = vec![];
    if endpoint != "nim_embeddings" {
        child_parts.push(json!({"type":"text","text":"child"}));
    }
    child_parts.extend(own_images.iter().map(|image| image_part(image)));
    let mut turns = vec![
        json!({"streaming":false,"max_tokens":4,"messages":[{"role":"user","content":[
            {"type":"text","text":"root"},image_part(&images[0])
        ]}]}),
        json!({"streaming":false,"max_tokens":4,"messages":[{"role":"user","content":child_parts}]}),
    ];
    if endpoint != "nim_embeddings" {
        turns.push(
            json!({"streaming":false,"max_tokens":4,"messages":[{"role":"user","content":"tail"}]}),
        );
    }
    let fixture = json!({"session_id":"broader-history","turns":turns});
    let input = write_jsonl(
        harness.artifact_path(),
        "broader-history.dag.jsonl",
        std::slice::from_ref(&fixture),
    );
    for disabled in ["0", "1"] {
        harness.mock.state.clear_request_captures();
        let arm = format!("broader-history-{endpoint}-flat-disabled-{disabled}");
        let result = harness.run_env_in(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type {endpoint} --streaming false \
             --concurrency 1 --workers-max 1 --tokenizer builtin --export-level raw \
             --no-server-metrics --no-gpu-telemetry --no-auto-plot --ui simple --random-seed 7 \
             --input-file {} --custom-dataset-type dag_jsonl --num-conversations 1",
                harness.mock.url,
                input.display()
            ),
            &arm,
            &[("AIPERF_DISABLE_FLATGRAPH", disabled)],
        );
        let captures = harness.mock.state.request_captures();
        retain_witness(&arm, &fixture, &result, &captures);
        assert!(result.success(), "{arm}: {}", result.output());
        let posts: Vec<_> = captures
            .iter()
            .filter(|capture| capture.method == "POST")
            .collect();
        let raw = result.artifacts.raw_records();
        let records = result.artifacts.jsonl();
        let expected_count = if endpoint == "nim_embeddings" { 2 } else { 3 };
        assert_eq!(posts.len(), expected_count);
        assert_eq!(raw.len(), expected_count);
        assert_eq!(records.len(), expected_count);
        let mut replies = Vec::new();
        for (index, capture) in posts.iter().enumerate() {
            let id = std::str::from_utf8(capture.header("x-request-id").unwrap()).unwrap();
            let record = records
                .iter()
                .find(|record| record["metadata"]["x_request_id"] == id)
                .unwrap();
            let raw = raw
                .iter()
                .find(|record| record["metadata"]["x_request_id"] == id)
                .unwrap();
            assert_eq!(raw["status"], 200);
            assert_eq!(record["metadata"]["turn_index"], index);
            let body: Value = serde_json::from_slice(&capture.body).unwrap();
            assert_eq!(raw["payload"], body);
            let expected_images = match index {
                0 => json!([images[0]]),
                1 => json!(own_images),
                _ => Value::Null,
            };
            if endpoint == "nim_embeddings" {
                let expected = if index == 0 {
                    json!([format!("root {}", images[0])])
                } else {
                    expected_images
                };
                assert_eq!(
                    body["input"], expected,
                    "image-only current must not receive history text/vector pairing"
                );
            } else {
                let prompt = match index {
                    0 => "root".to_owned(),
                    1 => format!("root {} child", replies[0]),
                    _ => format!("root {} child {} tail", replies[0], replies[1]),
                };
                let (text, actual_images) = if endpoint == "ollama_generate" {
                    (&body["prompt"], &body["images"])
                } else {
                    (
                        &body["messages"][0]["content"],
                        &body["messages"][0]["images"],
                    )
                };
                assert_eq!(
                    text,
                    &json!(prompt),
                    "complete inherited logical text exactly once"
                );
                assert_eq!(
                    actual_images, &expected_images,
                    "no history image or stale image on text-only successor"
                );
                let response: Value =
                    serde_json::from_str(raw["responses"][0]["text"].as_str().unwrap()).unwrap();
                let reply = if endpoint == "ollama_generate" {
                    &response["response"]
                } else {
                    &response["message"]["content"]
                };
                let reply = reply.as_str().unwrap();
                assert!(!reply.is_empty(), "real inherited-reply premise");
                replies.push(reply.to_owned());
            }
            let count = record["metrics"]["num_images"]["value"]
                .as_f64()
                .unwrap_or(0.0);
            assert_eq!(
                count,
                match index {
                    0 => 1.0,
                    1 => 3.0,
                    _ => 0.0,
                },
                "actual current images, not history/program counts"
            );
        }
        eprintln!(
            "broader-media history artifact witness {}",
            json!({"arm":arm,"raw":raw,"records":records})
        );
    }
}

#[tokio::test]
async fn broader_nim_image_only_history_uses_current_images_with_both_flat_switches() {
    broader_history_wire("nim_embeddings").await;
}
#[tokio::test]
async fn broader_ollama_generate_history_keeps_text_and_current_images_with_both_flat_switches() {
    broader_history_wire("ollama_generate").await;
}
#[tokio::test]
async fn broader_ollama_chat_history_keeps_text_and_current_images_with_both_flat_switches() {
    broader_history_wire("ollama_chat").await;
}

#[tokio::test]
async fn broader_nim_text_only_successor_keeps_nontext_output_guard() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    })
    .await;
    let image = format!("data:image/png;base64,{}", STANDARD.encode(PNG));
    let fixture = json!({"session_id":"nim-text-reader","turns":[
        {"streaming":false,"max_tokens":4,"messages":[{"role":"user","content":[
            {"type":"text","text":"root"},{"type":"image_url","image_url":{"url":image}}
        ]}]},
        {"streaming":false,"max_tokens":4,"messages":[{"role":"user","content":"text-only successor"}]}
    ]});
    let input = write_jsonl(
        harness.artifact_path(),
        "nim-text-reader.dag.jsonl",
        std::slice::from_ref(&fixture),
    );
    let result = harness.run_env_in(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type nim_embeddings --streaming false \
         --concurrency 1 --workers-max 1 --tokenizer builtin --export-level raw \
         --no-server-metrics --no-gpu-telemetry --no-auto-plot --ui simple \
         --input-file {} --custom-dataset-type dag_jsonl --num-conversations 1",
            harness.mock.url,
            input.display()
        ),
        "nim-text-reader",
        &[("AIPERF_DISABLE_FLATGRAPH", "1")],
    );
    let captures = harness.mock.state.request_captures();
    retain_witness("nim-text-reader", &fixture, &result, &captures);
    assert!(!result.success());
    let diagnostics = result.output();
    assert!(
        diagnostics.contains("consumed") && diagnostics.contains("nim_embeddings"),
        "{diagnostics}"
    );
    assert_eq!(
        captures
            .iter()
            .filter(|capture| capture.method == "POST")
            .count(),
        0,
        "actual inherited-vector reader refuses before producer inference"
    );
}
