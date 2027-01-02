// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

use std::io::Cursor;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb};

fn has_openai_media(payload: &serde_json::Value, content_type: &str) -> bool {
    let Some(messages) = payload.get("messages").and_then(|m| m.as_array()) else {
        return false;
    };
    for message in messages {
        if let Some(content) = message.get("content").and_then(|c| c.as_array()) {
            for item in content {
                if item
                    .get(content_type)
                    .map(|v| !v.is_null())
                    .unwrap_or(false)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn has_top_level_media(payload: &serde_json::Value, media_attr: &str) -> bool {
    payload
        .get(media_attr)
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false)
}

fn has_input_media(inputs: &serde_json::Value, media_attr: &str) -> bool {
    let content_type = match media_attr {
        "images" => "image_url",
        "audios" => "input_audio",
        "videos" => "video_url",
        other => other,
    };

    let Some(data) = inputs.get("data").and_then(|d| d.as_array()) else {
        return false;
    };

    for session in data {
        let Some(payloads) = session.get("payloads").and_then(|p| p.as_array()) else {
            continue;
        };
        for payload in payloads {
            if has_openai_media(payload, content_type) {
                return true;
            }
            if has_top_level_media(payload, media_attr) {
                return true;
            }
        }
    }
    false
}

fn has_input_images(inputs: &serde_json::Value) -> bool {
    has_input_media(inputs, "images")
}

/// Whether an OpenAI chat body carries any text content: a bare non-empty
/// string (text-only requests) or a content part with a non-null `text`.
fn has_openai_text(payload: &serde_json::Value) -> bool {
    payload
        .get("messages")
        .and_then(|messages| messages.as_array())
        .is_some_and(|messages| {
            messages.iter().any(|message| match message.get("content") {
                Some(serde_json::Value::String(text)) => !text.is_empty(),
                Some(serde_json::Value::Array(items)) => items.iter().any(|item| {
                    item.get("text")
                        .map(|text| !text.is_null())
                        .unwrap_or(false)
                }),
                _ => false,
            })
        })
}

fn has_input_audio(inputs: &serde_json::Value) -> bool {
    has_input_media(inputs, "audios")
}

fn wav_frames(encoded: &str) -> usize {
    let wav = STANDARD.decode(encoded).expect("valid base64 audio");
    assert!(wav.len() >= 44 && wav.starts_with(b"RIFF") && &wav[8..16] == b"WAVEfmt ");
    assert_eq!(&wav[36..40], b"data");
    assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 48_000);
    assert_eq!(u16::from_le_bytes(wav[34..36].try_into().unwrap()), 16);
    let data_len = u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize;
    assert_eq!(wav.len(), 44 + data_len);
    assert_eq!(data_len % 2, 0);
    data_len / 2
}

fn audio_wav_frames(inputs: &serde_json::Value) -> Vec<usize> {
    let mut frames = Vec::new();
    for session in inputs["data"].as_array().expect("input sessions") {
        for payload in session["payloads"].as_array().expect("saved payloads") {
            if let Some(messages) = payload.get("messages").and_then(|value| value.as_array()) {
                for message in messages {
                    if let Some(parts) = message.get("content").and_then(|value| value.as_array()) {
                        for part in parts {
                            if let Some(audio) = part.get("input_audio") {
                                assert_eq!(audio["format"], "wav");
                                frames.push(wav_frames(audio["data"].as_str().expect("WAV data")));
                            }
                        }
                    }
                }
            }
            if let Some(audios) = payload.get("audios").and_then(|value| value.as_array()) {
                for audio in audios {
                    let (format, encoded) = audio
                        .as_str()
                        .expect("audio wire string")
                        .split_once(',')
                        .expect("format,base64 audio");
                    assert_eq!(format, "wav");
                    frames.push(wav_frames(encoded));
                }
            }
        }
    }
    frames
}

#[tokio::test]
async fn test_zero_mean_positive_media_batches_match_text_only_inputs() {
    let h = AIPerfHarness::new().await;
    let mut saved_payloads = Vec::new();
    for media_flags in [
        "",
        "--image-width-mean 0 --image-height-mean 8 --image-batch-size 2 \
         --audio-length-mean 0 --audio-batch-size 2",
    ] {
        let r = h.run(&format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --request-count 1 --concurrency 1 --random-seed 17 \
             --synthetic-input-tokens-mean 12 {media_flags} --workers-max 1 --ui simple",
            h.mock.url
        ));
        assert!(r.success(), "run failed: {}", r.stderr);
        assert_eq!(r.artifacts.request_count() as u32, 1);
        let inputs = r.artifacts.inputs();
        assert!(!has_input_images(&inputs));
        assert!(!has_input_audio(&inputs));
        let payloads = inputs["data"][0]["payloads"]
            .as_array()
            .expect("saved raw request bodies")
            .clone();
        assert!(!payloads.is_empty());
        saved_payloads.push(payloads);
    }
    assert_eq!(saved_payloads[0], saved_payloads[1]);
}

#[tokio::test]
async fn test_zero_batch_media_preserves_chat_content_and_exact_artifact_bodies() {
    #[derive(serde::Deserialize)]
    struct Inputs {
        data: Vec<InputSession>,
    }
    #[derive(serde::Deserialize)]
    struct InputSession {
        payloads: Vec<Box<serde_json::value::RawValue>>,
    }
    #[derive(serde::Deserialize)]
    struct RawRecordMetadata {
        phase_name: String,
    }
    #[derive(serde::Deserialize)]
    struct RawRecord {
        metadata: RawRecordMetadata,
        payload: Box<serde_json::value::RawValue>,
    }

    let h = AIPerfHarness::new().await;
    for (name, text_tokens, flags, expects_parts) in [
        ("text", 12, "", false),
        (
            "image-only",
            0,
            "--image-width-mean 4 --image-height-mean 3 --image-batch-size 0",
            false,
        ),
        (
            "image-text",
            12,
            "--image-width-mean 4 --image-height-mean 3 --image-batch-size 0",
            true,
        ),
        (
            "audio-only",
            0,
            "--audio-length-mean 0.02 --audio-batch-size 0",
            false,
        ),
        (
            "audio-text",
            12,
            "--audio-length-mean 0.02 --audio-batch-size 0",
            true,
        ),
        (
            "video-only",
            0,
            "--video-width 640 --video-height 480 --video-batch-size 0",
            false,
        ),
        (
            "video-text",
            12,
            "--video-width 640 --video-height 480 --video-batch-size 0",
            true,
        ),
        ("video-unset", 12, "--video-batch-size 2", false),
    ] {
        let result = h.run_in(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --request-count 1 --concurrency 1 --random-seed 17 \
             --synthetic-input-tokens-mean {text_tokens} {flags} \
             --warmup-request-count 1 --workers-max 1 --export-level raw --ui none",
                h.mock.url
            ),
            name,
        );
        assert!(result.success(), "{name}: {}", result.stderr);
        let path = result
            .artifacts
            .find_file("**/inputs.json")
            .expect("inputs.json");
        let inputs: Inputs = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(inputs.data.len(), 1, "{name}");
        assert_eq!(inputs.data[0].payloads.len(), 1, "{name}");
        let record_path = result
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .expect("raw records");
        let records = std::fs::read_to_string(record_path).unwrap();
        let records: Vec<RawRecord> = records
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(records.len(), 2, "{name}: warmup and profiling records");
        let mut phases = records
            .iter()
            .map(|record| record.metadata.phase_name.as_str())
            .collect::<Vec<_>>();
        phases.sort_unstable();
        assert_eq!(phases, ["profiling", "warmup"], "{name}: record phases");
        for record in &records {
            // inputs.json intentionally pretty-prints its embedded JSON body;
            // preserve exact sent bytes across phases and compare cached content.
            let cached: serde_json::Value =
                serde_json::from_str(inputs.data[0].payloads[0].get()).unwrap();
            let sent: serde_json::Value = serde_json::from_str(record.payload.get()).unwrap();
            assert_eq!(
                cached, sent,
                "{name}: cached and dispatched JSON content differ"
            );
            assert_eq!(
                records[0].payload.get(),
                record.payload.get(),
                "{name}: sent warmup/profiling request bytes differ"
            );
        }
        let payload: serde_json::Value = serde_json::from_str(records[0].payload.get()).unwrap();
        let content = &payload["messages"][0]["content"];
        if expects_parts {
            let parts = content
                .as_array()
                .unwrap_or_else(|| panic!("{name}: expected text parts, got {content}"));
            assert_eq!(parts.len(), 1, "{name}");
            assert_eq!(parts[0]["type"], "text", "{name}");
        } else if text_tokens == 0 {
            assert_eq!(content, "", "{name}: empty-only content must not be []");
        } else {
            assert!(
                content.is_string(),
                "{name}: expected bare text, got {content}"
            );
        }
    }
}

#[tokio::test]
async fn test_image_formats_jpeg() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type chat \
         --request-count 2 \
         --concurrency 2 \
         --image-width-mean 128 \
         --image-height-mean 128 \
         --image-format jpeg \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 2);
    assert!(has_input_images(&r.artifacts.inputs()));
}

#[tokio::test]
async fn test_image_formats_png() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type chat \
         --request-count 2 \
         --concurrency 2 \
         --image-width-mean 128 \
         --image-height-mean 128 \
         --image-format png \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 2);
    assert!(has_input_images(&r.artifacts.inputs()));
}

#[tokio::test]
#[ignore = "requires ffmpeg on PATH for MP3 encoding; no CI lane provisions it, run explicitly with --ignored"]
async fn test_audio_formats_mp3() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type chat \
         --request-count 2 \
         --concurrency 2 \
         --audio-length-mean 0.1 \
         --audio-format mp3 \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 2);
    assert!(has_input_audio(&r.artifacts.inputs()));
}

#[tokio::test]
async fn test_audio_formats_wav() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type chat \
         --request-count 2 \
         --concurrency 2 \
         --audio-length-mean 0.1 \
         --audio-format wav \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 2);
    assert!(has_input_audio(&r.artifacts.inputs()));
}

#[tokio::test]
async fn test_audio_wav_rejects_below_floor_draws() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} \
             --url {} \
             --endpoint-type chat \
             --request-count 1 \
             --concurrency 1 \
             --random-seed 3 \
             --audio-length-mean 0.02 \
             --audio-length-stddev 0.02 \
             --audio-format wav \
             --audio-sample-rates 48 \
             --audio-depths 16 \
             --audio-batch-size 1 \
             --workers-max 1 \
             --ui simple",
            h.mock.url
        ),
        &[("AIPERF_RNG_BACKEND", "python")],
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 1);
    let frames = audio_wav_frames(&r.artifacts.inputs());
    assert_eq!(frames, [1_309], "old 10 ms clamp would yield 480 frames");
}

/// The WAV `(sample_rate_hz, frame_count)` of one encoded clip, without pinning
/// the rate so the default 16 kHz path can be checked too.
fn wav_shape(encoded: &str) -> (u32, usize) {
    let wav = STANDARD.decode(encoded).expect("valid base64 audio");
    assert!(wav.len() >= 44 && wav.starts_with(b"RIFF") && &wav[8..16] == b"WAVEfmt ");
    assert_eq!(&wav[36..40], b"data");
    let rate = u32::from_le_bytes(wav[24..28].try_into().unwrap());
    let data_len = u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize;
    (rate, data_len / 2)
}

fn audio_wav_shapes(inputs: &serde_json::Value) -> Vec<(u32, usize)> {
    let mut shapes = Vec::new();
    for session in inputs["data"].as_array().expect("input sessions") {
        for payload in session["payloads"].as_array().expect("saved payloads") {
            if let Some(messages) = payload.get("messages").and_then(|value| value.as_array()) {
                for message in messages {
                    if let Some(parts) = message.get("content").and_then(|value| value.as_array()) {
                        for part in parts {
                            if let Some(audio) = part.get("input_audio") {
                                shapes.push(wav_shape(audio["data"].as_str().expect("WAV data")));
                            }
                        }
                    }
                }
            }
            if let Some(audios) = payload.get("audios").and_then(|value| value.as_array()) {
                for audio in audios {
                    let (_, encoded) = audio
                        .as_str()
                        .expect("audio wire string")
                        .split_once(',')
                        .expect("format,base64 audio");
                    shapes.push(wav_shape(encoded));
                }
            }
        }
    }
    shapes
}

/// The PNG `(width, height)` from the IHDR chunk of one encoded image.
fn png_dimensions(encoded: &str) -> (u32, u32) {
    let png = STANDARD.decode(encoded).expect("valid base64 image");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "PNG signature");
    assert!(png.len() >= 24, "PNG too short for an IHDR chunk");
    (
        u32::from_be_bytes(png[16..20].try_into().unwrap()),
        u32::from_be_bytes(png[20..24].try_into().unwrap()),
    )
}

fn append_image_encoded_payloads<'a>(
    payload: &'a serde_json::Value,
    encoded_payloads: &mut Vec<&'a str>,
) {
    if let Some(messages) = payload.get("messages").and_then(|value| value.as_array()) {
        for message in messages {
            if let Some(parts) = message.get("content").and_then(|value| value.as_array()) {
                for part in parts {
                    // The chat shape is `{"image_url": {"url": ...}}`; a
                    // bare string is accepted too so the helper does not
                    // silently collect nothing.
                    let url = match part.get("image_url") {
                        Some(serde_json::Value::String(url)) => Some(url.as_str()),
                        Some(value) => value.get("url").and_then(|url| url.as_str()),
                        None => None,
                    };
                    if let Some(url) = url {
                        let (_, encoded) = url.split_once(',').expect("data-url,base64 image");
                        encoded_payloads.push(encoded);
                    }
                }
            }
        }
    }
    if let Some(images) = payload.get("images").and_then(|value| value.as_array()) {
        for image in images {
            let (_, encoded) = image
                .as_str()
                .expect("image wire string")
                .split_once(',')
                .expect("data-url,base64 image");
            encoded_payloads.push(encoded);
        }
    }
}

fn image_encoded_payloads(inputs: &serde_json::Value) -> Vec<&str> {
    let mut encoded_payloads = Vec::new();
    for session in inputs["data"].as_array().expect("input sessions") {
        for payload in session["payloads"].as_array().expect("saved payloads") {
            append_image_encoded_payloads(payload, &mut encoded_payloads);
        }
    }
    encoded_payloads
}

fn raw_image_encoded_payloads(records: &[serde_json::Value]) -> Vec<&str> {
    let mut encoded_payloads = Vec::new();
    for record in records {
        assert_eq!(record["status"], 200, "raw request failed: {record}");
        append_image_encoded_payloads(&record["payload"], &mut encoded_payloads);
    }
    encoded_payloads
}

fn image_png_dimensions(inputs: &serde_json::Value) -> Vec<(u32, u32)> {
    image_encoded_payloads(inputs)
        .into_iter()
        .map(png_dimensions)
        .collect()
}

/// `--audio-batch-size` alone must keep the audio modality in the
/// request at the documented 10 s default length: an unauthored audio length
/// defaults to 10 s. A zero-second default
/// length in the media subtable would make the engine's `_include_audio` gate
/// force `batch_size` to 0, and the run would silently send text-only
/// requests.
#[tokio::test]
async fn test_audio_batch_size_alone_keeps_the_default_ten_second_length() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type chat \
         --request-count 1 \
         --concurrency 1 \
         --audio-batch-size 1 \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 1);
    let inputs = r.artifacts.inputs();
    assert!(
        has_input_audio(&inputs),
        "audio modality was silently dropped"
    );
    let shapes = audio_wav_shapes(&inputs);
    assert!(!shapes.is_empty(), "no audio clip in the saved payloads");
    for (rate, frames) in shapes {
        assert_eq!(
            frames,
            rate as usize * 10,
            "expected the 10 s default length at {rate} Hz"
        );
    }
}

/// `--image-batch-size` alone must keep the image modality in the
/// request at the documented 512x512 default dimensions. `--image-format png`
/// is passed explicitly so the PNG-signature assertion is isolated from the
/// format default: the oracle's `ImageConfig.format` default is JPEG,
/// so this test would otherwise break when the native
/// default is corrected.
#[tokio::test]
async fn test_image_batch_size_alone_keeps_the_default_512_pixel_dimensions() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type chat \
         --request-count 1 \
         --concurrency 1 \
         --image-batch-size 1 \
         --image-format png \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 1);
    let inputs = r.artifacts.inputs();
    assert!(
        has_input_images(&inputs),
        "image modality was silently dropped"
    );
    let dimensions = image_png_dimensions(&inputs);
    assert!(!dimensions.is_empty(), "no image in the saved payloads");
    for (width, height) in dimensions {
        assert_eq!((width, height), (512, 512), "default image dimensions");
    }
}

/// A Config-v2 synthetic dataset that authors no `prompts` block is
/// legal in the oracle (`SyntheticDataset.prompts` defaults to `None`), whose
/// composer then disables text and still builds turns from an authored media
/// modality. The same holds for a `prompts` block without `isl`, including an
/// OSL-only block and a `sequenceDistribution`-only block: the oracle gates
/// text on `prompts.isl` alone (`dataset/composer/synthetic.py:76-78`). The
/// native decode must accept each document and lower text to the disabled
/// shape. The observable change is a real image-only request: media present,
/// no text part.
#[tokio::test]
async fn test_config_synthetic_without_prompts_sends_image_only_requests() {
    for (name, prompts_line, expected_max_tokens) in [
        ("absent prompts", "", None),
        ("OSL-only prompts", "    prompts: {osl: 8}\n", Some(8)),
        (
            "sequenceDistribution-only prompts",
            "    prompts: {sequenceDistribution: [{isl: 64, osl: 8, probability: 100}]}\n",
            Some(8),
        ),
    ] {
        let h = AIPerfHarness::new().await;
        let directory = tempfile::tempdir().expect("config directory");
        let config = directory.path().join("media-only.yaml");
        let yaml = format!(
            concat!(
                "schemaVersion: \"2.0\"\n",
                "benchmark:\n",
                "  model: {model}\n",
                "  endpoint: {{type: chat, url: {url}}}\n",
                "  dataset:\n",
                "    type: synthetic\n",
                "    entries: 1\n",
                "{prompts}",
                "    images: {{batchSize: 1, format: png, width: 4, height: 3}}\n",
                "  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n",
                "  runtime: {{workers: 1, ui: simple}}\n",
            ),
            model = DEFAULT_MODEL,
            url = h.mock.url,
            prompts = prompts_line,
        );
        std::fs::write(&config, yaml).expect("write config");

        let r = h.run(&format!("--config {}", config.display()));
        assert!(r.success(), "{name}: run failed: {}", r.stderr);
        assert_eq!(r.artifacts.request_count() as u32, 1, "{name}");
        let inputs = r.artifacts.inputs();
        assert!(
            has_input_images(&inputs),
            "{name}: the authored image modality is missing: {inputs}"
        );
        let dimensions = image_png_dimensions(&inputs);
        assert_eq!(
            dimensions,
            vec![(4, 3)],
            "{name}: the authored image dimensions must reach the request"
        );
        for session in inputs["data"].as_array().expect("input sessions") {
            for payload in session["payloads"].as_array().expect("saved payloads") {
                assert!(
                    !has_openai_text(payload),
                    "{name}: a prompts block without isl disables text generation: {payload}"
                );
                // An authored output budget survives media-only composition;
                // absent prompts must not invent one.
                if let Some(expected) = expected_max_tokens {
                    assert_eq!(
                        payload["max_completion_tokens"]
                            .as_u64()
                            .or_else(|| payload["max_tokens"].as_u64()),
                        Some(expected),
                        "{name}: {payload}"
                    );
                } else {
                    assert!(
                        payload.get("max_completion_tokens").is_none()
                            && payload.get("max_tokens").is_none(),
                        "{name}: unexpected output budget: {payload}"
                    );
                }
            }
        }
    }
}

/// An authored `batchSize: 0` is a deliberate disable. The oracle's
/// `apply_implicit_media_batch_override` skips the implicit batch of 1 when the
/// authored sub-table names a batch size, so `--image-format png` must not
/// re-enable the modality and the dispatched body must stay text-only.
#[tokio::test]
async fn test_config_authored_explicit_zero_image_batch_stays_text_only() {
    let h = AIPerfHarness::new().await;
    let directory = tempfile::tempdir().expect("config directory");
    let config = directory.path().join("explicit-zero.yaml");
    std::fs::write(
        &config,
        format!(
            concat!(
                "schemaVersion: \"2.0\"\n",
                "benchmark:\n",
                "  model: {model}\n",
                "  endpoint: {{type: chat, url: {url}}}\n",
                "  dataset:\n",
                "    type: synthetic\n",
                "    entries: 1\n",
                "    prompts: {{isl: 12}}\n",
                "    images: {{batchSize: 0, width: {{mean: 100}}, height: {{mean: 100}}}}\n",
                "  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n",
                "  runtime: {{workers: 1, ui: simple}}\n",
            ),
            model = DEFAULT_MODEL,
            url = h.mock.url,
        ),
    )
    .expect("write config");

    let r = h.run(&format!("--config {} --image-format png", config.display()));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 1);
    let inputs = r.artifacts.inputs();
    assert!(
        !has_input_images(&inputs),
        "an authored batchSize: 0 must keep the image modality disabled: {inputs}"
    );
    let payloads = inputs["data"][0]["payloads"]
        .as_array()
        .expect("saved request bodies");
    assert!(!payloads.is_empty());
    for payload in payloads {
        assert!(
            has_openai_text(payload),
            "the enabled text modality must still be dispatched: {payload}"
        );
    }
}

fn solid_image_bytes(color: [u8; 3], format: ImageFormat) -> Vec<u8> {
    let buffer = ImageBuffer::<Rgb<u8>, _>::from_pixel(4, 4, Rgb(color));
    let mut encoded = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(buffer)
        .write_to(&mut encoded, format)
        .unwrap();
    encoded.into_inner()
}

/// A file-backed single-turn MPO crosses CLI planning, dataset composition and
/// dispatch as one JPEG data-URL part containing only the primary image.
#[tokio::test]
async fn test_single_turn_mpo_raw_payload_contains_primary_frame_only() {
    let h = AIPerfHarness::new().await;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("photo.mpo");
    std::fs::write(&path, aiperf_test_support::media::two_frame_mpo()).unwrap();
    let dataset = write_jsonl(
        h.artifact_path(),
        "mpo.jsonl",
        &[serde_json::json!({"text": "describe this image", "image": path})],
    );

    let result = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --custom-dataset-type single_turn --input-file {} \
         --request-count 1 --concurrency 1 --workers-max 1 \
         --export-level raw --ui simple",
        h.mock.url,
        dataset.display()
    ));
    assert!(result.success(), "MPO run failed: {}", result.stderr);
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 1);
    assert!(
        records[0]["payload"]
            .to_string()
            .contains("data:image/jpeg;base64,"),
        "MPO must be framed as JPEG: {}",
        records[0]["payload"]
    );
    let payloads = raw_image_encoded_payloads(&records);
    assert_eq!(payloads.len(), 1, "expected one JPEG data-URL part");
    let decoded = STANDARD.decode(payloads[0]).unwrap();
    aiperf_test_support::media::assert_single_frame_primary_jpeg(&decoded);
}

fn write_signed_tiff(path: &std::path::Path, samples: &[i32]) {
    let (width, height) = (5, 5);
    assert_eq!(samples.len(), width * height);
    let mut encoded = Cursor::new(Vec::new());
    tiff::encoder::TiffEncoder::new(&mut encoded)
        .unwrap()
        .write_image::<tiff::encoder::colortype::GrayI32>(width as u32, height as u32, samples)
        .unwrap();
    std::fs::write(path, encoded.into_inner()).unwrap();
}

fn write_hidden_source_decoys(dir: &std::path::Path) {
    std::fs::write(
        dir.join(".hidden.png"),
        solid_image_bytes([1, 2, 3], ImageFormat::Png),
    )
    .unwrap();
    std::fs::write(dir.join("._x.png"), b"unreadable AppleDouble").unwrap();
}

/// Custom source directories exercise CLI lowering, implicit media activation,
/// engine construction and raw wire publication, not only the generator unit.
#[tokio::test]
async fn test_custom_image_source_directory_raw_payloads() {
    let h = AIPerfHarness::new().await;

    let png_dir = tempfile::tempdir().unwrap();
    write_signed_tiff(&png_dir.path().join("depth.tif"), &[70_000; 25]);
    write_hidden_source_decoys(png_dir.path());
    let result = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 1 --concurrency 1 --random-seed 17 \
         --synthetic-input-tokens-mean 4 --image-source {} \
         --image-source-sampling sequential-cycle --image-width-mean 10 \
         --image-height-mean 10 --image-format png --export-level raw \
         --workers-max 1 --ui simple",
        h.mock.url,
        png_dir.path().display()
    ));
    assert!(result.success(), "TIFF PNG run failed: {}", result.stderr);
    assert_eq!(result.artifacts.request_count() as u32, 1);
    let records = result.artifacts.raw_records();
    let payloads = raw_image_encoded_payloads(&records);
    assert_eq!(payloads.len(), 1, "expected one raw PNG payload");
    let decoded = image::load_from_memory_with_format(
        &STANDARD.decode(payloads[0]).unwrap(),
        ImageFormat::Png,
    )
    .unwrap();
    assert_eq!((decoded.width(), decoded.height()), (10, 10));
    assert_eq!(decoded.color(), image::ColorType::L16);
    assert!(
        decoded
            .to_luma16()
            .pixels()
            .all(|pixel| pixel.0[0] == 65_535)
    );

    let jpeg_dir = tempfile::tempdir().unwrap();
    let mut samples = Vec::new();
    for _ in 0..5 {
        samples.extend_from_slice(&[-5, 0, 40_000, 65_535, 70_000]);
    }
    write_signed_tiff(&jpeg_dir.path().join("mixed.tif"), &samples);
    write_hidden_source_decoys(jpeg_dir.path());
    let result = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 1 --concurrency 1 --random-seed 17 \
         --synthetic-input-tokens-mean 4 --image-source {} \
         --image-source-sampling sequential-cycle --image-width-mean 5 \
         --image-height-mean 5 --image-format jpeg --export-level raw \
         --workers-max 1 --ui simple",
        h.mock.url,
        jpeg_dir.path().display()
    ));
    assert!(result.success(), "TIFF JPEG run failed: {}", result.stderr);
    assert_eq!(result.artifacts.request_count() as u32, 1);
    let records = result.artifacts.raw_records();
    let payloads = raw_image_encoded_payloads(&records);
    assert_eq!(payloads.len(), 1, "expected one raw JPEG payload");
    let decoded = image::load_from_memory_with_format(
        &STANDARD.decode(payloads[0]).unwrap(),
        ImageFormat::Jpeg,
    )
    .unwrap()
    .to_rgb8();
    for (x, expected) in [0, 0, 255, 255, 255].into_iter().enumerate() {
        let pixel = decoded.get_pixel(x as u32, 2).0;
        assert!(
            pixel
                .into_iter()
                .all(|channel| (i16::from(channel) - expected).abs() <= 16),
            "JPEG column {x} must use direct mode-I RGB saturation, got {pixel:?}"
        );
    }

    let jpe_dir = tempfile::tempdir().unwrap();
    std::fs::write(jpe_dir.path().join("0broken.png"), b"not an image").unwrap();
    std::fs::write(
        jpe_dir.path().join("photo.jpe"),
        solid_image_bytes([255, 0, 0], ImageFormat::Jpeg),
    )
    .unwrap();
    std::fs::write(
        jpe_dir.path().join("PHOTO.JPE"),
        solid_image_bytes([0, 255, 0], ImageFormat::Jpeg),
    )
    .unwrap();
    write_hidden_source_decoys(jpe_dir.path());
    let result = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 2 --concurrency 1 --random-seed 17 \
         --synthetic-input-tokens-mean 4 --image-source {} \
         --image-source-sampling sequential-cycle --image-width-mean 4 \
         --image-height-mean 4 --image-format png --export-level raw \
         --workers-max 1 --ui simple",
        h.mock.url,
        jpe_dir.path().display()
    ));
    assert!(result.success(), "JPE run failed: {}", result.stderr);
    assert_eq!(result.artifacts.request_count() as u32, 2);
    let records = result.artifacts.raw_records();
    let payloads = raw_image_encoded_payloads(&records);
    assert_eq!(payloads.len(), 2, "both visible JPE aliases must publish");
    for (encoded, expected) in payloads.into_iter().zip([[0_u8, 255, 0], [255, 0, 0]]) {
        let decoded = image::load_from_memory_with_format(
            &STANDARD.decode(encoded).unwrap(),
            ImageFormat::Png,
        )
        .unwrap()
        .to_rgb8();
        assert_eq!((decoded.width(), decoded.height()), (4, 4));
        let pixel = decoded.get_pixel(1, 1).0;
        assert!(
            (0..3).all(|channel| {
                (i16::from(pixel[channel]) - i16::from(expected[channel])).abs() <= 24
            }),
            "unexpected JPE source pixel {pixel:?}, expected approximately {expected:?}"
        );
    }
}
