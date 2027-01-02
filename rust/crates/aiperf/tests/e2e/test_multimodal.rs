// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::TiktokenTokenizer;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const REQUEST_COUNT: u32 = 10;
const CONCURRENCY: u32 = 2;
const WORKERS_MAX: u32 = 1;

fn has_openai_media(payload: &Value, content_type: &str) -> bool {
    if let Some(messages) = payload.get("messages").and_then(|m| m.as_array()) {
        for message in messages {
            if let Some(content) = message.get("content").and_then(|c| c.as_array()) {
                for item in content {
                    if item.get(content_type).is_some() {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn has_top_level_media(payload: &Value, media_attr: &str) -> bool {
    payload
        .get(media_attr)
        .and_then(|m| m.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false)
}

fn has_input_media(inputs: &Value, media_attr: &str) -> bool {
    let content_type = match media_attr {
        "images" => "image_url",
        "audios" => "input_audio",
        "videos" => "video_url",
        other => other,
    };

    let data = match inputs.get("data").and_then(|d| d.as_array()) {
        Some(d) if !d.is_empty() => d,
        _ => return false,
    };

    for session in data {
        let payloads = match session.get("payloads").and_then(|p| p.as_array()) {
            Some(p) => p,
            None => continue,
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

fn has_input_images(inputs: &Value) -> bool {
    has_input_media(inputs, "images")
}

fn has_input_audio(inputs: &Value) -> bool {
    has_input_media(inputs, "audios")
}

/// Count the `input_audio` parts in one chat payload, asserting each carries
/// `wav` format and base64 data that decodes to a RIFF/WAVE container.
fn assert_wav_audio_parts(payload: &Value) -> usize {
    let mut parts = 0;
    let Some(messages) = payload["messages"].as_array() else {
        return 0;
    };
    for message in messages {
        let Some(content) = message["content"].as_array() else {
            continue;
        };
        for part in content {
            if part["type"] != "input_audio" {
                continue;
            }
            let audio = &part["input_audio"];
            assert_eq!(audio["format"], "wav");
            let bytes = base64::engine::Engine::decode(
                &base64::engine::general_purpose::STANDARD,
                audio["data"].as_str().unwrap(),
            )
            .unwrap();
            assert!(
                bytes.len() > 44 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
                "synthetic audio payload must be a RIFF/WAVE container"
            );
            parts += 1;
        }
    }
    parts
}

#[tokio::test]
async fn test_images() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --image-width-mean 64 --image-height-mean 64 \
         --workers-max {WORKERS_MAX} --ui simple",
        h.mock.url
    ));
    assert_eq!(r.artifacts.request_count() as u32, REQUEST_COUNT);
    assert!(has_input_images(&r.artifacts.inputs()));
}

#[tokio::test]
async fn test_audio() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --audio-length-mean 0.1 \
         --workers-max {WORKERS_MAX} --export-level raw --ui simple",
        h.mock.url
    ));
    assert_eq!(r.artifacts.request_count() as u32, REQUEST_COUNT);
    let inputs = r.artifacts.inputs();
    assert!(has_input_audio(&inputs));
    // Inspect the resident projection: every request's synthetic
    // audio arrives as an input_audio part whose wav,<base64> framing was
    // split into format/data, and the data decodes to a RIFF/WAVE container.
    let mut audio_parts = 0;
    for session in inputs["data"].as_array().unwrap() {
        for payload in session["payloads"].as_array().unwrap() {
            audio_parts += assert_wav_audio_parts(payload);
        }
    }
    assert_eq!(audio_parts, REQUEST_COUNT as usize);
    // inputs.json is a projection of the resident dataset (compose_sidecars
    // `build_up_front_input_sessions`), not the dispatched bodies — inspect
    // the raw export too, so a dispatch-path regression that dropped or
    // corrupted the audio part could not pass undetected.
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), REQUEST_COUNT as usize);
    for record in &records {
        assert_eq!(
            assert_wav_audio_parts(&record["payload"]),
            1,
            "every dispatched request body must carry its synthetic audio part"
        );
    }
}

fn cache_only_conversation(session_id: &str) -> Vec<Value> {
    let part = || {
        json!({
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AA=="},
            "uuid": "shared-media",
        })
    };
    [0, 1000]
        .into_iter()
        .map(|timestamp| {
            json!({
                "session_id": session_id,
                "timestamp": timestamp,
                "messages": [
                    {"role": "user", "content": [part()]},
                    {"role": "tool", "tool_call_id": "call-0", "content": [part()]},
                ],
            })
        })
        .collect()
}

fn raw_media_uuids(record: &Value) -> Vec<String> {
    let mut uuids = Vec::new();
    for message in record["payload"]["messages"]
        .as_array()
        .into_iter()
        .flatten()
    {
        for part in message["content"].as_array().into_iter().flatten() {
            if let Some(uuid) = part["uuid"].as_str() {
                uuids.push(uuid.to_owned());
            }
        }
    }
    uuids
}

fn rid_digest(marker: &str) -> &str {
    let start = marker.find("[rid:").expect("RID marker") + "[rid:".len();
    let tail = &marker[start..];
    &tail[..tail.find(']').expect("RID terminator")]
}

fn assert_isl_matches_sent_bodies(result: &RunResult) {
    let tokenizer = TiktokenTokenizer::builtin();
    let raw = result.artifacts.raw_records();
    let processed = result.artifacts.jsonl();
    let raw_by_id = records_by_request_id(&raw, "media raw");
    let processed_by_id = records_by_request_id(&processed, "media processed");
    assert!(raw_by_id.keys().eq(processed_by_id.keys()));
    assert!(!raw_by_id.is_empty());

    for (id, raw) in &raw_by_id {
        let extracted = aiperf_core::endpoints::extract_payload(&raw["payload"]);
        let expected = tokenizer
            .count(&extracted.texts.join(" "))
            .expect("tokenize sent body")
            + extracted.pretokenised_token_count as usize;
        assert!(expected > 0);
        let actual = processed_by_id[id]["metrics"]["input_sequence_length"]["value"]
            .as_f64()
            .unwrap_or_else(|| panic!("missing client ISL for {id}: {}", processed_by_id[id]));
        assert_eq!(actual, expected as f64, "wrong client ISL for {id}: {raw}");
    }
}

#[tokio::test]
async fn cache_bust_media_uuids_scopes_suffixes_to_trajectory_and_replay() {
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "cache_bust_media_uuids.jsonl",
        &[
            cache_only_conversation("trajectory-a"),
            cache_only_conversation("trajectory-b"),
        ]
        .concat(),
    )
    .display()
    .to_string();
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {input} --custom-dataset-type mooncake_trace --no-fixed-schedule --no-end-conversation-on-truncation \
             --request-count 6 --concurrency 1 --workers-max 1 \
             --cache-bust system_suffix --cache-bust-media-uuids \
             --output-tokens-mean 2 --export-level raw --ui simple --tokenizer builtin",
            h.mock.url
        ),
        300,
    );
    assert!(
        r.success(),
        "media UUID run failed:\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 6);
    assert_isl_matches_sent_bodies(&r);
    let mut by_trajectory_digest: BTreeMap<(String, String), BTreeSet<u64>> = BTreeMap::new();
    for record in &records {
        let marker = record["cache_bust_marker"]
            .as_str()
            .expect("RID cache-bust marker must be exported")
            .to_owned();
        let digest = rid_digest(&marker).to_owned();
        let uuids = raw_media_uuids(record);
        assert_eq!(
            uuids,
            vec![
                format!("shared-media-{digest}"),
                format!("shared-media-{digest}")
            ]
        );
        let trajectory = record["metadata"]["conversation_id"]
            .as_str()
            .expect("trajectory identity must be exported")
            .to_owned();
        let turn = record["metadata"]["turn_index"]
            .as_u64()
            .expect("turn identity must be exported");
        by_trajectory_digest
            .entry((trajectory, digest))
            .or_default()
            .insert(turn);
    }
    assert_eq!(
        by_trajectory_digest.len(),
        3,
        "two initial trajectories plus one recycled play"
    );
    for ((trajectory, digest), turns) in &by_trajectory_digest {
        assert_eq!(
            turns,
            &BTreeSet::from([0, 1]),
            "{trajectory} digest {digest} must be shared by both turns"
        );
    }
    for (trajectory, plays) in [("trajectory-a", 2), ("trajectory-b", 1)] {
        assert_eq!(
            by_trajectory_digest
                .keys()
                .filter(|(id, _)| id == trajectory)
                .count(),
            plays,
            "{trajectory} must rotate its digest exactly on recycle"
        );
    }
    let trajectory_a: BTreeSet<String> = by_trajectory_digest
        .keys()
        .filter(|(id, _)| id == "trajectory-a")
        .map(|(_, digest)| digest.clone())
        .collect();
    let trajectory_b: BTreeSet<String> = by_trajectory_digest
        .keys()
        .filter(|(id, _)| id == "trajectory-b")
        .map(|(_, digest)| digest.clone())
        .collect();
    assert!(
        trajectory_a.is_disjoint(&trajectory_b),
        "different trajectories must not share a digest on the same play"
    );
}

#[tokio::test]
async fn cache_bust_leaves_media_uuids_unchanged_by_default() {
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "cache_bust_media_uuids_disabled.jsonl",
        &cache_only_conversation("trajectory-a"),
    )
    .display()
    .to_string();
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {input} --custom-dataset-type mooncake_trace --no-fixed-schedule --no-end-conversation-on-truncation \
             --request-count 2 --num-conversations 1 --concurrency 1 --workers-max 1 \
             --cache-bust system_suffix --output-tokens-mean 2 \
             --export-level raw --ui simple --tokenizer builtin",
            h.mock.url
        ),
        300,
    );
    assert!(
        r.success(),
        "media UUID control failed:\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        2,
        "default-off control must inspect both turns"
    );
    assert_isl_matches_sent_bodies(&r);
    let mut turns = BTreeSet::new();
    let mut digests = BTreeSet::new();
    for record in records {
        let marker = record["cache_bust_marker"]
            .as_str()
            .expect("default-off replay must retain its RID marker");
        let digest = rid_digest(marker);
        assert!(!digest.is_empty());
        digests.insert(digest.to_owned());
        turns.insert(
            record["metadata"]["turn_index"]
                .as_u64()
                .expect("turn identity must be exported"),
        );
        assert_eq!(
            raw_media_uuids(&record),
            vec!["shared-media", "shared-media"]
        );
    }
    assert_eq!(turns, BTreeSet::from([0, 1]));
    assert_eq!(digests.len(), 1, "both turns share one trajectory digest");
}

#[tokio::test]
async fn test_images_and_audio() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --image-width-mean 64 --image-height-mean 64 \
         --audio-length-mean 0.1 \
         --workers-max {WORKERS_MAX} --ui simple",
        h.mock.url
    ));
    assert_eq!(r.artifacts.request_count() as u32, REQUEST_COUNT);
    assert!(has_input_images(&r.artifacts.inputs()));
    assert!(has_input_audio(&r.artifacts.inputs()));
}
