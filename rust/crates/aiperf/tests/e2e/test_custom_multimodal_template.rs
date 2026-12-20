// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

#[tokio::test]
async fn test_custom_template_sees_present_empty_media_groups() {
    let h = AIPerfHarness::new().await;
    let template = r#"{
        "images": {{ turn.images|tojson }},
        "audios": {{ turn.audios|tojson }},
        "videos": {{ turn.videos|tojson }},
        "flat_images": {{ images|tojson }},
        "flat_audios": {{ audios|tojson }},
        "flat_videos": {{ videos|tojson }}
    }"#;
    let template_file = write_text(h.artifact_path(), "empty-media-template.json", template);
    let result = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {}/v1/custom-multimodal \
         --endpoint-type template --extra-inputs payload_template:{} \
         --synthetic-input-tokens-mean 12 \
         --image-width-mean 4 --image-height-mean 3 --image-batch-size 0 \
         --audio-length-mean 0.02 --audio-batch-size 0 \
         --video-width 640 --video-height 480 --video-batch-size 0 \
         --request-count 1 --concurrency 1 --workers-max 1 --ui none",
        h.mock.url,
        template_file.display(),
    ));
    assert!(result.success(), "run failed: {}", result.stderr);
    let inputs = result.artifacts.inputs();
    let payload = &inputs["data"][0]["payloads"][0];
    for key in ["images", "audios", "videos"] {
        assert_eq!(payload[key].as_array().map(Vec::len), Some(1), "{key}");
        assert_eq!(payload[key][0]["contents"], serde_json::json!([]), "{key}");
    }
    for key in ["flat_images", "flat_audios", "flat_videos"] {
        assert_eq!(payload[key], serde_json::json!([]), "{key}");
    }
}

#[tokio::test]
async fn test_custom_multimodal_with_images_and_audio() {
    let h = AIPerfHarness::new().await;

    let template = r#"{
    "modality_bundle": {
        "text_fragments": {{ texts|tojson }},
        "visual_assets": {
            "images": {{ images|tojson }}
        },
        "audio_streams": {{ audios|tojson }}
    },
    "inference_params": {
        "model_id": {{ model|tojson }},
        "sampling_config": {
            "max_tokens": {{ max_tokens|tojson }}
        }
    }
}"#;

    let tmp = tempfile::TempDir::new().unwrap();
    let template_file = write_text(tmp.path(), "custom_template.json", template);

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {}/v1/custom-multimodal \
         --endpoint-type template \
         --extra-inputs payload_template:{} \
         --request-count {DEFAULT_REQUEST_COUNT} \
         --concurrency {DEFAULT_CONCURRENCY} \
         --synthetic-input-tokens-mean 50 \
         --image-width-mean 64 \
         --image-height-mean 64 \
         --audio-length-mean 0.1 \
         --workers-max 1 \
         --ui simple",
        h.mock.url,
        template_file.display(),
    ));

    assert!(
        r.success(),
        "run failed: exit={}\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count() as u32, DEFAULT_REQUEST_COUNT);

    assert!(!r.artifacts.json().is_null(), "missing aiperf.json");
    assert!(
        !r.artifacts.jsonl().is_empty(),
        "missing profile_export.jsonl"
    );
    assert!(
        r.artifacts.find_file("*aiperf.csv").is_some(),
        "missing aiperf.csv"
    );
    assert!(!r.artifacts.inputs().is_null(), "missing inputs.json");
}
