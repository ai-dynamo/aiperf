// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

/// Unlike text generation endpoints, image generation does not produce
/// token-streaming metrics because the image is returned as one response.
#[tokio::test]
async fn test_image_generation_produces_no_streaming_metrics() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model black-forest-labs/FLUX.1-dev \
         --url {} \
         --endpoint-type image_generation \
         --tokenizer builtin --random-seed 42 \
         --no-server-metrics --no-gpu-telemetry \
         --synthetic-input-tokens-mean 150 \
         --synthetic-input-tokens-stddev 0 \
         --request-count 10 \
         --concurrency 2 \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success());
    assert_eq!(r.artifacts.request_count() as u32, 10);

    let json = r.artifacts.json();

    assert!(json["time_to_first_token"].is_null());
    assert!(json["inter_token_latency"].is_null());
    assert!(json["time_to_second_token"].is_null());

    for tag in [
        "output_sequence_length",
        "effective_decode_throughput",
        "active_decode_throughput",
        "num_images",
        "total_num_images",
        "image_samples_per_second",
        "effective_image_samples_per_second",
        "active_image_samples_per_second",
        "goodput",
    ] {
        assert!(
            json[tag].is_null(),
            "inapplicable generated-image metric {tag}: {json}"
        );
    }
    assert!(
        !json["input_sequence_length"].is_null(),
        "sent image-generation prompt remains tokenized"
    );
    let console =
        std::fs::read_to_string(r.artifacts.dir.join("profile_export_console.txt")).unwrap();
    assert!(!console.contains("Effective Decode Throughput"));
    assert!(!console.contains("Image Samples"));
    assert!(!json["request_latency"].is_null());
    assert!(!json["request_throughput"].is_null());
}

/// Runs two non-streaming image-generation requests against a fixed HTTP 200
/// body and returns the raw exported records with the run's success flag.
async fn run_fixed_generation_body(body: serde_json::Value) -> (bool, Vec<serde_json::Value>) {
    let server = FixedJsonServer::start("/v1/images/generations", body);
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model mock-model --url {} --endpoint-type image_generation \
         --tokenizer builtin --random-seed 42 \
         --no-server-metrics --no-gpu-telemetry \
         --synthetic-input-tokens-mean 8 --synthetic-input-tokens-stddev 0 \
         --request-count 2 --concurrency 1 --workers-max 1 \
         --export-level raw --ui simple",
        server.url
    ));
    (r.success(), r.artifacts.raw_records())
}

/// Generation validation fails closed: each rejected HTTP 200 shape becomes an
/// exported request error with the wire body retained, not a zero-image
/// success.
#[tokio::test]
async fn malformed_image_generation_responses_fail_in_raw_records() {
    for (case, body, marker) in [
        (
            "non-object root",
            serde_json::json!([{"url": "https://example.invalid/root.png"}]),
            "root.png",
        ),
        (
            "error envelope",
            serde_json::json!({"error": {"message": "generation refused"}}),
            "generation refused",
        ),
        (
            "non-array data",
            serde_json::json!({"data": {"url": "https://example.invalid/data.png"}}),
            "data.png",
        ),
        (
            "item without an image",
            serde_json::json!({"data": [{"revised_prompt": "no image here"}]}),
            "no image here",
        ),
    ] {
        let (success, raw) = run_fixed_generation_body(body).await;
        assert!(!success, "{case}: a malformed generation must fail the run");
        assert_eq!(raw.len(), 2, "{case}: failed requests retain raw records");
        for record in &raw {
            assert_eq!(record["status"], 200, "{case}: {record}");
            assert_eq!(
                record["error"]["type"], "InvalidInferenceResultError",
                "{case}: an HTTP 200 malformed generation is an invalid inference result: {record}"
            );
            assert!(
                record["responses"][0]["text"]
                    .as_str()
                    .is_some_and(|text| text.contains(marker)),
                "{case}: the raw record keeps the malformed body: {record}"
            );
        }
    }
}

/// The accepted generation shapes stay successful at the same boundary: a
/// complete image item, an empty `data` array and a usage-only body.
#[tokio::test]
async fn accepted_image_generation_shapes_complete_without_request_errors() {
    for (case, body) in [
        (
            "url item",
            serde_json::json!({"data": [{"url": "https://example.invalid/ok.png"}]}),
        ),
        ("empty data", serde_json::json!({"data": []})),
        (
            "usage only",
            serde_json::json!({"usage": {"input_tokens": 8, "output_tokens": 0, "total_tokens": 8}}),
        ),
    ] {
        let (success, raw) = run_fixed_generation_body(body).await;
        assert!(
            success,
            "{case}: an accepted generation must not fail the run"
        );
        assert_eq!(raw.len(), 2, "{case}: every request is exported");
        for record in &raw {
            assert_eq!(record["status"], 200, "{case}: {record}");
            assert!(record["error"].is_null(), "{case}: {record}");
        }
    }
}
