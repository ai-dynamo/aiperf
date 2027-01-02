// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

/// Two inline-image data URIs, mirroring the shapes the oracle fixture drives
/// through the endpoint (`img-a` / `img-a1`+`img-a2` contents become one
/// `image_url` input item each).
const IMAGE_A: &str = "data:image/png;base64,iVBORw0KGgo=";
const IMAGE_B: &str = "data:image/png;base64,iVBORw0KGgoA";

#[tokio::test]
async fn test_basic_image_retrieval() {
    let h = AIPerfHarness::new().await;
    let r = h.run_without_tokenizer(&format!(
        "--model nvidia/page-elements-v2 \
         --url {} \
         --endpoint-type image_retrieval \
         --endpoint /v1/image/infer \
         --image-width-mean 64 \
         --image-height-mean 64 \
         --request-count 10 \
         --concurrency 2 \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));

    assert!(
        r.success(),
        "image retrieval run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count() as u32, 10);

    let json = r.artifacts.json();
    assert!(json["time_to_first_token"].is_null());
    assert!(!json["request_latency"].is_null());
    assert!(!json["request_throughput"].is_null());
    assert!(!json["image_throughput"].is_null());
    assert!(!json["image_latency"].is_null());
}

#[tokio::test]
async fn yaml_random_pool_honors_cli_image_batch_size() {
    let h = AIPerfHarness::new().await;
    let pool = write_jsonl(
        h.artifact_path(),
        "image_pool.jsonl",
        &[
            serde_json::json!({"image": "data:image/png;base64,iVBORw0KGgo="}),
            serde_json::json!({"image": "data:image/png;base64,iVBORw0KGgoA"}),
        ],
    );
    let config = h.artifact_path().join("image_retrieval_random_pool.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
            \x20 model: mock-model\n\
            \x20 endpoint: {{type: image_retrieval, url: {}}}\n\
            \x20 dataset: {{type: file, path: {}, format: random_pool}}\n\
            \x20 phases: {{type: concurrency, requests: 2, concurrency: 1}}\n\
            \x20 gpuTelemetry: {{enabled: false}}\n\
            \x20 serverMetrics: {{enabled: false}}\n\
            \x20 runtime: {{ui: none}}\n",
            h.mock.url,
            pool.display(),
        ),
    )
    .expect("write random-pool config");

    let r = h.run_without_tokenizer(&format!(
        "--config {} --image-batch-size 2",
        config.display()
    ));
    assert!(
        r.success(),
        "image retrieval run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count() as u32, 2);
    assert_eq!(
        r.artifacts.json()["total_num_images"]["avg"],
        serde_json::json!(4.0),
        "two requests must each submit the CLI-selected two-image random-pool batch"
    );
}

/// Validates the aggregate and sweep-line image-sample throughput metrics with
/// exact timing/calculation checks against the run's own reported scalars.
#[tokio::test]
async fn test_image_samples_per_second_exact() {
    let h = AIPerfHarness::new().await;
    let r = h.run_without_tokenizer(&format!(
        "--model nvidia/page-elements-v2 \
         --url {} \
         --endpoint-type image_retrieval \
         --endpoint /v1/image/infer \
         --image-width-mean 64 \
         --image-height-mean 64 \
         --request-count 20 \
         --concurrency 4 \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));

    assert!(
        r.success(),
        "image retrieval run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let request_count = r.artifacts.request_count();
    assert_eq!(request_count as u32, 20);

    let json = r.artifacts.json();

    // Per-record image count (averaged over requests) and the aggregate sum.
    let num_images_avg = json["num_images"]["avg"]
        .as_f64()
        .expect("num_images avg present");
    assert!(
        num_images_avg >= 1.0,
        "each request submits >=1 image sample"
    );
    let total_num_images = json["total_num_images"]["avg"]
        .as_f64()
        .expect("total_num_images present");

    // Sum == per-request average * request count, exactly (all integer counts).
    let expected_total = num_images_avg * request_count;
    assert!(
        (total_num_images - expected_total).abs() < 1e-9,
        "total_num_images {total_num_images} != num_images_avg {num_images_avg} * requests {request_count}",
    );
    // Every image count is a whole number, so the sum must be integral.
    assert_eq!(
        total_num_images,
        total_num_images.round(),
        "total_num_images must be an integer sample count",
    );

    // Aggregate rate == total samples / benchmark duration (seconds), exactly.
    let benchmark_duration = json["benchmark_duration"]["avg"]
        .as_f64()
        .expect("benchmark_duration present");
    assert!(benchmark_duration > 0.0);
    let samples_per_second = json["image_samples_per_second"]["avg"]
        .as_f64()
        .expect("image_samples_per_second present");
    let expected_rate = total_num_images / benchmark_duration;
    assert!(
        (samples_per_second - expected_rate).abs() / expected_rate < 1e-9,
        "image_samples_per_second {samples_per_second} != total {total_num_images} / duration {benchmark_duration} = {expected_rate}",
    );

    // Effective sweeps use lifecycle-padded
    // observation windows; the aggregate above uses the content span. Their
    // averages have no cross-denominator ordering contract.
    let effective = json["effective_image_samples_per_second"]["avg"]
        .as_f64()
        .expect("effective_image_samples_per_second present");
    assert!(
        effective > 0.0,
        "effective_image_samples_per_second must be positive, got {effective}",
    );

    // The active-masked sweep-line sibling is present and at least as high as the
    // effective rate: it averages the sample rate only over intervals where image
    // requests are in flight, so it can only exceed the whole-window average.
    let active = json["active_image_samples_per_second"]["avg"]
        .as_f64()
        .expect("active_image_samples_per_second present");
    assert!(
        active + 1e-6 >= effective,
        "active rate {active} should be >= effective rate {effective}",
    );

    // Per-user sweep-line sibling: sample throughput divided by overall request
    // concurrency (images span the whole request lifetime, so it is not a phase
    // concurrency). It is present, positive, and cannot exceed the
    // aggregate effective rate (dividing by concurrency >= 1 only lowers it).
    let per_user = json["effective_image_samples_per_second_per_user"]["avg"]
        .as_f64()
        .expect("effective_image_samples_per_second_per_user present");
    assert!(
        per_user > 0.0,
        "per-user sample rate must be positive, got {per_user}",
    );
    assert!(
        per_user <= effective + 1e-6,
        "per-user rate {per_user} should be <= aggregate effective rate {effective}",
    );
}

/// Wire-shape leg of the executed comparison: the native binary's
/// dispatched image-retrieval bodies, read back from the raw export, must
/// carry the oracle-captured payload shape — `{"input": [{"type":
/// "image_url", "url": ...}]}` with one item per image content and no other
/// keys.
/// Exact value equality against the oracle capture is pinned at the endpoint
/// seam by the core crate's `nim_image_retrieval` endpoint test; this
/// run proves the shape survives dataset load, scheduling, and transport
/// dispatch to the mock server unchanged.
#[tokio::test]
async fn wire_payloads_match_the_oracle_captured_shapes() {
    let h = AIPerfHarness::new().await;
    let pool = write_jsonl(
        h.artifact_path(),
        "image_wire.jsonl",
        &[
            serde_json::json!({"image": IMAGE_A}),
            serde_json::json!({"images": [IMAGE_A, IMAGE_B]}),
        ],
    );
    let r = h.run_without_tokenizer(&format!(
        "--model mock-model --url {} --endpoint-type image_retrieval \
         --endpoint /v1/image/infer --custom-dataset-type single_turn \
         --input-file {} --request-count 2 --concurrency 1 --workers-max 1 \
         --export-level raw --ui none",
        h.mock.url,
        pool.display(),
    ));
    assert!(
        r.success(),
        "image retrieval run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let mut records = r.artifacts.raw_records();
    assert_eq!(records.len(), 2, "one raw record per dispatched request");
    records.sort_by_key(|row| row["metadata"]["global_dispatch_index"].as_u64().unwrap());
    assert_eq!(
        records[0]["payload"],
        serde_json::json!({"input": [{"type": "image_url", "url": IMAGE_A}]}),
        "single-image payload must carry exactly the oracle-captured shape",
    );
    assert_eq!(
        records[1]["payload"],
        serde_json::json!({"input": [
            {"type": "image_url", "url": IMAGE_A},
            {"type": "image_url", "url": IMAGE_B},
        ]}),
        "multi-image payload flattens every content, in order",
    );
}

/// Merge-order leg of the executed comparison: endpoint `extra`
/// applies first and the turn's `extra_body` wins on conflict — on the wire,
/// not just at the endpoint seam (fixture case `extra_merge_order`).
#[tokio::test]
async fn endpoint_extra_merges_before_turn_extra_body_on_the_wire() {
    let h = AIPerfHarness::new().await;
    let pool = write_jsonl(
        h.artifact_path(),
        "image_extra.jsonl",
        &[serde_json::json!({"image": IMAGE_A, "extra": {"shared": "turn", "b": 2}})],
    );
    let r = h.run_without_tokenizer(&format!(
        "--model mock-model --url {} --endpoint-type image_retrieval \
         --endpoint /v1/image/infer --custom-dataset-type single_turn \
         --input-file {} --request-count 1 --concurrency 1 --workers-max 1 \
         --extra-inputs '{{\"shared\":\"endpoint\",\"a\":1}}' \
         --export-level raw --ui none",
        h.mock.url,
        pool.display(),
    ));
    assert!(
        r.success(),
        "image retrieval run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 1);
    assert_eq!(
        records[0]["payload"],
        serde_json::json!({
            "input": [{"type": "image_url", "url": IMAGE_A}],
            "a": 1,
            "b": 2,
            "shared": "turn",
        }),
        "endpoint extra merges first; the turn extra_body wins the shared key",
    );
}

/// Cancellation leg of the executed comparison: SIGINT mid-run stops
/// admission, drains in-flight image-retrieval requests, and writes cancelled
/// partial results whose exported records are all completed requests — the
/// same product contract `test_ctrl_c_cancellation.rs` pins for chat. The
/// executed oracle comparison measured the pinned oracle converging on the
/// partial-record semantics; the exit code now matches too: a clean
/// single-run partial export exits 0.
#[cfg(unix)]
#[tokio::test]
async fn ctrl_c_cancels_image_retrieval_run() {
    use crate::e2e::test_ctrl_c_cancellation::{
        Shutdown, run_with_shutdown_gate_when_without_tokenizer,
    };
    use std::time::Duration;

    let h = AIPerfHarness::new().await;
    let completed = h
        .mock
        .state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_TOTAL
        .with_label_values(&["/v1/image/infer", "POST", "200"]);
    let completed_before_spawn = completed.get();
    let r = run_with_shutdown_gate_when_without_tokenizer(
        &h,
        &format!(
            "--model mock-model --url {} --endpoint-type image_retrieval \
             --endpoint /v1/image/infer --image-width-mean 64 \
             --image-height-mean 64 --benchmark-duration 30 --concurrency 2 \
             --workers-max 1 --export-level raw --ui none",
            h.mock.url
        ),
        Duration::from_millis(50),
        1,
        0,
        false,
        Shutdown::Interrupt,
        false,
        None,
        &[],
        // Gate the signal on completed mock requests, not a log poll that
        // could miss the last response.
        || completed.get() - completed_before_spawn >= 2,
    );
    assert_eq!(
        r.exit_code, 0,
        "stdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    assert!(
        r.artifacts.was_cancelled(),
        "report:\n{}",
        r.artifacts.json()
    );
    let records = r.artifacts.jsonl();
    assert!(!records.is_empty(), "no completed records before SIGINT");
    for record in &records {
        assert!(
            record.get("error").is_none_or(serde_json::Value::is_null),
            "an abandoned request left a record: {record}"
        );
    }
    let report = r.artifacts.json();
    assert_eq!(
        report["request_count"]["avg"].as_f64(),
        Some(records.len() as f64),
        "{report}"
    );
    assert!(
        report["error_request_count"].is_null(),
        "abandoned requests counted as errors: {report}"
    );
}
