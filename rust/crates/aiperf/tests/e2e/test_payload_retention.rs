// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product-level proof that the oracle's `AIPERF_RECORD_STRIP_PAYLOAD_BYTES`
//! tri-state override has no native referent.
//!
//! The oracle is the Python AIPerf checkout, not this repository; the line
//! numbers below are pinned at revision `ea6756d1`
//! (`ea6756d17143497478de1490844f06a883451f1d`). It keeps a canonical
//! `payload_bytes` copy on the slim record context after dispatch and decides
//! whether to drop it (`src/aiperf/records/payload_retention.py:139
//! resolve_strip_record_payload_bytes`). The decision exists because three
//! record-pipeline consumers read that copy: client-side ISL, media counts from
//! request bodies, and raw payload export.
//!
//! The native port keeps no copy *on the record*. `RequestRecord`
//! (`aiperf_core::model::exchange::measure::record`) has no payload
//! field at all, and each consumer reads the exact sent wire body at the
//! dispatch seam instead. The full request body is still held for the life of
//! each in-flight request — the chat/completions dispatch keeps it for the
//! speculative-decoding request-n guard, and any dispatch keeps it while the
//! image count is unknown until the response is parsed — so what native lacks
//! is a copy after the record is built, not all per-request payload memory:
//!
//!   * client ISL decodes the sent body once after the response
//!     (`aiperf_core::request_execution::token_accounting`);
//!   * media counts decode the same body when composition did not establish the
//!     count (the engine's HTTP sink `endpoint_dispatch`,
//!     `if !image_count_known`);
//!   * raw export is the only retained copy of the request body, and it is
//!     taken only when the raw artifact is selected
//!     (the same `endpoint_dispatch`, pinned by
//!     `request_payload_is_taken_only_when_an_artifact_consumes_it` and by
//!     `test_http_raw_capture`).
//!
//! So there is nothing for a strip decision to drop. The oracle's own note at
//! `payload_retention.py:120-123` says media embedded in
//! *custom dataset* payloads is not detected by its auto-detection and that
//! such a run "must retain payload bytes explicitly via
//! ``AIPERF_RECORD_STRIP_PAYLOAD_BYTES=false``"; natively that escape hatch is
//! unnecessary, because the media consumer reads the dispatched request rather
//! than a retained record copy.
//!
//! The one oracle behaviour with no native counterpart is the `true` arm, which
//! deliberately trades consumers away for memory: `payload_retention.py:145-147`
//! says an explicit `True` "forces stripping (accepting the loss of client-side
//! tokenization, media counting, and raw export)". Native cannot make that trade
//! because it retains no copy on the record after dispatch, so those consumers
//! stay available. That difference is accepted rather than reproduced.
//!
//! This test pins that exact oracle escape-hatch configuration against the
//! native binary: a **custom JSONL dataset** carrying images,
//! `--use-server-token-count` (no client-ISL consumer), and the **default**
//! export level (no raw consumer). The image count must still be reported, and
//! no raw artifact may exist, because nothing retained a record payload copy.

use crate::common;
use common::*;

use serde_json::json;

/// One conversation whose only turn carries a text prompt plus two images, so
/// the media consumer is the only payload consumer active for the run.
fn image_conversation() -> serde_json::Value {
    json!({
        "text": "describe these pictures",
        "images": [
            "https://example.invalid/first.png",
            "https://example.invalid/second.png",
        ],
        "output_length": 4,
    })
}

/// Per-record `num_images` values, treating an absent metric as "no image count
/// recorded" (the runtime drops a zero count rather than emitting it).
fn record_image_counts(records: &[serde_json::Value]) -> Vec<Option<f64>> {
    records
        .iter()
        .map(|record| record["metrics"]["num_images"]["value"].as_f64())
        .collect()
}

#[tokio::test]
async fn custom_dataset_media_is_counted_without_a_retained_record_payload() {
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "custom_media.jsonl",
        &[image_conversation()],
    )
    .display()
    .to_string();

    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file \"{input}\" --custom-dataset-type single_turn \
             --num-conversations 1 --concurrency 1 --workers-max 1 --random-seed 42 \
             --output-tokens-mean 4 --use-server-token-count --tokenizer builtin \
             --ui simple",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "custom-dataset media run failed: {}", r.stderr);

    // The media consumer answered even though the other two payload consumers
    // were inert for this run. The chat endpoint deliberately does not override
    // `prepared_image_count`, so composition cannot establish the count and the
    // post-response re-parse of the sent wire body is the producer this run
    // exercises. The assertions below prove the count and the absent raw
    // artifact; they do not prove the re-parse itself ran, so a change that
    // established the count during composition would keep them green.
    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 1, "one conversation, one request");
    assert_eq!(
        record_image_counts(&records),
        vec![Some(2.0)],
        "the exact image count must survive without a retained record payload copy"
    );
    assert_eq!(
        r.artifacts.json()["num_images"]["avg"].as_f64(),
        Some(2.0),
        "the whole-run num_images summary must carry the same count"
    );

    // Nothing retained the request body: the raw artifact is the only writer of
    // a dispatched payload, and it was not selected.
    assert!(
        r.artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none(),
        "the default export level must not retain a raw request payload"
    );
}
