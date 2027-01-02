// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The SageMaker capture load side must not build a full request tree.
//!
//! `parse_capture` reads a borrowing header out of each captured request
//! rather than decoding the whole request into a `serde_json::Value` for one
//! array check and two integers, which the composer would then decode again
//! for composition. This suite counts allocations across a multi-record
//! load and holds the load side to the header read: growing every request body
//! by the same number of messages must not grow the load's allocation count,
//! which is exactly what building (and dropping) a tree per record does.

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_workloads::dataset::loader::{DatasetLoader, DatasetSource, LoadConfig};
use aiperf_workloads::dataset::loaders::SageMakerDataCaptureDatasetLoader;
use bytes::Bytes;
use serde_json::json;

// The probe counts only the measuring thread, and the load runs on the
// current-thread runtime below, so every allocation here is on this thread.
// The counting allocator itself is the crate-root one in `tests/integration.rs`:
// a test executable may declare exactly one `#[global_allocator]`, so every
// suite in this binary shares it.

/// Records per fixture: enough that a per-record tree decode dominates the
/// one-off allocations, small enough to stay a unit-scale test.
const RECORDS: usize = 8;
/// Messages in the small fixture.
const SMALL_MESSAGES: usize = 1;
/// Messages in the large fixture.
const LARGE_MESSAGES: usize = 128;
/// Allocations the load may add when every request body grows by
/// [`LARGE_MESSAGES`] − [`SMALL_MESSAGES`] messages.
///
/// A full request-tree decode per record costs several allocations per message
/// — thousands across this fixture. What remains after the header read is the
/// buffer for the (longer) encoded body, whose growth is logarithmic in its
/// size.
const LARGE_FIXTURE_ALLOCATION_HEADROOM: u64 = 128;

/// One capture record whose request body holds `messages` messages.
fn capture_line(messages: usize) -> Vec<u8> {
    let messages: Vec<serde_json::Value> = (0..messages)
        .map(|index| json!({"role": "user", "content": format!("message body {index}")}))
        .collect();
    let request = json!({"messages": messages, "max_tokens": 64}).to_string();
    let mut line = serde_json::to_vec(&json!({
        "captureData": {
            "endpointInput": {"data": request, "encoding": "JSON"},
            "endpointOutput": {
                "data": "{\"usage\":{\"prompt_tokens\":4}}",
                "encoding": "JSON",
            },
        },
        "eventMetadata": {"inferenceTime": "2024-01-01T00:00:00Z"},
    }))
    .expect("capture record serializes");
    line.push(b'\n');
    line
}

/// Load [`RECORDS`] captures whose requests each hold `messages` messages, and
/// return how many allocations the load made.
fn load_allocations(messages: usize) -> u64 {
    let mut fixture = Vec::new();
    for _ in 0..RECORDS {
        fixture.extend_from_slice(&capture_line(messages));
    }
    let config = LoadConfig::new(DatasetSource::Bytes(Bytes::from(fixture)));
    let loader = SageMakerDataCaptureDatasetLoader;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");
    let probe = AllocationProbe::start();
    let rows = runtime
        .block_on(loader.load(&config))
        .expect("capture fixture loads");
    let sample = probe.finish();
    assert_eq!(rows.len(), RECORDS, "the fixture must traverse the load");
    sample.allocation_count
}

#[test]
fn sagemaker_capture_load_does_not_build_a_request_tree() {
    let small = load_allocations(SMALL_MESSAGES);
    let large = load_allocations(LARGE_MESSAGES);
    assert!(small > 0, "the probe must observe the load");
    assert!(
        large >= small,
        "a larger body cannot allocate less: small={small} large={large}"
    );
    assert!(
        large - small < LARGE_FIXTURE_ALLOCATION_HEADROOM,
        "growing every request body by {} messages added {} allocations \
         (small={small}, large={large}); the load side is building a request tree",
        LARGE_MESSAGES - SMALL_MESSAGES,
        large - small
    );
}
