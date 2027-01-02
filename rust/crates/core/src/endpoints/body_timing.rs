// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Diagnostic timing for the media-evidence derivation.
//!
//! [`PreparedEndpoint::compile_body_program`](crate::endpoints::registry::PreparedEndpoint::compile_body_program)
//! runs inside the dataset's snapshot pass, which owns the load's timing
//! recorder and brackets every region it can see from the outside. The media
//! answer is computed inside the endpoint, so the pass cannot isolate it. This
//! module accumulates that one interval in process-global atomics and the pass
//! publishes it with its own spans.
//!
//! Collection is off unless the pass enables it, and the pass enables it only
//! while its recorder is collecting wall-clock spans. A normal run therefore
//! performs no clock read and no atomic store here.
//!
//! This is measurement only: it changes no emitted body and no media answer.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
static MEDIA_PARSE_NS: AtomicU64 = AtomicU64::new(0);
static MEDIA_PARSE_RUNS: AtomicU64 = AtomicU64::new(0);

/// Enable or disable collection.
///
/// The dataset snapshot pass is the only owner of the recorder this
/// accumulates for, so it is the only caller.
pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

/// Start one media-derivation interval, or `None` when collection is off.
#[must_use]
pub fn mark() -> Option<Instant> {
    ENABLED.load(Ordering::Relaxed).then(Instant::now)
}

/// Add one completed media-derivation interval.
pub fn record_since(start: Option<Instant>) {
    let Some(start) = start else {
        return;
    };
    let elapsed = start.elapsed().as_nanos() as u64;
    MEDIA_PARSE_NS.fetch_add(elapsed, Ordering::Relaxed);
    MEDIA_PARSE_RUNS.fetch_add(1, Ordering::Relaxed);
}

/// Clear the accumulator before a measured pass.
pub fn reset() {
    MEDIA_PARSE_NS.store(0, Ordering::Relaxed);
    MEDIA_PARSE_RUNS.store(0, Ordering::Relaxed);
}

/// Take the accumulated media-derivation time in nanoseconds.
pub fn take_media_parse_ns() -> u64 {
    MEDIA_PARSE_NS.swap(0, Ordering::Relaxed)
}

/// Take the accumulated media-derivation run count.
pub fn take_media_parse_runs() -> u64 {
    MEDIA_PARSE_RUNS.swap(0, Ordering::Relaxed)
}
