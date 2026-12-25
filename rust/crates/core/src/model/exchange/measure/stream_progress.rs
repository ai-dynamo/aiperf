// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-wide streamed-response progress signal.
//!
//! A long generation can stream for minutes without completing a request, so
//! completion counts alone cannot tell it apart from a request that will never
//! return. The progress-stall watchdog therefore also watches how many
//! response body chunks have arrived.
//!
//! The signal is process-wide, matching the oracle's per-worker
//! `stream_chunks_received`: one worker process owns one counter, and the
//! signal resets every profiling phase's stall clock rather than being
//! attributable to a single phase or request. A distributed worker group is
//! its own process, so its counter is exactly that group's stream progress.

use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic count of streamed response body chunks received by this process.
#[derive(Debug, Default)]
pub struct StreamProgressCounter {
    received: AtomicU64,
}

impl StreamProgressCounter {
    /// Construct a counter at zero.
    pub const fn new() -> Self {
        Self {
            received: AtomicU64::new(0),
        }
    }

    /// Record one delivered response body chunk.
    pub fn note_chunk(&self) {
        self.received.fetch_add(1, Ordering::Relaxed);
    }

    /// Total chunks recorded by this process since it started.
    pub fn received(&self) -> u64 {
        self.received.load(Ordering::Relaxed)
    }
}

/// The process-wide counter that every streamed response chunk increments.
///
/// Two delivery paths touch this counter. Oracle-parity deliveries are a
/// successful POST whose normalized response media type is
/// `text/event-stream` or `application/vnd.amazon.eventstream`; the HTTP
/// client gates its own increment on exactly that predicate
/// (`counts_stream_progress`). Native-only NDJSON delivery increments it as
/// well, from the NDJSON reader rather than the HTTP client. That second path
/// is a native transport-progress choice, not a claim that the oracle counts
/// NDJSON. It backs the profiling
/// progress-stall abort.
pub static STREAM_PROGRESS: StreamProgressCounter = StreamProgressCounter::new();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_is_monotonic() {
        let counter = StreamProgressCounter::new();
        assert_eq!(counter.received(), 0);
        counter.note_chunk();
        counter.note_chunk();
        assert_eq!(counter.received(), 2);
    }
}
