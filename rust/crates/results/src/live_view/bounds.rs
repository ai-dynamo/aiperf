// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded resource envelopes for the live view.
//!
//! Every bound here is a contract, not a tuning knob: a projection that would
//! exceed one reports the loss (truncated history, `lossy` coverage, a resync)
//! instead of silently dropping facts. Keyed reducer rows are not count-capped;
//! these envelopes bound series history, wire frames and serving resources,
//! not the memory occupied by the complete projection. Oversized diffs request
//! resync; an oversized snapshot omits offending rows and reports `lossy`
//! coverage so the remaining facts can still bootstrap a client. The canonical
//! published run diff view uses the same degradation. Singleton content that
//! cannot be degraded refuses explicitly, and every encoded run or sweep frame
//! is checked against the real byte budget.

/// Maximum displayed points retained per metric series.
///
/// Matches the current browser retention envelope: the chart shows a rolling
/// window, not the whole run.
pub const MAX_SERIES_POINTS: usize = 120;

/// The wall-clock span a series window covers, in seconds.
pub const SERIES_WINDOW_SECONDS: i64 = 300;

/// Maximum bytes in one encoded snapshot part.
///
/// A snapshot larger than this is paged into parts; parts are installed
/// atomically so an incomplete page can never replace a valid view.
pub const MAX_SNAPSHOT_PART_BYTES: usize = 256 * 1024;

/// Maximum parts in one paged snapshot.
pub const MAX_SNAPSHOT_PARTS: u32 = 64;

/// Maximum bytes in one encoded diff frame.
pub const MAX_DIFF_FRAME_BYTES: usize = 256 * 1024;

/// Maximum keyed operations in one diff frame.
pub const MAX_DIFF_OPS: usize = 4096;

/// Maximum projection revisions retained for cursor resume.
///
/// A client whose base cursor is older than the retained window receives a
/// typed resync instead of a partial replay.
pub const MAX_RETAINED_REVISIONS: usize = 512;

/// Maximum live subscribers one projection serves.
pub const MAX_SUBSCRIBERS_PER_PROJECTION: usize = 32;
