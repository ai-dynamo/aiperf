// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The control-plane sidecar contract synchronized to a phase's hard barriers.

use crate::timing::LocalPhaseFuture;
use anyhow::Result;

/// Asynchronous control-plane work synchronized to one phase's hard barriers.
///
/// Sidecars are outside [`RequestObserver`] so low-rate telemetry and profilers
/// can force samples at phase boundaries without adding per-token work.
/// The phase driver awaits [`start`](Self::start) before it can issue the first
/// turn and awaits [`finish`](Self::finish) after dispatch has fully drained.
pub trait ScheduledPhaseSidecar {
    /// Prepare and force any baseline sample before issuance begins.
    fn start(&self) -> LocalPhaseFuture<Result<()>>;

    /// Record the common phase-start instant after every sidecar is prepared.
    fn on_phase_start(&self, _timestamp_ns: i64) {}

    /// Record the common phase-end instant before any final sample is taken.
    fn on_phase_end(&self, _timestamp_ns: i64) {}

    /// Force any final sample after every dispatch has drained.
    fn finish(&self) -> LocalPhaseFuture<Result<()>>;

    /// Abort an external barrier after phase setup, workload, or cleanup fails.
    /// Ordinary sidecars need no failure notification; a distributed barrier
    /// overrides this to prevent peers from waiting for a vote that will never
    /// arrive. This is unconditional failure cleanup, never a success vote.
    fn abort(&self) -> LocalPhaseFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    /// Whether this hook reports successful completion to an external successor
    /// rather than performing unconditional cleanup. Such a hook is skipped
    /// after an earlier sibling fails, while ordinary cleanup hooks still run.
    fn finish_only_after_success(&self) -> bool {
        false
    }
}
