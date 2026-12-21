// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-scoped cooperative cancellation shared across execution boundaries.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use tokio::sync::watch;

/// Explicit cooperative interruption, distinct from a failure coinciding with
/// a latched cancellation source. Boundary owners downcast this error rather
/// than inspecting diagnostic text or masking every execution error.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct RunCancellationError(pub &'static str);

/// The disposition of one `cancel_with_outcome` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelOutcome {
    /// This call was the first to request cancellation.
    Accepted,
    /// Cancellation had already been requested by an earlier call.
    AlreadyApplied,
}

/// A cloneable, idempotent request to stop a benchmark run cooperatively.
///
/// The source is runtime-only state. It is deliberately distinct from serialized
/// run configuration so a parent process, a signal owner, or an embedding host
/// can request cancellation without changing the authored run contract.
#[derive(Clone, Debug)]
pub struct RunCancellation {
    is_cancelled: Arc<AtomicBool>,
    is_forced: Arc<AtomicBool>,
    changed: watch::Sender<()>,
    force_changed: watch::Sender<()>,
}

impl RunCancellation {
    /// Create an uncancelled run-scoped source.
    #[must_use]
    pub fn new() -> Self {
        let (changed, _receiver) = watch::channel(());
        let (force_changed, _receiver) = watch::channel(());
        Self {
            is_cancelled: Arc::new(AtomicBool::new(false)),
            is_forced: Arc::new(AtomicBool::new(false)),
            changed,
            force_changed,
        }
    }

    /// Request cancellation and report whether this call was the first to do so.
    pub fn cancel_with_outcome(&self) -> CancelOutcome {
        if self.is_cancelled.swap(true, Ordering::SeqCst) {
            CancelOutcome::AlreadyApplied
        } else {
            self.changed.send_replace(());
            CancelOutcome::Accepted
        }
    }

    /// Request cancellation. Repeated requests leave the first request intact.
    pub fn cancel(&self) {
        let _ = self.cancel_with_outcome();
    }

    /// Skip the cancellation drain while retaining normal report finalization.
    pub fn force(&self) {
        self.cancel();
        if !self.is_forced.swap(true, Ordering::SeqCst) {
            self.force_changed.send_replace(());
        }
    }

    /// Return whether cancellation should bypass its drain budget.
    #[must_use]
    pub fn is_forced(&self) -> bool {
        self.is_forced.load(Ordering::SeqCst)
    }

    /// Wait for force escalation, including escalation before this call.
    pub async fn forced(&self) {
        let mut changed = self.force_changed.subscribe();
        while !self.is_forced() {
            let _ = changed.changed().await;
        }
    }

    /// Return whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.is_cancelled.load(Ordering::SeqCst)
    }

    /// Wait until cancellation is requested, including when it preceded this call.
    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let mut changed = self.changed.subscribe();
        loop {
            if self.is_cancelled() {
                return;
            }
            let _ = changed.changed().await;
        }
    }
}

impl Default for RunCancellation {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn force_wakes_waiters_and_retains_cancellation() {
        let source = RunCancellation::new();
        let waiter = source.clone();
        let task = tokio::spawn(async move { waiter.forced().await });
        source.cancel();
        assert!(!source.is_forced());
        source.force();
        source.force();
        task.await.unwrap();
        assert!(source.is_cancelled());
        assert!(source.is_forced());
        source.forced().await;
        assert_eq!(source.cancel_with_outcome(), CancelOutcome::AlreadyApplied);
    }
}
