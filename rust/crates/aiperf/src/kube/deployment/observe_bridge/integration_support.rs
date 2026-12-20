// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration-only observations of the original bridge's queue and mint owners.
#![expect(
    clippy::expect_used,
    reason = "test-util fixture: a poisoned bridge lock fails the integration test"
)]

use super::*;

/// Original periodic drain cadence.
pub const DRAIN_INTERVAL: Duration = super::DRAIN_INTERVAL;
/// Original close flush budget.
pub const CLOSE_FLUSH_DEADLINE: Duration = super::CLOSE_FLUSH_DEADLINE;

impl ObservationBridge {
    /// Constructs the original bridge with explicitly owned integration transport inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn build_for_probe(
        origin: &str,
        run_id: String,
        writer_epoch: u64,
        token_path: &Path,
        drain_interval: Duration,
        close_flush_deadline: Duration,
        evidence: Option<EvidenceSource>,
    ) -> Option<Self> {
        Self::build(
            origin,
            run_id,
            writer_epoch,
            token_path,
            drain_interval,
            close_flush_deadline,
            evidence,
        )
    }

    /// Current original observation queue length.
    pub fn queued_frames_for_probe(&self) -> usize {
        self.shared.queue.len()
    }

    /// Original failed-batch counter.
    pub fn failed_batches_for_probe(&self) -> u64 {
        self.shared.failed_batches.load(Ordering::Relaxed)
    }

    /// Original accepted-batch counter.
    pub fn pushed_batches_for_probe(&self) -> u64 {
        self.shared.pushed_batches.load(Ordering::Relaxed)
    }

    /// Original close-flush dropped-frame counter.
    pub fn close_dropped_frames_for_probe(&self) -> u64 {
        self.shared.close_dropped_frames.load(Ordering::Relaxed)
    }

    /// Whether the original periodic drainer still has a retained task.
    pub fn has_drainer_for_probe(&self) -> bool {
        self.drainer
            .lock()
            .expect("integration drainer lock is not poisoned")
            .is_some()
    }

    /// Sends one authored draft through the original bounded queue.
    pub fn emit_for_probe(&self, draft: EnvelopeDraft) {
        self.shared.queue.emit(draft);
    }

    /// Read-only access to the original evidence mint plane, when enabled.
    pub fn evidence_for_probe(&self) -> Option<EvidenceProbe<'_>> {
        self.evidence.as_deref().map(EvidenceProbe)
    }
}

/// Borrowed, read-only original evidence plane; never launch or publication authority.
pub struct EvidenceProbe<'a>(&'a EvidenceShared);

impl EvidenceProbe<'_> {
    /// Original pending trial identities and exact target sets.
    pub fn pending(&self) -> Vec<(TrialKey, Vec<EvidenceTarget>)> {
        self.0
            .pending
            .lock()
            .expect("integration mint queue is not poisoned")
            .iter()
            .map(|task| (task.trial.clone(), task.targets.clone()))
            .collect()
    }

    /// Original permanent-disable state.
    pub fn is_disabled(&self) -> bool {
        self.0.is_disabled()
    }

    /// Original accepted-package counter.
    pub fn pushed_packages(&self) -> u64 {
        self.0.pushed_packages.load(Ordering::Relaxed)
    }

    /// Original failed-package counter.
    pub fn failed_packages(&self) -> u64 {
        self.0.failed_packages.load(Ordering::Relaxed)
    }
}
