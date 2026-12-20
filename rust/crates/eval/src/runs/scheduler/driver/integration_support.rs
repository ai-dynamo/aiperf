// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit single-step admission inputs for external worker-pool composition proofs.

use super::*;
use crate::runs::journal::EvalJournal;
use crate::runs::scheduler::progress::EvalRunProgress;
use std::sync::Arc;

/// Opaque original observed journal, preserving its held file and durability boundary.
pub struct ObservedJournalProbe(ObservedJournal);

impl ObservedJournalProbe {
    /// Wraps the original owner and observer without introducing a second journal.
    pub fn new(journal: EvalJournal, observer: Option<Arc<dyn EvalRunProgress>>) -> Self {
        Self(ObservedJournal::new(journal, observer))
    }

    /// Original journal pathname for the independent durability observer.
    pub fn path(&self) -> &Path {
        self.0.path()
    }

    /// Original durable sync counter, not an observation-side estimate.
    pub fn sync_count(&self) -> u64 {
        self.0.sync_count()
    }
}

/// Fixture-owned inputs to the original single-step admission loop.
pub struct SingleStepDriveInputs<'a> {
    /// Original owned run-directory label.
    pub run_dir: &'a Path,
    /// Original admitted repetition ordering.
    pub order: &'a [RepetitionKey],
    /// Original attempt limit.
    pub max_attempts: u32,
    /// Actual resource envelope.
    pub limits: ResourceLimits,
    /// Actual per-task resource requests.
    pub resources: &'a BTreeMap<String, TrialResources>,
    /// Actual model-profile permit envelope.
    pub profile_permits: BTreeMap<String, usize>,
    /// Actual injected admission breaker.
    pub breaker: &'a AdmissionBreaker,
    /// Original one-shot scheduler fault controls.
    pub hooks: &'a EvalRunHooks,
}

/// Exact original drive disposition without exposing private replay state.
#[derive(Debug)]
pub enum DriveObservation {
    /// Every original reservation was released.
    Finished,
    /// These exact original executions still retain cleanup custody.
    CleanupPending(BTreeSet<TrialKey>),
}

/// Replays the supplied durable records and invokes the original scheduler over the real pool.
pub async fn drive_for_probe(
    input: SingleStepDriveInputs<'_>,
    history: &[Vec<EvalJournalRecord>],
    current: &[EvalJournalRecord],
    journal: &mut ObservedJournalProbe,
    pool: &mut WorkerPool,
    queue: VecDeque<TrialWork>,
) -> Result<DriveObservation, EvalRunError> {
    let mut replay = Replay::default();
    for records in history {
        replay.absorb_history(records);
    }
    replay.apply(current);
    let programs = BTreeMap::new();
    let quarantined = BTreeSet::new();
    let admission = Admission {
        run_dir: input.run_dir,
        owner: None,
        order: input.order,
        max_attempts: input.max_attempts,
        verify: VerifyMode::Fresh,
        limits: input.limits,
        resources: input.resources,
        programs: &programs,
        quarantined: &quarantined,
        profile_permits: input.profile_permits,
        breaker: input.breaker,
        live: None,
        hooks: input.hooks,
        is_full_retry_allowed: true,
    };
    match drive(&admission, &mut replay, &mut journal.0, pool, queue).await? {
        DriveOutcome::Finished => Ok(DriveObservation::Finished),
        DriveOutcome::CleanupPending(keys) => Ok(DriveObservation::CleanupPending(keys)),
    }
}
