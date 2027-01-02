// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Observation authority: which fact class an observation belongs to.
//!
//! The authorities are never pooled. A provisional observation may
//! precede the committed record it anticipates; a validated artifact is the
//! final word for evidence. Reconciliation between them is explained, never
//! hidden.

use serde::{Deserialize, Serialize};

/// The authority behind one observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Authority {
    /// A durable journal event observed after its write and sync. Repairable
    /// from journal replay. The one journal-less exception is the membership
    /// seed, synthesized from the admitted plan and carrying no journal
    /// position (see `reducer`'s replay seeding).
    CommittedLifecycle,
    /// A live producer observation that has not necessarily been durably
    /// recorded (stage changes, settled model calls, admission state). Loss
    /// is reported as a typed gap, never reconstructed as known fact.
    ProvisionalObservation,
    /// A validated, sealed artifact (final report, verified trajectory).
    ValidatedArtifact,
    /// A durable lifecycle record on a journal-less route: the
    /// direct-terminal run's admission (its exclusively created trial
    /// directory) and its validated closure (the canonical typed
    /// `trial.json`), ordered by the presentation's own dense
    /// entity-revision sequence (admission, terminal, close) — never a
    /// journal position. NOT repairable from any journal (none exists): a
    /// loss is a typed gap, and the retained re-read (`eval view`) is the
    /// recovery. Only the lifecycle kinds the route produces may carry it:
    /// an admission, a terminal, and a generation close.
    ClosureLifecycle,
}
