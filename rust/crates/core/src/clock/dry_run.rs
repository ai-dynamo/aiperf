// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The clock a dry run executes under.
//!
//! The `dry_run` transport decodes its authored `clock` into [`DryRunClock`],
//! and planning decodes the same enum to refuse an unknown `--dry-run-clock`
//! spelling from argv alone, so both read the one accepted-value set.

use serde::Deserialize;

/// Which clock drives the dry run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DryRunClock {
    /// Real wall clock for pacing, schedules, and duration bounds.
    Real,
    /// Virtual `SimClock` for deterministic single-reactor execution.
    #[default]
    Sim,
}

impl DryRunClock {
    /// Whether this clock drives deterministic virtual-time execution.
    pub const fn is_virtual(self) -> bool {
        match self {
            Self::Real => false,
            Self::Sim => true,
        }
    }
}
