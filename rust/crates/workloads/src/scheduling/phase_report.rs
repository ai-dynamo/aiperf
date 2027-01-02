// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scheduled performance reports tagged with their phase identity.

use crate::scheduling::scheduled::ScheduledRunReport;
use crate::timing::{PhaseKind, PhaseStats};
use serde::Serialize;

/// Scheduled performance report tagged with its phase identity.
#[derive(Debug, Serialize)]
pub struct ScheduledPhaseReport {
    /// Stable phase identifier.
    pub phase_id: String,
    /// Warmup or profiling role.
    pub kind: PhaseKind,
    /// Final lifecycle snapshot for this phase.
    #[serde(serialize_with = "crate::scheduling::phase_identity::serialize_optional_phase_stats")]
    pub stats: Option<PhaseStats>,
    /// Normal scheduled workload report.
    pub report: ScheduledRunReport,
}

/// Complete ordered result of a phased scheduled run.
#[derive(Debug, Serialize)]
pub struct PhasedScheduledRunReport {
    /// Final lifecycle/progress snapshots in configured order.
    #[serde(serialize_with = "crate::scheduling::phase_identity::serialize_phase_stats")]
    pub phases: Vec<PhaseStats>,
    /// Performance reports in configured order.
    pub reports: Vec<ScheduledPhaseReport>,
}
