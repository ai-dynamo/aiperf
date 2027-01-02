// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The cancellation-source vocabulary: who fired a cancellation latch.
//!
//! The latch behavior (`CancelLatch`, `CancelOnDrop`) stays in
//! `aiperf_workloads::agent::api`; this module owns only the source value the
//! latch records and the wire encodes.

use serde::Serialize;

/// Who fired a cancellation latch.
///
/// `WallTime` is how the wall deadline expresses a cancellation; the runner
/// maps it to `AgentStopReason::Limit { limit: AgentLimitKind::WallTime }`
/// rather than a cancellation stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelSource {
    /// Operator-driven cancellation (a user stop or run abort).
    Operator,
    /// A parent latch fired: either this latch is its registered child, or
    /// this latch was a registered cascade dependent.
    Parent,
    /// The phase ended (a soft stop or a grace-escalation abort).
    PhaseEnd,
    /// A workload stop condition fired (a request, session or duration budget).
    StopCondition,
    /// The session's wall-time deadline fired.
    WallTime,
}

crate::model::agent::serde_util::strict_unit_enum!(
    CancelSource,
    "cancel source",
    "operator" => CancelSource::Operator,
    "parent" => CancelSource::Parent,
    "phase_end" => CancelSource::PhaseEnd,
    "stop_condition" => CancelSource::StopCondition,
    "wall_time" => CancelSource::WallTime,
);
