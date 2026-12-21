// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Persisted native Agent observations, independent of application composition.

use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ChildFault;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::TrajectoryRef;
use serde::{Deserialize, Serialize};

/// The persisted agent session outcome.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentOutcomeDocument {
    /// Why the session stopped.
    pub stop: AgentStopReason,
    /// The folded counters.
    pub counters: AgentCounters,
    /// The folded time ledger.
    pub ledger: AgentTimeLedger,
    /// The trajectory digest and record count, when one was written.
    pub trajectory: Option<TrajectoryDocument>,
    /// The submitting call, when the stop was a submission.
    pub submit_call: Option<ModelCallIndex>,
    /// The delegated subtree's first infrastructure death, when a
    /// descendant faulted. Absent when the subtree recorded no fault.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_fault: Option<ChildFault>,
}

/// A closed trajectory's identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryDocument {
    /// Lowercase hex SHA-256 of `trajectory.jsonl`.
    pub sha256: String,
    /// Records written.
    pub records: u64,
}

impl AgentOutcomeDocument {
    /// Projects the original observations without inventing a trajectory.
    pub fn from_outcome(outcome: &AgentOutcome) -> Self {
        Self {
            stop: outcome.stop,
            counters: outcome.counters,
            ledger: outcome.ledger,
            trajectory: outcome
                .trajectory
                .as_ref()
                .filter(|reference| !reference.sha256.is_empty())
                .map(|reference| TrajectoryDocument {
                    sha256: reference.sha256.clone(),
                    records: reference.records,
                }),
            submit_call: outcome.submit_call,
            child_fault: outcome.child_fault,
        }
    }

    /// Reconstructs descriptive observations, never live Session authority.
    pub fn to_outcome(&self) -> AgentOutcome {
        AgentOutcome {
            stop: self.stop,
            ledger: self.ledger,
            counters: self.counters,
            trajectory: self.trajectory.as_ref().map(|trajectory| TrajectoryRef {
                sha256: trajectory.sha256.clone(),
                records: trajectory.records,
            }),
            submit_call: self.submit_call,
            child_fault: self.child_fault,
        }
    }
}
