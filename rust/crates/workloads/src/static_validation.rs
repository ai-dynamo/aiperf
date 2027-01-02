// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Side-effect-free validation shared by direct and distributed execution.
//!
//! A direct request belongs to the Python producer; a worker-group request
//! belongs to the controller after authenticated registration.  Keeping that
//! distinction in one typed value prevents either endpoint from accepting a
//! replay assignment outside of its authority.

use aiperf_core::config::model::BenchmarkRun;
use anyhow::{Result, ensure};

/// The authenticated author of a canonical run at the point it is validated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunRole {
    /// The initial Python-to-engine request. It may not carry controller work.
    InitialPython,
    /// A controller-authored request delivered to one authenticated worker group.
    WorkerGroup {
        /// Velo-authenticated worker group identity.
        worker_group_id: u32,
        /// Controller topology this worker group joined.
        worker_group_count: u32,
    },
}

impl RunRole {
    /// Validate ownership of controller-authored replay assignments and
    /// corpus bounds.
    pub fn validate(self, run: &BenchmarkRun) -> Result<()> {
        match self {
            Self::InitialPython => {
                ensure!(
                    run.planned_replay_traces.is_empty(),
                    "run.planned_replay_traces must be empty on an initial Python request"
                );
                // Only a controller partitioning a run for a worker group writes
                // these. Accepting them on an authored run would let the request
                // override the identity its own corpus preparation is bound to.
                ensure!(
                    run.authored_corpus_bounds.is_none(),
                    "run.authored_corpus_bounds is controller-authored and must be absent on an initial request"
                );
            }
            Self::WorkerGroup {
                worker_group_id,
                worker_group_count,
            } => {
                ensure!(
                    worker_group_count > 0,
                    "worker group topology must contain at least one worker group"
                );
                ensure!(
                    worker_group_id < worker_group_count,
                    "authenticated worker group {worker_group_id} is outside controller topology of {worker_group_count} worker groups"
                );
                for assignment in &run.planned_replay_traces {
                    ensure!(
                        assignment.worker_group_id < worker_group_count,
                        "run.planned_replay_traces assignment {:?} names worker group {} outside controller topology of {} worker groups",
                        assignment.trace_id,
                        assignment.worker_group_id,
                        worker_group_count
                    );
                    ensure!(
                        assignment.worker_group_id == worker_group_id,
                        "run.planned_replay_traces assignment {:?} belongs to worker group {} but this request is authenticated for worker group {}",
                        assignment.trace_id,
                        assignment.worker_group_id,
                        worker_group_id
                    );
                }
            }
        }
        Ok(())
    }
}
