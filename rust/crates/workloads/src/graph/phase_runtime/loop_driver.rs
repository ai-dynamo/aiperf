// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The loop lane driver a loop profiling phase answers to.
//!
//! The local AgentPerf v2 lane driver is decision state and lives in
//! `crate::graph::phase::loop_replay`; on a worker group under
//! controller-owned routing the controller's driver is
//! [`ControllerGraphLoop`]. The phase execution treats both alike: node returns
//! feed slice completion, and the loop's finish stops issuance and truncates
//! in-flight traces.

use std::rc::Rc;

use crate::graph::phase::loop_replay::LoopReplay;

use crate::graph::credit_work::graph_loop::ControllerGraphLoop;

/// The loop lane driver a loop profiling phase answers to: the local
/// [`LoopReplay`], or, on a worker group under controller-owned routing, the
/// controller's driver reached through [`ControllerGraphLoop`].
#[derive(Clone)]
pub(crate) enum LoopDriver {
    /// The single-process lane driver.
    Local(Rc<LoopReplay>),
    /// The controller's lane driver, on a worker group.
    Controller(Rc<ControllerGraphLoop>),
}

impl LoopDriver {
    /// Observe one non-cancelled node return.
    pub(crate) fn observe_return(&self, trace_id: &str, node_id: &str) {
        match self {
            Self::Local(driver) => driver.observe_return(trace_id, node_id),
            Self::Controller(driver) => driver.observe_return(trace_id, node_id),
        }
    }

    /// Observe a trace's terminal.
    pub(crate) fn trace_finished(&self, trace_id: &str) {
        match self {
            Self::Local(driver) => driver.trace_finished(trace_id),
            Self::Controller(driver) => driver.trace_finished(trace_id),
        }
    }

    /// Resolve once the loop finished.
    pub(crate) async fn wait_finished(&self) {
        match self {
            Self::Local(driver) => driver.wait_finished().await,
            Self::Controller(driver) => driver.wait_finished().await,
        }
    }

    /// `(unfinished, total)` slices when this process knows them; the
    /// controller reports its own on a distributed run.
    pub(crate) fn unfinished_slices(&self) -> Option<(usize, usize)> {
        match self {
            Self::Local(driver) if !driver.is_warmup() => {
                Some((driver.unfinished_slices(), driver.lane_count()))
            }
            Self::Local(_) => None,
            Self::Controller(_) => None,
        }
    }
}

#[cfg(test)]
mod tests;
