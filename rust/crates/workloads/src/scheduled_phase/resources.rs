// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared admission resources configured and cleaned up at phase boundaries.

use std::rc::Rc;

use anyhow::{Result, anyhow};

use crate::adaptive::SlotPool;
use crate::timing::{PhaseConfig, ReleasedStuckSlots};

/// Shared admission resources configured and cleaned up at phase boundaries.
///
/// Implementations keep long-lived slot pools outside individual workloads so
/// a lower cap can debt-drain returns from a seamless predecessor. A workload
/// that stores guards outside scheduler tasks also releases them here after the
/// cancellation-drain backstop fires.
pub trait ScheduledPhaseResources {
    /// Apply this phase's targets before setup or issuance begins.
    fn configure(&self, _config: &PhaseConfig) -> Result<()> {
        Ok(())
    }

    /// Release phase-owned admission state after cancellation drain fails.
    fn release_stuck(&self) -> ReleasedStuckSlots;
}

/// Resources used by workloads with no shared admission state.
#[derive(Default)]
pub struct NoopScheduledPhaseResources;

impl ScheduledPhaseResources for NoopScheduledPhaseResources {
    fn release_stuck(&self) -> ReleasedStuckSlots {
        ReleasedStuckSlots::default()
    }
}

/// Shared session/prefill pools whose debt survives phase boundaries.
pub struct SlotPoolPhaseResources {
    session: Option<Rc<SlotPool>>,
    prefill: Option<Rc<SlotPool>>,
}

impl SlotPoolPhaseResources {
    /// Bind optional long-lived pools used by every phase workload.
    pub fn new(session: Option<Rc<SlotPool>>, prefill: Option<Rc<SlotPool>>) -> Self {
        Self { session, prefill }
    }
}

impl ScheduledPhaseResources for SlotPoolPhaseResources {
    fn configure(&self, config: &PhaseConfig) -> Result<()> {
        match (config.concurrency, &self.session) {
            (Some(limit), Some(pool)) => pool.set_limit(limit),
            (Some(_), None) => {
                return Err(anyhow!(
                    "phase {:?} configures session concurrency without a shared session pool",
                    config.id
                ));
            }
            (None, _) => {}
        }
        match (config.prefill_concurrency, &self.prefill) {
            (Some(limit), Some(pool)) => pool.set_limit(limit),
            (Some(_), None) => {
                return Err(anyhow!(
                    "phase {:?} configures prefill concurrency without a shared prefill pool",
                    config.id
                ));
            }
            (None, _) => {}
        }
        Ok(())
    }

    fn release_stuck(&self) -> ReleasedStuckSlots {
        // Slot guards remain the authoritative ownership record. Cancelling
        // their local tasks drops them; fabricating releases here would make a
        // later guard drop over-credit the pool.
        ReleasedStuckSlots::default()
    }
}
