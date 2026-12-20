// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase-owned actuator and ramp controllers.
//!
//! A controller mutates policy only; the live engine binds it to a phase and
//! drives it at the phase's lifecycle barriers.

use std::cell::RefCell;

use anyhow::{Result, anyhow};

use crate::timing::{LocalPhaseFuture, RampDriver, RampHandle, ScheduledPhaseController};

/// Controller used when a phase has no actuators.
#[derive(Default)]
pub struct NoopScheduledPhaseController;

impl ScheduledPhaseController for NoopScheduledPhaseController {
    fn start(&self) -> Result<()> {
        Ok(())
    }

    fn stop(&self) -> LocalPhaseFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

/// Phase-owned controller for prepared Clock-native ramp drivers.
///
/// Drivers apply their initial value synchronously when the runner invokes
/// [`ScheduledPhaseController::start`], before workload execution can issue a
/// request. The controller then stops and joins every task at the phase's
/// sending handoff.
pub struct RampScheduledPhaseController {
    drivers: RefCell<Option<Vec<RampDriver>>>,
    handles: RefCell<Option<Vec<RampHandle>>>,
}

impl RampScheduledPhaseController {
    /// Take ownership of drivers prepared for one phase.
    pub fn new(drivers: Vec<RampDriver>) -> Self {
        Self {
            drivers: RefCell::new(Some(drivers)),
            handles: RefCell::new(None),
        }
    }
}

impl ScheduledPhaseController for RampScheduledPhaseController {
    fn start(&self) -> Result<()> {
        let drivers = self
            .drivers
            .borrow_mut()
            .take()
            .ok_or_else(|| anyhow!("phase ramp controller was already started or stopped"))?;
        let mut handles = Vec::with_capacity(drivers.len());
        for driver in drivers {
            match driver.spawn_local() {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    for handle in &handles {
                        handle.stop();
                    }
                    return Err(error);
                }
            }
        }
        *self.handles.borrow_mut() = Some(handles);
        Ok(())
    }

    fn stop(&self) -> LocalPhaseFuture<Result<()>> {
        // Failure before start still owns prepared drivers; dropping them is
        // the complete cleanup because no task or actuator mutation occurred.
        self.drivers.borrow_mut().take();
        let handles = self.handles.borrow_mut().take().unwrap_or_default();
        Box::pin(async move {
            for handle in handles {
                if handle.is_running() {
                    handle.stop();
                }
                if let Err(error) = handle.wait().await
                    && !error.is_cancelled()
                {
                    return Err(anyhow!("phase ramp task failed: {error}"));
                }
            }
            Ok(())
        })
    }
}
