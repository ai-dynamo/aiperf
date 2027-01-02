// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free access to the actual controller phase-receipt owners.

use super::*;

/// The production content-server publication and drain gates.
pub struct ContentServerGates(super::ContentServerGates);

impl ContentServerGates {
    /// Apply the production gate-arming predicate and reserved-name validation.
    pub fn armed(run: &aiperf_core::config::model::BenchmarkRun) -> Result<Option<Self>> {
        super::ContentServerGates::armed(run).map(|gates| gates.map(Self))
    }

    /// Account one signal through the actual gate owner.
    pub fn on_signal(
        &mut self,
        phaser: &crate::distributed::phaser::Phaser,
        worker_group_count: u32,
        worker_group_id: u32,
        phase: &str,
        signal: WorkerGroupPhaseSignal,
    ) -> Result<()> {
        self.0
            .on_signal(phaser, worker_group_count, worker_group_id, phase, signal)
    }

    /// Observe the actual publication release bit.
    pub fn publication_released(&self) -> bool {
        self.0.publication.is_released
    }
    /// Observe the actual drain release bit.
    pub fn drain_released(&self) -> bool {
        self.0.drain.is_released
    }
}

/// The production controller-owned server-profiler receipt coordinator.
pub struct DistributedProfilerCoordinator(super::DistributedProfilerCoordinator);

impl DistributedProfilerCoordinator {
    /// Prepare the real hook and construct the actual planned phase coordinator.
    pub fn prepare(
        run: &aiperf_core::config::model::BenchmarkRun,
        phaser: &crate::distributed::phaser::Phaser,
        phases: impl IntoIterator<Item = String>,
    ) -> Result<Self> {
        let hook = prepare_controller_control_hooks(run)?
            .and_then(|hooks| hooks.server_profiler)
            .ok_or_else(|| anyhow::anyhow!("receipt fixture requires an enabled profiler"))?;
        super::DistributedProfilerCoordinator::new(hook, phaser, phases).map(Self)
    }

    /// Observe actual planned phase names for receipt-inventory composition.
    pub fn phase_names(&self) -> impl Iterator<Item = String> + '_ {
        self.0.phases.keys().cloned()
    }

    /// Account one signal through the production profiler and its real endpoint hook.
    pub async fn on_signal(
        &mut self,
        phaser: &crate::distributed::phaser::Phaser,
        worker_group_count: u32,
        worker_group_id: u32,
        phase: &str,
        signal: WorkerGroupPhaseSignal,
    ) -> Result<()> {
        self.0
            .on_signal(phaser, worker_group_count, worker_group_id, phase, signal)
            .await
    }

    /// Observe whether the production coordinator still owes a stop operation.
    pub fn needs_stop(&self) -> bool {
        self.0.profiler.needs_stop()
    }
}

/// Build the production inventory from the actual profiler and armed gate owners.
pub fn controller_phase_signal_inventory(
    phases: impl IntoIterator<Item = String>,
    gates: Option<&ContentServerGates>,
) -> Vec<String> {
    super::controller_phase_signal_inventory(phases, gates.map(|gates| &gates.0), None)
}

/// Finalize the production phaser and drain its actual terminal pushes.
pub async fn finalize_controller_phaser(
    phaser: &crate::distributed::phaser::Phaser,
    hub: Option<&crate::distributed::hub::HubServer>,
    recover_waiters: bool,
) {
    super::finalize_controller_phaser(phaser, hub, recover_waiters).await;
}
