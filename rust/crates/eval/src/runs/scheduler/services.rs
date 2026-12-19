// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The suite's production services: the host Docker CLI provider, the
//! endpoint driver, the admission breaker's environment probes (the Docker
//! daemon answers; every endpoint profile URL accepts a TCP connection) and
//! the run-label sweep.
//!
//! The probes only gate *new* admissions while the breaker is tripped;
//! they never fail a live trial. Each probe is bounded on the
//! injected clock. A Docker CLI call that outlives its bound keeps its
//! blocking thread until the CLI's own timeout; the probe reports unhealthy
//! at the bound regardless.
//!
//! Liveness probes cannot establish provisioning recovery: the daemon may
//! answer `docker version` while every task image build fails. The suite
//! therefore runs its breaker with verification permits
//! ([`aiperf_workloads::agent::admission::AdmissionBreaker::with_verification_permits`],
//! applied where the breaker is built in `lib.rs`): a passing probe round
//! only grants one half-open canary admission, and the canary's own
//! environment open is the provisioning recovery evidence. A fresh failure
//! re-pauses admission with a doubled probe interval, so a shared provisioning
//! outage burns single canaries at a slowing pace instead of the whole queue.
//! Environment open does not establish model recovery; provider failures remain
//! subject to their own failure and backoff handling.

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_workloads::agent::admission::{AdmissionPolicy, AdmissionProbe};
use aiperf_workloads::agent::api::environment::EnvLabel;

use super::driver::EvalRunHooks;
use super::trial_worker::{DriverSelection, ProviderSelection};
use super::{EvalRunServices, HostCapacity, Sweeper};
use crate::docker::docker_daemon_answers;
use crate::runs::scheduler::run_config::{AgentKind, EvalRunConfig};

/// The suite's driver: an installed third-party CLI for `agent.provider`,
/// else the native request plane.
fn driver_selection(config: &EvalRunConfig) -> DriverSelection {
    if config.agent.kind == AgentKind::External && config.agent.provider.is_some() {
        DriverSelection::External
    } else {
        DriverSelection::Endpoint
    }
}

/// The run-level resume sweep, when the source keeps independently sweepable
/// label-scoped resources.
///
/// It is read from the source rather than from the selected provider variant,
/// so an injected Docker source keeps the resume sweep and a ledger source
/// that owns no independently sweepable resources carries none. A resuming
/// suite coordinator keeps its wider listing bound.
fn source_sweeper(
    source: &std::sync::Arc<dyn crate::execution::task_runtime::TaskMechanismSource>,
    clock: &Rc<dyn Clock>,
) -> Option<Sweeper> {
    let sweeper = source.open_orphan_sweeper(
        clock,
        crate::execution::task_runtime::OrphanSweepBounds::COORDINATOR,
    )?;
    let sweeper: Sweeper = Box::new(move |label: EnvLabel| {
        let sweeper = sweeper.clone();
        Box::pin(async move {
            sweeper
                .sweep(&label)
                .await
                .map(|removed| usize::try_from(removed).unwrap_or(usize::MAX))
                .map_err(|error| error.to_string())
        })
    });
    Some(sweeper)
}

/// The shared composition behind every task-source service set: one endpoint
/// probe per configured endpoint, the source's own run-level sweeper, and the
/// injected provider.
fn services_over_source(
    config: &EvalRunConfig,
    source: std::sync::Arc<dyn crate::execution::task_runtime::TaskMechanismSource>,
    mut probes: Vec<AdmissionProbe>,
    clock: Rc<dyn Clock>,
) -> EvalRunServices {
    probes.extend(endpoint_probes(config, &clock));
    let sweeper = source_sweeper(&source, &clock);
    EvalRunServices {
        capture_playback: false,
        node_records: None,
        provider: ProviderSelection::Task(source),
        driver: driver_selection(config),
        probes,
        breaker: AdmissionPolicy::default(),
        host: HostCapacity::detect(),
        sweeper,
        clock,
        admission: None,
        budget_pauses: None,
        endpoint_secrets: None,
        hooks: EvalRunHooks::default(),
        progress: None,
        live: None,
    }
}

/// Services over the host Docker CLI source and the configured endpoints.
pub fn docker_services(
    config: &EvalRunConfig,
    source: std::sync::Arc<dyn crate::execution::task_runtime::TaskMechanismSource>,
) -> EvalRunServices {
    let clock: Rc<dyn Clock> = RealClock::new();
    // A Docker run needs the daemon liveness probe in addition to the
    // endpoint probes; the source supplies the resume sweep.
    services_over_source(config, source, vec![docker_probe(clock.clone())], clock)
}

/// Services over an explicit task mechanism source and the configured endpoints.
/// Task lifecycle health and exact resource cleanup belong to the source; this
/// path probes no host Docker daemon and sweeps only what the source owns.
pub fn task_services(
    config: &EvalRunConfig,
    source: std::sync::Arc<dyn crate::execution::task_runtime::TaskMechanismSource>,
) -> EvalRunServices {
    let clock: Rc<dyn Clock> = RealClock::new();
    services_over_source(config, source, Vec::new(), clock)
}

/// Services over the in-memory fault-matrix provider and the configured
/// endpoints: the CLI fake e2e. The breaker's probe is the fake's health
/// flag; there is no daemon to sweep.
#[cfg(feature = "fake-container-runtime")]
pub fn fake_services(
    config: &EvalRunConfig,
    state: std::sync::Arc<crate::runs::trial::fake::FakeContainerState>,
) -> EvalRunServices {
    let clock: Rc<dyn Clock> = RealClock::new();
    let probe_state = state.clone();
    let mut probes: Vec<AdmissionProbe> = vec![Box::new(move || {
        let state = probe_state.clone();
        Box::pin(async move { state.is_healthy() })
    })];
    probes.extend(endpoint_probes(config, &clock));
    EvalRunServices {
        capture_playback: false,
        node_records: None,
        provider: ProviderSelection::Fake(state),
        driver: driver_selection(config),
        probes,
        breaker: AdmissionPolicy::default(),
        host: HostCapacity::detect(),
        sweeper: None,
        clock,
        admission: None,
        budget_pauses: None,
        endpoint_secrets: None,
        hooks: EvalRunHooks::default(),
        progress: None,
        live: None,
    }
}

/// The Docker daemon answers `docker version`. Liveness only: a pass is not
/// evidence that task image builds (or any other provision work) succeed, so
/// the suite's breaker treats a passing round as a canary grant, never as
/// recovery (see the module documentation).
fn docker_probe(clock: Rc<dyn Clock>) -> AdmissionProbe {
    Box::new(move || {
        let clock = clock.clone();
        Box::pin(async move { docker_daemon_answers(&clock).await })
    })
}

/// One probe per distinct endpoint `host:port`: it accepts a TCP connection.
fn endpoint_probes(config: &EvalRunConfig, clock: &Rc<dyn Clock>) -> Vec<AdmissionProbe> {
    aiperf_engine::kernel::agent::admission::endpoint_probes(
        clock,
        config
            .endpoint_profiles
            .values()
            .flat_map(|profile| profile.urls.iter().map(String::as_str)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::task_runtime::{
        OrphanSweepBounds, OrphanSweeper, TaskMechanism, TaskMechanismSource,
    };
    use crate::model::wire::task::runtime::TaskRuntimeError;
    use std::sync::{Arc, Mutex};

    /// Records the sweep policy the composition asks a source for.
    #[derive(Debug, Default)]
    struct RecordingSource {
        requested: Mutex<Option<OrphanSweepBounds>>,
    }

    impl TaskMechanismSource for RecordingSource {
        fn open_orphan_sweeper(
            &self,
            _clock: &Rc<dyn Clock>,
            bounds: OrphanSweepBounds,
        ) -> Option<Rc<dyn OrphanSweeper>> {
            *self.requested.lock().unwrap() = Some(bounds);
            None
        }

        fn build(
            &self,
            _worker_id: &str,
            _clock: &Rc<dyn Clock>,
        ) -> Result<Rc<dyn TaskMechanism>, TaskRuntimeError> {
            Err(TaskRuntimeError::Unsupported)
        }
    }

    /// The run-level resume sweep is the coordinator's policy: a resuming run
    /// lists a shared daemon, so it must retain the wider listing bound rather
    /// than the independent worker's one-minute pass.
    #[test]
    fn the_resume_sweep_requests_the_coordinator_bounds() {
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let source = Arc::new(RecordingSource::default());
        let provider: Arc<dyn TaskMechanismSource> = source.clone();
        assert!(source_sweeper(&provider, &clock).is_none());
        assert_eq!(
            *source.requested.lock().unwrap(),
            Some(OrphanSweepBounds::COORDINATOR)
        );
    }
}
