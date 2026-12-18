// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scheduler composition over actual native sockets, record writers and held run directories.

pub(crate) use crate::capture::run_config::EvalRunConfig;
pub(crate) use crate::model::wire::journal::EvalJournalEvent;
pub(crate) use crate::model::wire::policy::PhaseNetwork;
pub(crate) use aiperf_core::digest::artifact_digest::ArtifactDigest;
pub(crate) use aiperf_eval::runs::journal::read_journal;
pub(crate) use aiperf_eval::runs::scheduler::driver::EvalRunHooks;
pub(crate) use aiperf_eval::runs::scheduler::plan::EvalRunPlanDocument;
pub(crate) use aiperf_eval::runs::scheduler::trial_worker::{
    DriverSelection, ProviderSelection, SessionExecutionForProbe, SessionFactoryForProbe,
};
#[path = "../support/scripted_driver.rs"]
pub(crate) mod scripted_driver_fixture;
pub(crate) use aiperf_eval::execution::task::harbor::{BoundHarborTask, TaskManifest};
pub(crate) use aiperf_eval::runs::scheduler::{
    EvalRunServices, HostCapacity, plan_document, run_eval_run,
};
pub(crate) use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};
pub(crate) use scripted_driver_fixture::ScriptedSessions;
pub(crate) use std::sync::Arc;

pub(crate) use aiperf_test_support::scratch;
#[path = "../support/suite_fixture.rs"]
pub(crate) mod suite_fixture;
pub(crate) use suite_fixture::*;
#[path = "../support/suite_services.rs"]
pub(crate) mod suite_services;
pub(crate) use suite_services::*;

pub(crate) fn services(
    state: &Arc<FakeContainerState>,
    sessions: &Arc<ScriptedSessions>,
    hooks: EvalRunHooks,
    policy: aiperf_workloads::agent::admission::AdmissionPolicy,
) -> EvalRunServices {
    services_with_clock(
        state,
        sessions,
        hooks,
        policy,
        aiperf_core::clock::RealClock::new(),
    )
}
#[path = "../support/native_endpoint.rs"]
pub(crate) mod native_endpoint_fixture;
