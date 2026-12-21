// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cross-crate eval verification suites. See `src/lib.rs` for the ownership rule.
//!
//! The fixtures stay in their owning package and are reached by path; this
//! package's dev edges on the eval crates are what make them usable.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_workloads::agent::admission::AdmissionPolicy;
use serde_json::Value;

use crate::capture::run_config;
use crate::capture::run_config::EvalRunConfig;
use crate::execution::task::harbor::BoundHarborTask;
use crate::model::wire::import::HarborDatasetLockV1;
use crate::model::wire::journal::EvalJournalEvent;
use crate::model::wire::policy::PhaseNetwork;
use crate::model::wire::trial::identity::TrialKey;
use crate::runs::journal;
use crate::runs::scheduler::driver::EvalRunHooks;
use crate::runs::scheduler::plan::EvalRunPlanDocument;
use crate::runs::scheduler::trial_keys_for_probe as trial_keys;
use crate::runs::scheduler::trial_worker::DriverSelection;
use crate::runs::scheduler::*;
use crate::runs::trial::eligibility::{
    ELIGIBILITY_SCHEMA, EligibilityCounts, EligibilityDocument, EligibilityKey, EligibilityTask,
    EligibilityVerdict, ExclusionReason, KnownIssuesBinding,
};
use crate::runs::trial::fake::{FakeContainerState, FakeScript};
use aiperf_core::clock::test_util::fixture_clock;
use aiperf_test_support::isolation;

use crate::runs_integration::scheduler::{
    native_endpoint_fixture, native_endpoint_fixture as native_endpoint,
    scripted_driver_fixture::ScriptedSessions, suite_fixture::*, suite_services::*,
};

#[path = "support/publication_fixture.rs"]
mod publication_fixture;
use publication_fixture::*;

/// The suite services over the parked `FixtureClock`, exactly as the
/// `aiperf-eval-scheduler` unit suites built them.
fn services(
    state: &Arc<FakeContainerState>,
    sessions: &Arc<ScriptedSessions>,
    hooks: EvalRunHooks,
    policy: AdmissionPolicy,
) -> EvalRunServices {
    services_with_clock(
        state,
        sessions,
        hooks,
        policy,
        fixture_clock::FixtureClock::new(),
    )
}

/// The suite services over the real clock, exactly as the
/// `aiperf-eval-scheduler` integration suites built them.
fn real_services(
    state: &Arc<FakeContainerState>,
    sessions: &Arc<ScriptedSessions>,
    hooks: EvalRunHooks,
    policy: AdmissionPolicy,
) -> EvalRunServices {
    services_with_clock(
        state,
        sessions,
        hooks,
        policy,
        aiperf_core::clock::RealClock::new(),
    )
}

#[path = "integration/harbor_visibility.rs"]
mod harbor_visibility;

#[path = "integration/native_records.rs"]
mod native_records;

#[cfg(unix)]
#[path = "integration/product_execution.rs"]
mod product_execution;

#[path = "integration/raw_capture_cancellation.rs"]
mod raw_capture_cancellation;

#[path = "integration/raw_capture_identity.rs"]
mod raw_capture_identity;

#[path = "integration/report_publication.rs"]
mod report_publication;

#[path = "integration/scheduler_report_export.rs"]
mod scheduler_report_export;

#[path = "integration/shortcut_publication.rs"]
mod shortcut_publication;

// A suite nested under another suite's directory is still registered directly
// from the entrypoint; the owning file does not declare it.
#[path = "integration/shortcut_publication/eligibility_handoff.rs"]
mod eligibility_handoff;

#[path = "integration/agent_request_plane.rs"]
mod agent_request_plane;

#[path = "integration/eval_execution.rs"]
mod eval_execution;

#[path = "integration/harbor_docker_runtime.rs"]
mod harbor_docker_runtime;

#[path = "integration/harbor_execution_plan.rs"]
mod harbor_execution_plan;

#[path = "integration/harbor_trial_bundle.rs"]
mod harbor_trial_bundle;
