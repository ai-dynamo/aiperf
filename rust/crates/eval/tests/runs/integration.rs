// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Consolidated integration suites for `aiperf_eval::runs`.
//!
//! Every test-bearing suite is registered here directly. Each harness
//! module (`trial`, `run`, `run_plan`, `scheduler`, `preflight`,
//! `external_agent`, `export`) keeps its documentation and shared
//! helpers; the suites import them through `super::<module>`.

// One trial's lifecycle: real Docker image preparation and oracle proofs.
// The synthetic task fixture is a test-util surface, so the suite needs it too.
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/trial/docker_tests.rs"]
mod docker_tests;
#[cfg(feature = "test-util")]
#[path = "integration/trial/pool.rs"]
mod pool;
// Shares `docker_tests`' provider and task helpers, so it follows that gate.
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/trial/pool_docker_tests.rs"]
mod pool_docker_tests;
#[cfg(feature = "test-util")]
#[path = "integration/trial.rs"]
mod trial;

// The native single-trial driver.
#[cfg(feature = "test-util")]
#[path = "integration/run/custody.rs"]
mod custody;
#[cfg(feature = "test-util")]
#[path = "integration/run/native_composition.rs"]
mod native_composition;
#[cfg(feature = "test-util")]
#[path = "integration/run.rs"]
mod run;

// The run plan and run-directory contract.
#[path = "integration/run_plan.rs"]
mod run_plan;
#[path = "integration/run_plan/trial_clock.rs"]
mod trial_clock;

// The suite scheduler.
#[cfg(feature = "test-util")]
#[path = "integration/scheduler/direct_drive.rs"]
mod direct_drive;
#[cfg(feature = "test-util")]
#[path = "integration/scheduler/native_endpoint.rs"]
mod native_endpoint;
#[cfg(feature = "test-util")]
#[path = "integration/scheduler.rs"]
pub(crate) mod scheduler;
#[cfg(feature = "test-util")]
#[path = "integration/scheduler/task_runtime_timing.rs"]
mod task_runtime_timing;
#[cfg(feature = "test-util")]
#[path = "integration/scheduler/worker_matrix.rs"]
mod worker_matrix;

// Endpoint preflight.
#[cfg(feature = "test-util")]
#[path = "integration/preflight/http_probe.rs"]
mod http_probe;
#[path = "integration/preflight/messages_bearer.rs"]
mod messages_bearer;
#[path = "integration/preflight.rs"]
mod preflight;

// The external-agent driver.
#[path = "integration/external_agent.rs"]
mod external_agent;
// The journey reaches the gated Docker task fixture and external-driver
// test-support types, so it needs the suite feature as well as Linux.
#[cfg(all(target_os = "linux", feature = "test-util"))]
#[path = "integration/external_agent/terminal_fixture_journey.rs"]
mod terminal_fixture_journey;

// The run exports and the Harbor Hub upload sweep.
#[path = "integration/export.rs"]
mod export;
#[path = "integration/export/upload_hardening.rs"]
mod upload_hardening;
#[path = "integration/export/upload_refusals.rs"]
mod upload_refusals;
#[path = "integration/export/upload_sweep.rs"]
mod upload_sweep;
