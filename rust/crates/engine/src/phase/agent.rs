// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The agent request plane: `runtime::agent`.
//!
//! Four types connect the `aiperf-agent` session loop to the scheduled
//! runtime's request plane:
//!
//! - [`crate::phase::agent::TrialRequestPlane`] is the one runtime-owned constructor an eval
//!   worker names: it composes the same request plane `aiperf profile` uses
//!   (a `ConfiguredDispatcher` over the endpoint profile's `RequestExecutor`
//!   with a per-trial `RunCapture`) as a `ScheduledRuntime` with no stop
//!   limits, so per-trial records stay durable per trial.
//! - [`crate::phase::agent::ScheduledModelClient`] is the runtime adapter implementing
//!   `aiperf_engine::kernel::agent::model::ModelClient`: it assembles the request body from the
//!   append-only history through the segment-store owner, issues the turn
//!   through `ScheduledRuntime::issue_turn_and_wait`, and maps the settled
//!   typed capture to `ModelCallOutcome` with the typed failure table (never
//!   an error-string match).
//! - [`crate::phase::agent::AgentSessionRunner`] owns the session shape: open the guard, run the
//!   `AgentRunner`, close the guard, close the trajectory sink, return the
//!   `AgentOutcome`.
//! - [`crate::phase::agent::ModelCallReplay`] replays model calls the transparent listener
//!   captured through the same measured dispatch path and
//!   post-transport reduction, so listener timings carry `aiperf profile`
//!   semantics.
//!
//! Under `aiperf profile` the session types carry live agent sessions
//! as phase load: [`crate::phase::agent::AgentTaskPlan`] is the lowered `agent:` workload input
//! (`NativeDatasetPlan::Agent`), and `AgentWorkload` admits its sessions
//! per phase with an `AgentEnvironmentSidecar` owning sandbox teardown.

pub mod client;
pub mod model_call_replay;
pub mod plane;
/// Live native observation/fold playback and its original writer-close handoff.
pub mod playback;
pub mod session_runner;
pub mod workload;
