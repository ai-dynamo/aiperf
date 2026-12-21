// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engine half of the AIPerf scheduling kernel.
//!
//! The scheduling runtime and its strategies decide what to send and are
//! `aiperf_workloads::scheduling`. What stays here executes and records: the
//! unsupported-placement credit composition ([`local_credit`]), the worker-local
//! agent runner, the private
//! ledger writer, distributed-execution hooks, the prepared-run outcome, phase
//! windows and manifests, results markers, native measurement, and the
//! event, control, telemetry and output writers every higher engine layer
//! builds on.

pub mod agent;
pub mod capture_ledger;
pub mod completion_records;
pub mod control_reader;
/// Always-compiled distributed primitives (promoted issuance/heartbeat
/// re-exports, [`distributed_hooks::WorkerGroupPartitionPayload`]) and the
/// [`distributed_hooks::DistributedExecutionHooks`] registration seam for the
/// machinery that only exists when the `distributed` feature is enabled.
pub mod distributed_hooks;
#[cfg(any(test, feature = "test-util"))]
pub mod event_clock;
pub mod event_loop_monitor;
pub mod event_writer;
pub mod heartbeat_lane;
pub mod local_credit;
pub mod native_measurement;
pub mod output_worker;
pub mod phase_manifest;
pub mod phase_window;
pub mod preparation;
pub mod prepared_run;
pub mod profile_metric_coverage;
pub mod results_marker;
pub mod run_requirements;
pub mod selected_outputs;
pub mod shutdown;
pub mod telemetry_writer;
#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test-util module under cfg(any(test, ...)), which clippy does not treat as test code"
)]
pub mod test_util;
pub mod thread_inventory;
pub mod worker_group_launcher;
pub mod worker_group_origin;
