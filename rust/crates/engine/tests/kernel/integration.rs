// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites for the owning package.

#[path = "integration/agent_child_session.rs"]
mod agent_child_session;

#[path = "integration/agent/admission_tcp.rs"]
mod agent_admission_tcp;
#[path = "integration/agent/delegation.rs"]
mod agent_delegation;
#[path = "integration/agent/observe.rs"]
mod agent_observe;
#[path = "integration/agent/persistence_provenance.rs"]
mod agent_persistence_provenance;
#[path = "integration/agent/recovery.rs"]
mod agent_recovery;
#[path = "integration/agent/runner_contract.rs"]
mod agent_runner_contract;
#[path = "integration/agent/session_cancel.rs"]
mod agent_session_cancel;
#[path = "integration/agent/state_machine.rs"]
mod agent_state_machine;
#[path = "integration/agent/trajectory_schema.rs"]
mod agent_trajectory_schema;

// Native trajectory import across the workloads importer and this crate's
// `TrajectoryStore` writer.
#[cfg(unix)]
#[path = "integration/recorded_agent_aiperf_trajectory.rs"]
mod recorded_agent_aiperf_trajectory;

#[path = "support/agent_fixtures.rs"]
mod fixtures;

#[cfg(all(target_os = "linux", feature = "test-util"))]
#[path = "integration/event_writer_raw_pipe.rs"]
mod event_writer_raw_pipe;

#[cfg(feature = "test-util")]
#[path = "integration/event_writer_stamp_order.rs"]
mod event_writer_stamp_order;
