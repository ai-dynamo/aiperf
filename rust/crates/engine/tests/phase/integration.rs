// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites for the owning package.

#[cfg(feature = "test-util")]
#[path = "integration/agent_plane_terminal_capture.rs"]
mod agent_plane_terminal_capture;

#[path = "integration/agent_plane_transport_policy.rs"]
mod agent_plane_transport_policy;

#[path = "integration/agent_retry.rs"]
mod agent_retry;

#[path = "integration/agentx_accelerated_warmup_e2e.rs"]
mod agentx_accelerated_warmup_e2e;

#[path = "integration/agentx_dag_identity_e2e.rs"]
mod agentx_dag_identity_e2e;

#[path = "integration/agentx_idle_watchdog_e2e.rs"]
mod agentx_idle_watchdog_e2e;

#[path = "integration/agentx_join_deadline_e2e.rs"]
mod agentx_join_deadline_e2e;

#[path = "integration/agentx_join_gating_e2e.rs"]
mod agentx_join_gating_e2e;

#[path = "integration/agentx_late_parent_interception_e2e.rs"]
mod agentx_late_parent_interception_e2e;

#[path = "integration/agentx_profiling_anchor.rs"]
mod agentx_profiling_anchor;

#[path = "integration/agentx_warmup_failure_e2e.rs"]
mod agentx_warmup_failure_e2e;

#[path = "integration/factory_validation_receipt.rs"]
mod factory_validation_receipt;

#[cfg(feature = "test-util")]
#[path = "integration/marker_resume_native.rs"]
mod marker_resume_native;

#[path = "integration/live_identity_regression.rs"]
mod live_identity_regression;

#[path = "integration/native_tree_owner.rs"]
mod native_tree_owner;

#[path = "integration/phase_runtime_online.rs"]
mod phase_runtime_online;

#[path = "integration/phase_runtime_sim.rs"]
mod phase_runtime_sim;

#[path = "integration/reply_capture_scheduler.rs"]
mod reply_capture_scheduler;

#[path = "integration/request_rate_real.rs"]
mod request_rate_real;

#[path = "integration/request_rate_sim.rs"]
mod request_rate_sim;

#[path = "integration/scheduled_session_lifecycle.rs"]
mod scheduled_session_lifecycle;

#[path = "integration/scheduled_sim.rs"]
mod scheduled_sim;

#[path = "integration/agentx_branch_ledger_e2e.rs"]
mod agentx_branch_ledger_e2e;

#[cfg(all(feature = "test-util", feature = "distributed"))]
#[path = "integration/controller_credit_native.rs"]
mod controller_credit_native;

#[cfg(feature = "test-util")]
#[path = "integration/cancellation_accounting_native.rs"]
mod cancellation_accounting_native;

#[path = "integration/ancillary_online.rs"]
mod ancillary_online;

#[path = "integration/overdue_rate_wake.rs"]
mod overdue_rate_wake;

#[path = "integration/scheduled_real_mock.rs"]
mod scheduled_real_mock;

#[path = "integration/tier2_endpoints_online.rs"]
mod tier2_endpoints_online;

#[path = "integration/streaming_agent_graph_dispatch.rs"]
mod streaming_agent_graph_dispatch;

#[cfg(feature = "test-util")]
#[path = "integration/accuracy_native.rs"]
mod accuracy_native;

#[path = "support/common.rs"]
mod common;

#[cfg(feature = "test-util")]
#[path = "support/accounting_fixture.rs"]
mod accounting_fixture;

#[cfg(all(feature = "test-util", feature = "grpc"))]
#[path = "support/accounting_grpc_fixture.rs"]
mod accounting_grpc_fixture;

#[cfg(all(feature = "test-util", feature = "distributed"))]
#[path = "support/controller_credit_fixtures.rs"]
mod controller_credit_fixtures;
