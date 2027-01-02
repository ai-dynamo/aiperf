// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The scheduling runtime: deciding which turn to issue next and when, under
//! any clock, and settling what came back.
//!
//! [`scheduled`] is the policy-neutral runtime (`ScheduledRuntime`): admission
//! counters, reservations, per-phase credit ownership, first-token capacity
//! release, continuation and settlement. The pacing strategies drive it:
//! [`request_rate`], [`fixed_schedule`], [`user_centric`], the controller-issued
//! [`credit_work`] of a worker group, and the adaptive control variables
//! ([`adaptive`], [`actuator`]). [`centralized_router`] adapts the routing
//! policy's sticky least-loaded assignment, and the phase contracts
//! ([`phase_identity`], [`phase_report`], [`phase_sidecar`],
//! [`marker_frontier`]) and the lowered plans ([`agent_task`],
//! [`agentic_tree`], [`endpoint_plan`]) are the decisions the phases make.
//!
//! The execution seam is owned here and implemented by `aiperf-engine`: the
//! engine physically submits each credit through
//! [`scheduled::TurnDispatcher`] / [`scheduled::TurnCreditTransport`] and
//! returns each [`scheduled::TurnCreditReport`] through the transport's single
//! report stream; the runtime settles a report, releasing admission and
//! returning the credit, before its record reaches the record processors. The
//! private disposition ledger is reported through [`ledger_facts::LedgerSink`],
//! whose writer thread is the engine's. [`admission`] is the neutral per-agent
//! admission seam.
//!
//! Nothing here opens a connection, owns a worker thread or records a result.

pub mod actuator;
pub mod adaptive;
pub mod admission;
pub mod agent_task;
pub mod agentic_tree;
pub mod ancillary;
pub mod centralized_router;
#[cfg(test)]
mod centralized_router_allocation_tests;
pub mod credit_timeline;
pub mod credit_work;
pub mod endpoint_plan;
pub mod extensions;
pub mod fixed_schedule;
pub mod ledger_facts;
pub mod marker_frontier;
pub mod memory_inventory;
pub mod phase_identity;
pub mod phase_report;
pub mod phase_sidecar;
pub mod request_rate;
pub mod scheduled;
pub mod session;
#[cfg(any(test, feature = "test-util"))]
pub mod test_util;
pub mod time_units;
pub mod transactional;
pub mod user_centric;
