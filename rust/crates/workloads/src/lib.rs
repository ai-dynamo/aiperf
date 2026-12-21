// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// The lib unit-test binary's one counting allocator, shared by every
/// module's allocation-receipt unit tests.
#[cfg(test)]
mod test_counting_allocator;

// Path-attached unit-test helpers use the same external crate name as their
// integration-harness consumers. This alias is test-only and re-exports no API.
#[cfg(test)]
extern crate self as aiperf_workloads;

pub mod accuracy;
pub mod adaptive;
pub mod agent;
pub mod agentx;
pub mod authoring_tools;
pub mod dataset;
pub mod graph;
pub mod hosted;
pub mod input;
pub mod lowering;
pub mod multiturn;
pub mod phase_decision;
pub mod plan;
pub mod planning;
pub mod precache;
pub mod prepared_run;
pub mod resolve;
pub mod routing;
pub mod scheduled_phase;
pub mod scheduling;
pub mod static_validation;
#[cfg(feature = "streaming")]
pub mod streaming;
pub mod synthetic_workload;
pub mod timing;
pub mod tokenizer_resolution;
