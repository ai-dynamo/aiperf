// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "integration/benchmark_checksum.rs"]
mod benchmark_checksum;
#[path = "integration/bound_prompt.rs"]
mod bound_prompt;
#[path = "integration/deep_fork_chain.rs"]
mod deep_fork_chain;
#[path = "integration/graph_model_owner_boundary.rs"]
mod graph_model_owner_boundary;
#[path = "integration/graph_topology_matrix.rs"]
mod graph_topology_matrix;
#[path = "integration/hf_dag_acquisition.rs"]
mod hf_dag_acquisition;
#[path = "integration/inspection_cost.rs"]
mod inspection_cost;
#[path = "integration/lowering_depth_scaling.rs"]
mod lowering_depth_scaling;
#[path = "integration/stalled_trace_wall_clock.rs"]
mod stalled_trace_wall_clock;
#[path = "integration/subsystem_contract_boundary.rs"]
mod subsystem_contract_boundary;
