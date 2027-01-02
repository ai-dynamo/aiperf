// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Every merged suite shares this one explicitly registered test executable.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

/// The integration binary's one counting allocator, shared by every suite
/// that takes an allocation receipt.
#[path = "../src/test_counting_allocator.rs"]
mod test_counting_allocator;

#[path = "adaptive/integration.rs"]
mod adaptive_integration;

#[path = "timing/integration.rs"]
mod timing_integration;

#[path = "agent_api/cancel_latch.rs"]
mod agent_api_cancel_latch;

#[path = "precache/archive.rs"]
mod precache_archive;

#[path = "dataset/integration.rs"]
mod dataset_integration;

#[path = "dataset_synthesis/integration.rs"]
mod dataset_synthesis_integration;

#[path = "dataset_huggingface/integration.rs"]
mod dataset_huggingface_integration;

#[path = "dataset_public_formats/integration.rs"]
mod dataset_public_formats_integration;

#[cfg(feature = "remote-datasets")]
#[path = "dataset_remote/integration.rs"]
mod dataset_remote_integration;

#[path = "dataset_loaders/integration.rs"]
mod dataset_loaders_integration;

#[path = "dataset_baseten/integration.rs"]
mod dataset_baseten_integration;

#[path = "dataset_exgentic/integration.rs"]
mod dataset_exgentic_integration;

#[path = "multiturn/integration_tests.rs"]
mod multiturn_integration_tests;

#[path = "graph_conditional/owner_boundary.rs"]
mod graph_conditional_owner_boundary;

#[path = "graph_conditional/allocation_probe.rs"]
mod graph_conditional_allocation_probe;

#[path = "graph_conditional/node_map_sharing.rs"]
mod graph_conditional_node_map_sharing;

#[path = "graph_generated_agent/integration.rs"]
mod graph_generated_agent_integration;

#[cfg(feature = "streaming")]
#[path = "streaming/integration.rs"]
mod streaming_integration;

#[cfg(feature = "streaming")]
#[path = "streaming_formats/integration.rs"]
mod streaming_formats_integration;

#[cfg(feature = "streaming")]
#[path = "streaming_sources/integration.rs"]
mod streaming_sources_integration;

#[path = "graph_recorded_agent/owner_boundary.rs"]
mod graph_recorded_agent_owner_boundary;

#[path = "graph_replay/owner_boundary.rs"]
mod graph_replay_owner_boundary;

#[path = "graph_tools/integration.rs"]
mod graph_tools_integration;

#[path = "resolve/planner/integration.rs"]
mod planner_integration;

#[path = "static_validation/run_role.rs"]
mod static_validation_run_role;

#[path = "input/integration.rs"]
mod input_integration;

#[path = "integration/build_provenance.rs"]
mod build_provenance;

#[path = "integration/authored_fields.rs"]
mod authored_fields;

#[path = "integration/burst_gpt_warnings.rs"]
mod burst_gpt_warnings;
