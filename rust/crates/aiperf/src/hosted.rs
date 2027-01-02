// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native hosted-seam integration tests.
//!
//! Production hosted execution is owned by `aiperf_workloads::hosted` and
//! composes native results explicitly. These tests keep native CLI/engine
//! coverage beside the binary without creating a registration or link anchor.

// The seam's API and, under the workloads `test-util` feature, its internal
// modules, under the paths these tests were written against.
#[cfg(test)]
use aiperf_workloads::hosted::*;

#[cfg(test)]
mod graph_hosted_tests;
#[cfg(test)]
mod live_sequence_tests;
#[cfg(test)]
mod scheduled_tests;
#[cfg(test)]
mod scheduled_unit_tests;
#[cfg(test)]
mod server_metrics_tests;

#[cfg(test)]
#[path = "hosted/graph_hosted/dispatch_tests.rs"]
mod graph_dispatch_tests;
#[cfg(test)]
#[path = "hosted/graph_hosted/ordering_tests.rs"]
mod graph_ordering_tests;
#[cfg(test)]
#[path = "hosted/graph_hosted/source_paced_tests.rs"]
mod graph_source_paced_tests;
#[cfg(test)]
#[path = "hosted/graph_hosted/stall_tests.rs"]
mod graph_stall_tests;
