// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-owned whole-trace placement backends.
//!
//! The graph workload (`aiperf_workloads::graph::placement`) owns the placement seam,
//! the single-reactor inline placement and the router-backed load accounting
//! reached through [`aiperf_workloads::graph::placement::feedback::PlacementFeedback`].
//! The OS-thread worker pool that executes traces in real time lives here.

pub mod threads;
