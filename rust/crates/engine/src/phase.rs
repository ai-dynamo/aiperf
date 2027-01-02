// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase plans, agent request plane, and sharded execution.
//!
//! ```
//! use aiperf_workloads::plan::CanonicalSidecarPlan;
//! use aiperf_engine::phase::validated_run_plan::ValidatedRunPlan;
//! ```

pub mod agent;
pub mod agentic_replay;
pub mod centralized;
pub mod execute;
pub mod phase_runtime;
pub mod precache;
pub mod sharded_scheduled;
pub mod validated_run_plan;
