// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live binding of the AgentX agentic-replay workload.
//!
//! The workload itself (tree instances, per-phase dispatch, the branch ledger
//! and the warmup/profiling phase drivers) decides what to send and lives in
//! [`aiperf_workloads::phase_decision::agentic_replay`]. This module keeps only
//! the [`controller`] that binds it to a canonical workload plan and the phase
//! runtime.

pub mod controller;
