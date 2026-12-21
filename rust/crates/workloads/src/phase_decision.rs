// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase decisions for the engine's phase execution.
//!
//! [`agentic_replay`] is the AgentX agentic-replay workload (what each lane
//! sends and when) and [`ramp`] builds the ramp, rate-series and adaptive-scale
//! phase controllers. The engine keeps the live binding: phase plans, the
//! phase runtime that composes observers and capture, the agent request plane
//! and sharded execution.

pub mod agentic_replay;
pub mod ramp;
