// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The sweep/adaptive engine shared by the native `aiperf profile` host and the
//! Kubernetes sweep controller role: trial aggregation and convergence, the
//! descriptor-pinned artifact boundary, sweep aggregate and recipe
//! publication, adaptive observation extraction and the `search_history.json`
//! projection.
//!
//! This is the `cli-sweep` layer. It owns no process
//! launch, Kubernetes client or command surface; the hosts above it own those.

pub mod adaptive;
pub mod artifacts;
pub mod catalog;
pub(crate) mod dashboard;
pub(crate) mod live;
pub mod pareto;
pub mod publish;
pub mod recipe;
pub mod search_history;
pub mod search_history_tiers;
pub mod table;
pub mod trials;
