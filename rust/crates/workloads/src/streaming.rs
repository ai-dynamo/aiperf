// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native streaming dataset contracts and execution support.

pub mod action;
pub mod blocking;
pub mod budget;
pub mod closure;
pub mod declaration;
pub mod eviction;
pub mod failure;
pub mod format;
pub mod formats;
pub mod freeze_scheduler;
pub mod graph_dispatch;
pub mod identity;
pub mod observability;
pub mod placement;
pub mod policy;
pub mod progress;
pub mod reliability;
pub mod session;
pub mod snapshot;
pub mod source;
pub mod sources;
pub mod unit;

/// Whether the lightweight native streaming runtime is compiled.
pub const STREAMING_RUNTIME_COMPILED: bool = true;
