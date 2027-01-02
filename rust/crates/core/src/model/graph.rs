// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Semantic graph contracts shared by compilers and execution.
//!
//! This crate owns data-only graph schema, trace-program wire values, pure
//! validation, and immutable compiler artifacts. It deliberately excludes graph
//! scheduling, placement, sinks, open environments, and other execution state.

pub mod body;
pub mod channel_keys;
pub mod driver;
pub mod input;
mod memory;
pub mod model;
mod prompt_programs;
pub mod segment;
pub mod snapshot;
pub mod timing;
pub mod validate;

pub use snapshot::{PreparedGraphInputSnapshot, PreparedGraphInputSnapshotLimits};
