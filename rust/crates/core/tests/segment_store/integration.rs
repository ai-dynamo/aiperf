// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.
//!
//! The counting global allocator this binary measures with is installed once by
//! `integration/prompt_program.rs`; `integration/body_plan_alloc.rs` takes its
//! receipts through the same `aiperf_core::host_probe::allocation_probe` interval.

#[path = "integration/body_plan_alloc.rs"]
mod body_plan_alloc;
#[path = "integration/memory_footprint.rs"]
mod memory_footprint;
#[path = "integration/program_body.rs"]
mod program_body;
#[path = "integration/program_envelope_sink.rs"]
mod program_envelope_sink;
#[path = "integration/prompt_program.rs"]
mod prompt_program;
#[path = "integration/token_array.rs"]
mod token_array;
#[path = "integration/typed_program_layers.rs"]
mod typed_program_layers;
