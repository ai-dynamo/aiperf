// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What happened and how it is recorded: request records, metric computation
//! and aggregation, telemetry collection, accuracy grading and scoring,
//! playback, the results layout, report I/O, the live view, console rendering
//! and the export sinks.

// The library unit-test binary's only `#[global_allocator]`: the shared
// counting allocator the records allocation receipts measure through. The
// allocation-receipt benches install the same module.
#[cfg(all(test, not(windows)))]
#[path = "../benches/support/counting_allocator.rs"]
mod counting_allocator;

pub mod accuracy;
pub mod agent;
pub mod export;
pub mod gpu_telemetry;
mod literal_regex;
pub mod live_view;
pub mod metrics;
pub mod playback;
pub mod records;
pub mod report;
pub mod results_layout;
pub mod rich;
pub mod server_metrics;
