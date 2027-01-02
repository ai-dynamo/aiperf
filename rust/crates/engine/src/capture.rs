// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Capture, live publication, accuracy, and telemetry.
pub mod accuracy;
pub mod control_hooks;
pub mod dataset_analysis_writer;
pub mod execute;
pub mod gpu_telemetry;
pub mod live_streaming;
pub mod network_latency;
pub mod server_metrics;
pub mod server_profiler;
pub mod shard_artifacts;

#[cfg(feature = "test-util")]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test-util module under cfg(any(test, ...)), which clippy does not treat as test code"
)]
pub mod fixture_turns;

#[cfg(any(test, feature = "test-util"))]
pub mod live_summary_inputs;

#[cfg(any(test, feature = "test-util"))]
pub mod output_probes;
