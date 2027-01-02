// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict JSON request/result contract for one native benchmark run, and the
//! `SweepEventV2` live wire family for one sweep of benchmark runs
//! (`sweep_run_event`).
//!
//! These are authoring- and wire-level data transfer objects only: they carry no
//! execution behavior, so both the CLI and the engine can name them without
//! linking an execution engine. [`crate::config`] supplies a handful of leaf
//! enum re-exports; neither it nor `aiperf-core` depends back on
//! `aiperf-engine`.

pub mod controller;
pub mod execute;
pub mod protocol_dto;
pub mod runner_v2;
pub mod sidecar_input;
pub mod sweep_run_event;

/// Upper bound on buffered records for a live-streaming sidecar.
///
/// Owned here rather than in the exporter because it is an authoring-time bound
/// enforced during spec validation, before any exporter exists.
pub const MAX_BUFFERED_RECORDS_LIMIT: usize = 10_000_000;

/// Reject a trajectory-start window Python's `BasePhaseConfig` refuses.
///
/// Both bounds are `ge=0.0, le=1.0` and `min <= max` in
/// the Python AIPerf phase model. `min == max` stays legal: that is the
/// documented pinned window, and `[0.0, 0.0]` is the sentinel the graph phase
/// runtime reads as "no `t*` windowing". The range test also covers non-finite
/// values, because `(0.0..=1.0).contains` is false for NaN and both infinities.
///
/// Each bound arrives as its own `(name, value)` pair, so a name can never be
/// paired with the other bound's value. The name carries the authored spelling,
/// so each caller names the surface its user actually wrote: the CLI config
/// ingress and the `--execute` DTO gate pass the wire-key spellings for their
/// respective authoring surfaces, and the DTO gate
/// (`aiperf_workloads::input::dataset_input`) passes wire keys. An absent bound is skipped
/// so a partially authored block never names a value nobody wrote. These are the
/// independent doors onto `WindowTStarSampler`.
pub fn validate_trajectory_start_window(
    min: (&str, Option<f64>),
    max: (&str, Option<f64>),
) -> Result<(), String> {
    let ((min_name, min_ratio), (max_name, max_ratio)) = (min, max);
    for (name, value) in [(min_name, min_ratio), (max_name, max_ratio)] {
        if let Some(value) = value
            && !(0.0..=1.0).contains(&value)
        {
            return Err(format!("{name} must be in [0.0, 1.0], got {value}"));
        }
    }
    if let (Some(min_ratio), Some(max_ratio)) = (min_ratio, max_ratio)
        && min_ratio > max_ratio
    {
        return Err(format!(
            "{min_name} ({min_ratio}) must be <= {max_name} ({max_ratio})"
        ));
    }
    Ok(())
}
