// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standalone, byte-exact implementation of the Python **AgentX v1.0** feature
//! (WEKA trace replay + agentic-replay timing + scenario locks).
//!
//! Its reconstruction, timing, and scheduling logic is deliberately separate
//! from the recorded-agent replay owner (`crate::graph::recorded_agent`); the only shared
//! seams are infrastructural — the public-dataset row loader
//! ([`crate::dataset::huggingface::load_raw_rows`]) behind [`crate::agentx::hf_dataset`], the
//! virtual-clock driver (`aiperf_core::clock::driver::drive_sim`) behind
//! [`crate::agentx::replay`], and the canonical recorded-agent fixture the
//! [`crate::agentx::scenario`] locks are applied to.
//!
//! Parity is proven, not asserted: reconstruction is deterministic given
//! `(seed, trace)`, and the reconstruction, corpus, scheduling, and dependency
//! modules diff byte-for-byte against committed migration fixtures captured
//! from the Python AIPerf implementation over the in-repo
//! `tests/fixtures/weka_traces*/`.

pub mod artifacts;
pub mod chains;
pub mod config;
pub mod corpus;
pub mod dag_replay;
pub mod export;
/// Warmup-to-profile handoff observation for the accelerated cache-warmup
/// substage (pure recorder + gate/recorder observer bundle).
pub mod handoff;
/// HuggingFace-hosted WEKA trace dataset download (JSONL/JSON/CSV/Parquet).
pub mod hf_dataset;
mod hf_numeric;
pub mod loader;
/// Evenly spaced AgentPerf v2 replay lanes on one loop of recorded sessions.
pub mod loop_layout;
pub mod metrics;
pub mod plan;
pub mod prepass;
pub mod prompt;
pub mod replay;
pub mod replay_dependencies;
/// Byte-exact port of the Python replay interval-barrier coordinator
/// (`ReplayBarrierCoordinator`); single-central-driver, no async/I/O.
pub mod replay_gate;
pub mod scenario;
pub mod selection;
pub mod session_tree;
pub mod source_programs;
pub mod subagent;
pub mod switch;
pub mod synth;
#[cfg(test)]
mod test_synth;
pub mod tool_shape;
pub mod trace;
pub mod trajectory_snapshot;
pub mod trajectory_source;
/// Compose reconstructed WEKA trajectories into a linear scheduled `Dataset` for
/// the agentic-replay timing mode.
pub mod weka_dataset;
pub mod wire;

/// Order agentx sort keys (tuples of trace timestamps, offsets and indices)
/// with `PartialOrd`, matching the Python reference's `<` (`-0.0 == 0.0`).
///
/// Every float in these keys is a finite trace-derived value: every WEKA load
/// reaches `loader::finalize_loaded_weka_traces`, whose
/// `canonicalize_nested_timestamps` rejects any timestamp that
/// `WekaTimestampScan::validate_timestamp` finds non-finite or negative, and
/// derived interval ends drop non-finite durations, so `partial_cmp` is total
/// here.
#[expect(
    clippy::expect_used,
    reason = "invariant: agentx sort keys hold only finite trace-derived floats, so partial_cmp never returns None"
)]
pub(crate) fn cmp_trace_keys<T: PartialOrd>(a: &T, b: &T) -> std::cmp::Ordering {
    a.partial_cmp(b)
        .expect("agentx sort keys hold only finite trace-derived values")
}
