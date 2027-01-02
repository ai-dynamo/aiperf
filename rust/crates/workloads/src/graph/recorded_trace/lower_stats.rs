// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Env-gated aggregate phase timers for recorded-trace lowering.
//!
//! The per-trace `AIPERF_WEKA_TIMING` diagnostics print one line per trace and
//! only for traces above a node threshold, so they cannot attribute the whole
//! parallel fan-out. This module accumulates every trace's sub-phase durations
//! into process-wide counters and prints one report per compile, which is what a
//! decomposition of the fan-out needs. It is inert unless
//! `AIPERF_WEKA_LOWER_STATS` is present: every site costs one relaxed atomic
//! load of the enabled flag and, when disabled, allocates nothing.
//!
//! Durations are summed across rayon workers, so they are CPU time, not wall
//! time. Run with one worker to read them as wall time.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Presence-only switch for the aggregate lowering report.
pub const STATS_ENV: &str = "AIPERF_WEKA_LOWER_STATS";

/// One timed region of the recorded lowering.
#[derive(Clone, Copy)]
pub enum Phase {
    Flatten,
    ResolveParents,
    TimingEdges,
    AssignTags,
    PrefixCache,
    EmitPromptLookup,
    EmitPromptIntern,
    EmitBlockTokens,
    EmitDecode,
    EmitStoreIntern,
    EmitResponse,
    EmitMetadata,
    EmitProgram,
    Validate,
}

const PHASES: usize = 14;

const PHASE_NAMES: [&str; PHASES] = [
    "flatten",
    "resolve_content_parents",
    "timing_edges",
    "assign_block_tags",
    "theoretical_prefix_cache",
    "emit_prompt_lookup",
    "emit_prompt_intern",
    "emit_block_tokens",
    "emit_decode",
    "emit_store_intern",
    "emit_response",
    "emit_metadata",
    "emit_program",
    "validate",
];

/// One accumulated quantity, counted rather than timed.
#[derive(Clone, Copy)]
pub enum Count {
    Nodes,
    Blocks,
    Messages,
    MessageHits,
    PromptTokens,
    ResponseTokens,
}

const COUNTS: usize = 6;

const COUNT_NAMES: [&str; COUNTS] = [
    "nodes",
    "blocks",
    "messages",
    "message_hits",
    "prompt_tokens",
    "response_tokens",
];

static NANOS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static TOTALS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| aiperf_core::env::read_raw_os(STATS_ENV).is_some())
}

/// Add `elapsed` to `phase`, if the report is enabled.
pub fn add(phase: Phase, elapsed: Duration) {
    NANOS[phase as usize].fetch_add(
        u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
}

/// Add `value` to `count`, if the report is enabled.
pub fn count(count: Count, value: u64) {
    TOTALS[count as usize].fetch_add(value, Ordering::Relaxed);
}

/// Scoped timer for one [`Phase`]. Inert when the report is disabled.
pub struct Timer {
    start: Option<Instant>,
    phase: Phase,
}

impl Timer {
    pub fn new(phase: Phase, suppress_preparation_timing: bool) -> Self {
        Self {
            start: (!suppress_preparation_timing && enabled()).then(Instant::now),
            phase,
        }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            add(self.phase, start.elapsed());
        }
    }
}

/// Render the accumulated report as one line per phase plus one counter line.
pub fn report() -> Option<String> {
    if !enabled() {
        return None;
    }
    let mut out = String::new();
    let total: u64 = NANOS
        .iter()
        .map(|value| value.load(Ordering::Relaxed))
        .sum();
    for (index, name) in PHASE_NAMES.iter().enumerate() {
        let nanos = NANOS[index].load(Ordering::Relaxed);
        if nanos == 0 {
            continue;
        }
        let share = if total == 0 {
            0.0
        } else {
            100.0 * nanos as f64 / total as f64
        };
        out.push_str(&format!(
            "[lower-stats] {name}: {:.3}s ({share:.1}%)\n",
            nanos as f64 / 1e9
        ));
    }
    let counters = COUNT_NAMES
        .iter()
        .enumerate()
        .map(|(index, name)| format!("{name}={}", TOTALS[index].load(Ordering::Relaxed)))
        .collect::<Vec<_>>()
        .join(" ");
    out.push_str(&format!("[lower-stats] {counters}\n"));
    Some(out)
}

/// Clear the accumulators so consecutive compiles report independently.
pub fn reset() {
    if !enabled() {
        return;
    }
    for slot in &NANOS {
        slot.store(0, Ordering::Relaxed);
    }
    for slot in &TOTALS {
        slot.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod hosted_timing_tests {
    use super::*;

    #[test]
    fn explicit_suppression_keeps_timer_unstarted_with_ambient_diagnostics() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::explicit_suppression_keeps_timer_unstarted_with_ambient_diagnostics"
            ),
            &[("AIPERF_WEKA_LOWER_STATS", Some("1"))],
        ) {
            return;
        }
        assert!(enabled());
        let hosted = Timer::new(Phase::ResolveParents, true);
        assert!(hosted.start.is_none());
        let native = Timer::new(Phase::ResolveParents, false);
        assert!(native.start.is_some());
    }
}
