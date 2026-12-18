// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Aggregate sub-phase timers for the WEKA parse half of the load.
//!
//! `AIPERF_WEKA_TIMING` already prints one line per compile phase, and the
//! merge half reports its own breakdown. A single `parse_traces` total cannot
//! say which part of the parse to attack, and the parse fans out across rayon
//! workers, so per-trace lines cannot be summed by eye. This module accumulates
//! every parse sub-phase into process-wide counters and prints one report per
//! compile. It is inert unless `AIPERF_WEKA_TIMING` is present: every site
//! costs one relaxed atomic load and, when disabled, allocates nothing.
//!
//! Durations are summed across rayon workers, so they are CPU time, not wall
//! time. Run with one worker to read them as wall time.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// One timed region of the parse fan-out.
#[derive(Clone, Copy)]
pub(crate) enum Phase {
    /// Longest-processing-time ordering of the documents.
    Order,
    /// `serde_json` decode of one document into the raw entry tree.
    Deserialize,
    /// The two recursive hash-structure walks over that tree.
    HashStructure,
    /// Coercion of every entry into a `WekaEntry`.
    Entries,
    /// The comma-count sizing pass over one `hash_ids` array.
    HashReserve,
    /// The splitting/parsing pass over one `hash_ids` array.
    HashSplit,
    /// Subagent scope-id validation.
    ScopeValidate,
    /// Duplicate trace-id rejection.
    DuplicateIds,
}

const PHASES: usize = 8;

const PHASE_NAMES: [&str; PHASES] = [
    "parse_order",
    "parse_deserialize",
    "parse_hash_structure",
    "parse_entries",
    "parse_hash_reserve",
    "parse_hash_split",
    "parse_scope_validate",
    "parse_duplicate_ids",
];

/// One accumulated quantity, counted rather than timed.
#[derive(Clone, Copy)]
pub(crate) enum Count {
    Traces,
    Entries,
    Leaves,
    Subagents,
    HashIds,
    HashTextBytes,
    HashArrays,
}

const COUNTS: usize = 7;

const COUNT_NAMES: [&str; COUNTS] = [
    "traces",
    "entries",
    "leaves",
    "subagents",
    "hash_ids",
    "hash_text_bytes",
    "hash_arrays",
];

static NANOS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static TOTALS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(crate::graph::weka_trace::weka_timing_requested)
}

/// Add `elapsed` to `phase`, if the report is enabled.
fn add(phase: Phase, elapsed: Duration) {
    NANOS[phase as usize].fetch_add(
        u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
}

/// Add `value` to `count`, if the report is enabled.
pub(crate) fn count(count: Count, value: u64) {
    if enabled() {
        TOTALS[count as usize].fetch_add(value, Ordering::Relaxed);
    }
}

/// Scoped timer for one [`Phase`]. Inert when the report is disabled.
pub(crate) struct Timer {
    start: Option<Instant>,
    phase: Phase,
}

impl Timer {
    pub(crate) fn new(phase: Phase, suppress_preparation_timing: bool) -> Self {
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
pub(crate) fn report() -> Option<String> {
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
            "[weka-parse] {name}: {:.3}s ({share:.1}%)\n",
            nanos as f64 / 1e9
        ));
    }
    let counters = COUNT_NAMES
        .iter()
        .enumerate()
        .map(|(index, name)| format!("{name}={}", TOTALS[index].load(Ordering::Relaxed)))
        .collect::<Vec<_>>()
        .join(" ");
    out.push_str(&format!("[weka-parse] {counters}\n"));
    Some(out)
}

/// Clear the accumulators so consecutive compiles report independently.
pub(crate) fn reset() {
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
            &[("AIPERF_WEKA_TIMING", Some("1"))],
        ) {
            return;
        }
        assert!(enabled());
        let hosted = Timer::new(Phase::Deserialize, true);
        assert!(hosted.start.is_none());
        let native = Timer::new(Phase::Deserialize, false);
        assert!(native.start.is_some());
    }
}
