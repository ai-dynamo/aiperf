// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AgentX theoretical-prefix-cache and context-overflow metric accumulators.
//!
//! These are the pure accumulation cores; the metrics-framework wiring
//! (`BaseMetricsProcessor`, phase-scoped export) lives in the runtime metrics
//! plane. Phases are modeled as opaque string keys.

use std::collections::HashMap;

/// Phase-scoped theoretical prefix-cache hit-rate accumulator (Python
/// `TheoreticalPrefixCacheAccumulator`). Consumes the per-turn
/// `theoretical_prefix_cache_hit_blocks` / `_total_blocks` the loader stamps.
#[derive(Debug, Default)]
pub struct TheoreticalPrefixCacheAccumulator {
    hit_by_phase: HashMap<String, i64>,
    total_by_phase: HashMap<String, i64>,
}

impl aiperf_core::host_probe::memory_footprint::MemoryFootprintSource
    for TheoreticalPrefixCacheAccumulator
{
    fn record_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        for (name, values) in [
            ("agentx.prefix_cache.hits", &self.hit_by_phase),
            ("agentx.prefix_cache.totals", &self.total_by_phase),
        ] {
            tracker.hash_map(name, values);
            for phase in values.keys() {
                tracker.string("agentx.prefix_cache.phase", phase);
            }
        }
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;

    #[test]
    fn prefix_cache_inventory_visits_both_owned_phase_tables() {
        let mut accumulator = TheoreticalPrefixCacheAccumulator::new();
        accumulator.add("profiling", 1, 2);
        let report = accumulator.memory_footprint();
        for name in ["agentx.prefix_cache.hits", "agentx.prefix_cache.totals"] {
            let row = report
                .components
                .iter()
                .find(|row| row.name == name)
                .unwrap();
            assert_eq!(row.elements, 1);
            assert!(row.capacity >= 1);
        }
        assert!(report.untracked_owners.is_empty());
        accumulator.add("warmup", 2, 3);
        assert!(
            accumulator.memory_footprint().accounted_bytes.unwrap()
                > report.accounted_bytes.unwrap()
        );
    }
}

impl TheoreticalPrefixCacheAccumulator {
    /// New empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Accumulate one record's `(hit_blocks, total_blocks)` under `phase`.
    /// Records with `total <= 0` are skipped; `hit` is clamped to `[0, total]`
    /// (a loader miscount must not push the rate above 100% or below 0%).
    pub fn add(&mut self, phase: &str, hit_blocks: i64, total_blocks: i64) {
        if total_blocks <= 0 {
            return;
        }
        let hit = hit_blocks.clamp(0, total_blocks);
        *self.hit_by_phase.entry(phase.to_string()).or_insert(0) += hit;
        *self.total_by_phase.entry(phase.to_string()).or_insert(0) += total_blocks;
    }

    /// Accumulate one record's optional loader metadata pair under `phase`.
    /// The oracle skips the turn when either field is absent; absent never
    /// becomes a zero miss.
    pub fn add_metadata(
        &mut self,
        phase: &str,
        hit_blocks: Option<i64>,
        total_blocks: Option<i64>,
    ) {
        if let (Some(hit), Some(total)) = (hit_blocks, total_blocks) {
            self.add(phase, hit, total);
        }
    }

    /// Merge one trace's pre-attributed phase totals from a folded supplement;
    /// the producer already applied the per-record clamp/skip rules. The clamp
    /// is re-applied defensively: a corrupt folded supplement must not yield a
    /// rate above 100% or below 0%. Non-positive totals stay absent.
    pub fn merge_phase_totals(&mut self, phase: &str, hit_blocks: i64, total_blocks: i64) {
        if total_blocks <= 0 {
            return;
        }
        let hit = hit_blocks.clamp(0, total_blocks);
        *self.hit_by_phase.entry(phase.to_string()).or_insert(0) += hit;
        *self.total_by_phase.entry(phase.to_string()).or_insert(0) += total_blocks;
    }

    /// Accumulated `(hit_blocks, total_blocks)` for `phase` (or all phases
    /// when `None`). `None` when no positive total was accumulated (Python
    /// returns no `MetricResult` there).
    pub fn block_counts(&self, phase: Option<&str>) -> Option<(i64, i64)> {
        let (hit, total) = match phase {
            None => (
                self.hit_by_phase.values().sum::<i64>(),
                self.total_by_phase.values().sum::<i64>(),
            ),
            Some(p) => (
                self.hit_by_phase.get(p).copied().unwrap_or(0),
                self.total_by_phase.get(p).copied().unwrap_or(0),
            ),
        };
        if total <= 0 { None } else { Some((hit, total)) }
    }
}

/// Count of records classified as context-overflow (Python
/// `ContextOverflowCountMetric`): counts records with `context_overflow == true`.
#[derive(Debug, Default)]
pub struct ContextOverflowCount {
    count: i64,
}

impl ContextOverflowCount {
    /// New zeroed counter.
    pub fn new() -> Self {
        Self::default()
    }

    /// Account one record; increments only when `context_overflow` is true.
    pub fn add(&mut self, context_overflow: bool) {
        if context_overflow {
            self.count += 1;
        }
    }

    /// The accumulated count.
    pub fn count(&self) -> i64 {
        self.count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_cache_counts_clamp_and_scope_by_phase() {
        let mut acc = TheoreticalPrefixCacheAccumulator::new();
        acc.add("warmup", 1, 2);
        acc.add("profiling", 3, 4);
        acc.add("profiling", 9, 4); // hit clamped to 4
        acc.add("profiling", 0, 0); // skipped (total 0)
        // profiling: 3 + 4 hits over 4 + 4 total.
        assert_eq!(acc.block_counts(Some("profiling")), Some((7, 8)));
        // warmup: 1 over 2.
        assert_eq!(acc.block_counts(Some("warmup")), Some((1, 2)));
        // all phases: 1+3+4 hits over 2+4+4 total.
        assert_eq!(acc.block_counts(None), Some((8, 10)));
        // unknown phase / no data.
        assert_eq!(acc.block_counts(Some("missing")), None);
    }

    #[test]
    fn prefix_cache_merge_phase_totals_sums_folded_traces() {
        let mut acc = TheoreticalPrefixCacheAccumulator::new();
        acc.merge_phase_totals("profiling", 3, 4);
        acc.merge_phase_totals("profiling", 4, 4);
        acc.merge_phase_totals("warmup", 1, 2);
        acc.merge_phase_totals("warmup", 0, 0); // skipped
        assert_eq!(acc.block_counts(Some("profiling")), Some((7, 8)));
        assert_eq!(acc.block_counts(Some("warmup")), Some((1, 2)));
        assert_eq!(acc.block_counts(None), Some((8, 10)));
    }

    #[test]
    fn prefix_cache_merge_phase_totals_reclamps_folded_totals() {
        // A corrupt folded supplement must not push the merged rate above
        // 100%: totals merge with the clamp re-applied.
        let mut acc = TheoreticalPrefixCacheAccumulator::new();
        acc.merge_phase_totals("profiling", 99, 4);
        assert_eq!(acc.block_counts(Some("profiling")), Some((4, 4)));
    }

    #[test]
    fn prefix_cache_rate_from_counts() {
        let mut acc = TheoreticalPrefixCacheAccumulator::new();
        acc.add("profiling", 30, 40);
        acc.add("warmup", 1, 10);
        let (hit, total) = acc.block_counts(Some("profiling")).unwrap();
        assert_eq!(100.0 * hit as f64 / total as f64, 75.0);
        let (hit, total) = acc.block_counts(None).unwrap();
        assert_eq!(100.0 * hit as f64 / total as f64, 62.0);
    }

    #[test]
    fn context_overflow_counts_true_only() {
        let mut c = ContextOverflowCount::new();
        c.add(true);
        c.add(false);
        c.add(true);
        assert_eq!(c.count(), 2);
    }
}
