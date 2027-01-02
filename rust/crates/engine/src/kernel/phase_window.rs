// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wall-clock phase windows recovered from phase statistics and merged across shards.

use aiperf_core::protocol::protocol_dto::{PhaseRoleSpec, PhaseSpec};

/// A phase's lifecycle window in the metric store's time base: the oracle's
/// `ExportContext(start_ns=stats.start_ns, end_ns=stats.requests_end_ns)`
/// (`records/records_manager.py`), which bounds the time-weighted sweep
/// metrics and the benchmark duration. Unknown bounds fall back to the
/// records' own extent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseWindow {
    pub start_ns: Option<i64>,
    pub requests_end_ns: Option<i64>,
}

impl PhaseWindow {
    /// Both bounds, when both are known.
    #[cfg(feature = "distributed")]
    pub fn bounds(self) -> Option<(i64, i64)> {
        self.start_ns.zip(self.requests_end_ns)
    }

    /// Widen to cover `other`: earliest start, latest requests end. An open
    /// bound on either side stays open.
    pub fn union(self, other: Self) -> Self {
        let widen = |left: Option<i64>, right: Option<i64>, pick: fn(i64, i64) -> i64| {
            left.zip(right).map(|(left, right)| pick(left, right))
        };
        Self {
            start_ns: widen(self.start_ns, other.start_ns, i64::min),
            requests_end_ns: widen(self.requests_end_ns, other.requests_end_ns, i64::max),
        }
    }
}

/// One configured phase's lifecycle window, keyed by its configured index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseWindowFact {
    pub phase_index: usize,
    /// Stable configured phase identifier (the authored phase name).
    pub phase_id: String,
    pub is_profiling: bool,
    pub window: PhaseWindow,
    /// Issuance-closed instant on the window's time base, carried so the
    /// terminal lifecycle carrier can ship it for acceptance-side causality
    /// validation. Never rendered into a phase manifest.
    pub sent_end_ns: Option<i64>,
    /// Whether the phase was cancelled (on any shard).
    pub was_cancelled: bool,
}

impl PhaseWindowFact {
    /// Rebase raw-clock bounds onto the metric store's run-origin time base.
    pub fn relative_to(self, origin_ns: i64) -> Self {
        Self {
            window: PhaseWindow {
                start_ns: self.window.start_ns.map(|ns| ns.saturating_sub(origin_ns)),
                requests_end_ns: self
                    .window
                    .requests_end_ns
                    .map(|ns| ns.saturating_sub(origin_ns)),
            },
            sent_end_ns: self.sent_end_ns.map(|ns| ns.saturating_sub(origin_ns)),
            ..self
        }
    }

    /// Project a phase's final lifecycle snapshot.
    pub fn from_stats(stats: &aiperf_workloads::timing::PhaseStats) -> Self {
        Self {
            phase_index: stats.phase_index,
            phase_id: stats.phase_id.clone(),
            is_profiling: stats.kind == aiperf_workloads::timing::PhaseKind::Profiling,
            window: PhaseWindow {
                start_ns: stats.start_ns,
                requests_end_ns: stats.requests_end_ns,
            },
            sent_end_ns: stats.sent_end_ns,
            was_cancelled: stats.was_cancelled,
        }
    }
}

/// Merge per-shard phase windows: every shard runs every phase on the shared
/// clock anchor, so one phase's window is the union of its shards'.
pub fn merge_phase_window_facts(into: &mut Vec<PhaseWindowFact>, other: Vec<PhaseWindowFact>) {
    for fact in other {
        match into
            .iter_mut()
            .find(|existing| existing.phase_index == fact.phase_index)
        {
            Some(existing) => {
                existing.window = existing.window.union(fact.window);
                // Issuance closes for the phase when every started shard's
                // issuance has closed; an open shard keeps it unknown, exactly
                // like the drain end's union.
                existing.sent_end_ns = existing
                    .sent_end_ns
                    .zip(fact.sent_end_ns)
                    .map(|(left, right)| left.max(right));
                existing.was_cancelled |= fact.was_cancelled;
            }
            None => into.push(fact),
        }
    }
}

/// The run's profiling window across every profiling-role phase.
pub fn profiling_window(facts: &[PhaseWindowFact]) -> PhaseWindow {
    facts
        .iter()
        .filter(|fact| fact.is_profiling)
        .map(|fact| fact.window)
        .reduce(crate::kernel::phase_window::PhaseWindow::union)
        .unwrap_or_default()
}

/// The run's warmup window across every warmup-role phase.
pub fn warmup_window(facts: &[PhaseWindowFact]) -> PhaseWindow {
    facts
        .iter()
        .filter(|fact| !fact.is_profiling)
        .map(|fact| fact.window)
        .reduce(crate::kernel::phase_window::PhaseWindow::union)
        .unwrap_or_default()
}

/// The oracle's multi-phase rate denominator: the SUM of each profiling phase's
/// own active duration, excluding the idle gaps between phases.
///
/// `records_manager._adjust_multi_phase_aggregate_rates` overrides the aggregate
/// summary's `benchmark_duration` and every rate over
/// `_phase_active_duration_ns`, which sums `requests_end_ns - start_ns` across
/// the concrete phase instances. The union window this module otherwise returns
/// includes the gaps between sequentially executed phases, so a multi-phase run
/// that divided by it would under-report throughput.
///
/// The gate is the CONFIGURED phase-kind count, not the observed one: the
/// oracle's `_has_multiple_phase_instances` counts `cfg.phases` by kind, so a
/// run that configured two profiling phases but was cancelled during the first
/// still takes the override. The sum itself covers only the phases that
/// actually ran and reported both bounds — an unstarted or unknown-bounded
/// phase contributes nothing, exactly like `_phase_active_duration_ns`.
///
/// Returns `None` unless the run configured more than one profiling phase and
/// at least one observed phase has a positive lifecycle duration, matching the
/// oracle's `if not duration_ns: return` and leaving the single-phase case
/// exactly as it was.
pub fn profiling_active_duration_ns(
    facts: &[PhaseWindowFact],
    phases: &[PhaseSpec],
) -> Option<i64> {
    active_duration_ns(facts, phases, true)
}

/// The warmup counterpart of [`profiling_active_duration_ns`]: the SUM of each
/// warmup phase's own active duration, gated on more than one CONFIGURED warmup
/// phase.
pub fn warmup_active_duration_ns(facts: &[PhaseWindowFact], phases: &[PhaseSpec]) -> Option<i64> {
    active_duration_ns(facts, phases, false)
}

fn active_duration_ns(
    facts: &[PhaseWindowFact],
    phases: &[PhaseSpec],
    is_profiling: bool,
) -> Option<i64> {
    let configured = phases
        .iter()
        .filter(|phase| {
            (phase.common().semantic_role() == PhaseRoleSpec::Profiling) == is_profiling
        })
        .count();
    if configured <= 1 {
        return None;
    }
    let mut total = 0i64;
    for fact in facts
        .iter()
        .filter(|fact| fact.is_profiling == is_profiling)
    {
        let (Some(start), Some(end)) = (fact.window.start_ns, fact.window.requests_end_ns) else {
            continue;
        };
        let duration = end.saturating_sub(start);
        if duration > 0 {
            total = total.saturating_add(duration);
        }
    }
    (total > 0).then_some(total)
}
