// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native construction and execution of one resolved benchmark run.

pub(crate) mod compose_sidecars;
pub mod entrypoints;
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod integration_support;
pub mod sidecars;

// `pub`, not `pub(crate)`: `crate::distributed`'s controller derives its
// artifact upload allowlist and same-host concatenation set from this
// filename, so the collector shares the writer's constant instead of
// restating the artifact layout.

#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod plan_inputs_for_probe;

/// Run-level truncation early-end counters for [`aiperf_core::model::report::report_output::ReportSummary`].
///
/// The oracle publishes these from the profiling phase's aggregate
/// (`RecordsManager._truncation_early_end_counts`,
/// `records/records_manager.py`) and omits both fields
/// entirely when `end_conversation_on_truncation` is off, so the native fields
/// stay `None` rather than `Some(0)` in that case. The phase aggregate sums
/// every concrete tracker of the run's phase
/// (`records/records_tracker.py`), which is why the native
/// sum spans every profiling phase and excludes warmup.
///
/// A run that never enables the option cannot end a conversation early, so the
/// returned pair is `(None, None)` for it even if a phase somehow carried a
/// count.
pub(crate) fn truncation_early_end_counts(
    phases: &[aiperf_workloads::timing::PhaseStats],
    enabled: bool,
) -> (Option<u64>, Option<u64>) {
    if !enabled {
        return (None, None);
    }
    let mut conversations = 0u64;
    let mut turns = 0u64;
    for phase in phases
        .iter()
        .filter(|phase| phase.kind == aiperf_workloads::timing::PhaseKind::Profiling)
    {
        conversations = conversations.saturating_add(phase.sessions_ended_on_truncation);
        turns = turns.saturating_add(phase.turns_skipped_on_truncation);
    }
    (Some(conversations), Some(turns))
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use aiperf_core::clock::SimClock;
    use aiperf_workloads::timing::{
        PhaseConfig, PhaseKind, PhaseLifecycle, PhaseProgress, PhaseStats,
    };

    use super::truncation_early_end_counts;

    fn stats(name: &str, kind: PhaseKind, sessions: u64, turns: u64) -> PhaseStats {
        let config = PhaseConfig::new(name, kind, aiperf_workloads::timing::StopConfig::default());
        let lifecycle = PhaseLifecycle::new(Rc::new(SimClock::new()), &config);
        let mut stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
        stats.sessions_ended_on_truncation = sessions;
        stats.turns_skipped_on_truncation = turns;
        stats
    }

    #[test]
    fn truncation_counts_sum_profiling_phases_and_stay_absent_when_the_option_is_off() {
        let phases = vec![
            stats("warmup", PhaseKind::Warmup, 4, 9),
            stats("profiling-0", PhaseKind::Profiling, 2, 5),
            stats("profiling-1", PhaseKind::Profiling, 3, 7),
        ];
        assert_eq!(
            truncation_early_end_counts(&phases, true),
            (Some(5), Some(12)),
            "profiling phases sum; the warmup phase is excluded"
        );
        assert_eq!(
            truncation_early_end_counts(&phases, false),
            (None, None),
            "the oracle omits both fields when the option is off"
        );
    }

    #[test]
    fn truncation_counts_are_present_and_zero_when_the_option_is_on_with_no_early_end() {
        let phases = vec![stats("profiling-0", PhaseKind::Profiling, 0, 0)];
        assert_eq!(
            truncation_early_end_counts(&phases, true),
            (Some(0), Some(0)),
            "an enabled run publishes the counters even when nothing ended early"
        );
    }
}
