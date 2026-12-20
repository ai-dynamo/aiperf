// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase-local branch counters, combined across independent pipelines and
//! projected into the run summary and per-phase bundles.
//!
//! Every concrete phase owns a fresh branch ledger (Python AIPerf builds one
//! `BranchOrchestrator` per `PhaseRunner`). Python AIPerf
//! (`records/records_manager.py:1683-1692, 1730-1747`) keys each published
//! snapshot by `(phase, phase_index)`, sums every
//! profiling instance into the run-level `branch_stats`, and gives each
//! per-phase bundle its own snapshot (`records_manager.py:2556`,
//! `exporters/exporter_manager.py:322`).

use std::collections::BTreeMap;

use aiperf_core::model::report::report_output::BranchStats;
use aiperf_workloads::timing::PhaseKind;
use anyhow::{Result, anyhow, ensure};

use aiperf_workloads::scheduling::phase_report::ScheduledPhaseReport;

/// Branch counters by execution phase index. Equal indices from independently
/// executed pipelines (worker shards) are disjoint and add.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PhaseBranchSnapshots {
    by_phase: BTreeMap<usize, (PhaseKind, BranchStats)>,
}

/// Add two snapshots field by field, failing on overflow instead of wrapping.
///
/// The overflow error names the field and `scope` (an execution phase, the run
/// summary, or a distributed worker group). The struct literal names every
/// field, so a new `BranchStats` counter fails to compile until it is summed.
pub(crate) fn checked_sum(
    left: BranchStats,
    right: BranchStats,
    scope: &str,
) -> Result<BranchStats> {
    macro_rules! add {
        ($field:ident) => {
            left.$field.checked_add(right.$field).ok_or_else(|| {
                anyhow!("branch counter {} overflow at {scope}", stringify!($field))
            })?
        };
    }
    Ok(BranchStats {
        children_spawned: add!(children_spawned),
        children_completed: add!(children_completed),
        children_errored: add!(children_errored),
        children_truncated: add!(children_truncated),
        children_delayed: add!(children_delayed),
        parents_suspended: add!(parents_suspended),
        parents_resumed: add!(parents_resumed),
        parents_failed_due_to_child_error: add!(parents_failed_due_to_child_error),
        joins_suppressed: add!(joins_suppressed),
        joins_abandoned: add!(joins_abandoned),
        graphs_admitted: add!(graphs_admitted),
        graphs_completed_to_end: add!(graphs_completed_to_end),
    })
}

impl PhaseBranchSnapshots {
    /// Collect every phase report that published a branch snapshot.
    ///
    /// A profiling snapshot without lifecycle identity fails instead of
    /// disappearing from the run summary. A warmup snapshot without identity
    /// cannot be placed in a per-phase bundle and never feeds the run summary,
    /// so it is skipped.
    pub fn from_reports(reports: &[ScheduledPhaseReport]) -> Result<Self> {
        let mut snapshots = Self::default();
        for report in reports {
            let Some(stats) = report.report.branch_stats else {
                continue;
            };
            let Some(identity) = report.stats.as_ref() else {
                ensure!(
                    report.kind != PhaseKind::Profiling,
                    "profiling branch snapshot is missing lifecycle phase identity"
                );
                continue;
            };
            ensure!(
                identity.kind == report.kind,
                "branch snapshot has inconsistent lifecycle phase role"
            );
            snapshots.add(identity.phase_index, report.kind, stats)?;
        }
        Ok(snapshots)
    }

    fn add(&mut self, phase_index: usize, kind: PhaseKind, stats: BranchStats) -> Result<()> {
        let combined = match self.by_phase.get(&phase_index) {
            Some((existing_kind, existing)) => {
                ensure!(
                    *existing_kind == kind,
                    "branch snapshots disagree on the role of execution phase {phase_index}"
                );
                checked_sum(*existing, stats, &format!("execution phase {phase_index}"))?
            }
            None => stats,
        };
        self.by_phase.insert(phase_index, (kind, combined));
        Ok(())
    }

    /// Fold another pipeline's snapshots in. Every addition is preflighted on a
    /// copy, so an overflow leaves `self` unchanged.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        let mut combined = self.clone();
        for (&phase_index, &(kind, stats)) in &other.by_phase {
            combined.add(phase_index, kind, stats)?;
        }
        *self = combined;
        Ok(())
    }

    /// One concrete phase's snapshot for its per-phase bundle, warmup included.
    pub fn phase(&self, phase_index: usize) -> Option<BranchStats> {
        self.by_phase.get(&phase_index).map(|(_, stats)| *stats)
    }

    /// The run-level profiling `branch_stats`: the sum over every profiling
    /// phase instance, never warmup. `None` when no profiling phase published
    /// counters.
    pub fn run_summary(&self) -> Result<Option<BranchStats>> {
        let mut profiling = self
            .by_phase
            .values()
            .filter(|(kind, _)| *kind == PhaseKind::Profiling)
            .map(|(_, stats)| *stats);
        let Some(first) = profiling.next() else {
            return Ok(None);
        };
        profiling
            .try_fold(first, |total, stats| {
                checked_sum(total, stats, "the profiling run summary")
            })
            .map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::execute::capture_service::processors::ScheduledShardOutcome;
    use std::rc::Rc;

    use aiperf_core::clock::SimClock;
    use aiperf_core::dispatch::turn::TurnToSend;
    use aiperf_core::model::exchange::dispatch::RequestObserver;
    use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
    use async_trait::async_trait;
    use {
        aiperf_workloads::timing::PhaseConfig, aiperf_workloads::timing::PhaseLifecycle,
        aiperf_workloads::timing::PhaseProgress, aiperf_workloads::timing::PhaseStats,
        aiperf_workloads::timing::StopConfig,
    };

    use aiperf_workloads::scheduling::scheduled::TurnDispatcher;

    struct NoDispatch;

    #[async_trait(?Send)]
    impl TurnDispatcher for NoDispatch {
        async fn dispatch_turn(
            &self,
            _: TurnToSend,
            _: &dyn RequestObserver,
            _: &dyn Fn(i64),
        ) -> Result<TurnDispatchOutcome> {
            anyhow::bail!("branch snapshot composition does not dispatch requests")
        }
    }

    fn report(index: usize, kind: PhaseKind, stats: Option<BranchStats>) -> ScheduledPhaseReport {
        let clock = Rc::new(SimClock::new());
        let mut config = PhaseConfig::new(format!("phase-{index}"), kind, StopConfig::default());
        config.phase_index = index;
        config.authored_phase_index = (kind == PhaseKind::Profiling).then_some(0);
        let lifecycle = PhaseLifecycle::new(clock.clone(), &config);
        let identity = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
        let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
            clock,
            0,
            Rc::new(NoDispatch),
            config.stop,
            false,
            match kind {
                PhaseKind::Warmup => aiperf_workloads::timing::Phase::Warmup,
                PhaseKind::Profiling => aiperf_workloads::timing::Phase::Profiling,
            },
        );
        let mut report = runtime.finish("snapshot-composition", None);
        report.branch_stats = stats;
        ScheduledPhaseReport {
            phase_id: config.id,
            kind,
            stats: Some(identity),
            report,
        }
    }

    fn spawned(value: u64) -> BranchStats {
        BranchStats {
            children_spawned: value,
            ..Default::default()
        }
    }

    fn snapshots(reports: &[ScheduledPhaseReport]) -> PhaseBranchSnapshots {
        PhaseBranchSnapshots::from_reports(reports).unwrap()
    }

    #[test]
    fn run_summary_sums_every_profiling_instance_and_ignores_warmup() {
        // Oracle `_aggregate_branch_stats(PROFILING)` sums all concrete
        // profiling instances; warmup never feeds the run-level object, and a
        // later supported zero does not replace an earlier nonzero.
        let reports = [
            report(8, PhaseKind::Profiling, None),
            report(4, PhaseKind::Profiling, Some(spawned(4))),
            report(9, PhaseKind::Warmup, Some(spawned(999))),
            report(1, PhaseKind::Profiling, Some(spawned(1))),
            report(10, PhaseKind::Profiling, Some(BranchStats::default())),
        ];
        assert_eq!(snapshots(&reports).run_summary().unwrap(), Some(spawned(5)));
    }

    #[test]
    fn absence_stays_absent() {
        assert_eq!(snapshots(&[]).run_summary().unwrap(), None);
        let warmup_only = snapshots(&[
            report(0, PhaseKind::Warmup, Some(BranchStats::default())),
            report(1, PhaseKind::Profiling, None),
        ]);
        assert_eq!(warmup_only.run_summary().unwrap(), None);
        assert_eq!(warmup_only.phase(1), None);
        assert_eq!(
            ScheduledShardOutcome::default().branch_stats,
            PhaseBranchSnapshots::default()
        );
        let outcome = aiperf_core::model::metrics::RunOutcome::default();
        let report =
            aiperf_core::model::metrics::NativeReport::from_outcome(&Default::default(), &outcome);
        assert_eq!(report.branch_stats, None);
        assert!(
            serde_json::to_value(report)
                .unwrap()
                .get("branch_stats")
                .is_none()
        );
    }

    #[test]
    fn per_phase_snapshots_include_warmup() {
        let snapshots = snapshots(&[
            report(0, PhaseKind::Warmup, Some(spawned(3))),
            report(1, PhaseKind::Profiling, Some(spawned(5))),
        ]);
        assert_eq!(snapshots.phase(0), Some(spawned(3)));
        assert_eq!(snapshots.phase(1), Some(spawned(5)));
        assert_eq!(snapshots.phase(2), None);
    }

    #[test]
    fn supported_snapshot_without_lifecycle_identity_fails_instead_of_disappearing() {
        let mut missing = report(1, PhaseKind::Profiling, Some(BranchStats::default()));
        missing.stats = None;
        assert!(
            PhaseBranchSnapshots::from_reports(&[missing])
                .unwrap_err()
                .to_string()
                .contains("missing lifecycle phase identity")
        );
        let mut warmup = report(0, PhaseKind::Warmup, Some(BranchStats::default()));
        warmup.stats = None;
        assert_eq!(snapshots(&[warmup]), PhaseBranchSnapshots::default());
    }

    #[test]
    fn shard_merge_adds_same_phase_and_does_not_erase_with_empty() {
        let all = BranchStats {
            children_spawned: 1,
            children_completed: 2,
            children_errored: 3,
            children_truncated: 4,
            children_delayed: 5,
            parents_suspended: 6,
            parents_resumed: 7,
            parents_failed_due_to_child_error: 8,
            joins_suppressed: 9,
            joins_abandoned: 12,
            graphs_admitted: 10,
            graphs_completed_to_end: 11,
        };
        let shard = || ScheduledShardOutcome {
            branch_stats: snapshots(&[
                report(0, PhaseKind::Warmup, Some(spawned(1))),
                report(5, PhaseKind::Profiling, Some(all)),
            ]),
            ..Default::default()
        };
        let mut combined = shard();
        combined.absorb(shard()).unwrap();
        combined.absorb(ScheduledShardOutcome::default()).unwrap();
        let doubled = BranchStats {
            children_spawned: 2,
            children_completed: 4,
            children_errored: 6,
            children_truncated: 8,
            children_delayed: 10,
            parents_suspended: 12,
            parents_resumed: 14,
            parents_failed_due_to_child_error: 16,
            joins_suppressed: 18,
            joins_abandoned: 24,
            graphs_admitted: 20,
            graphs_completed_to_end: 22,
        };
        assert_eq!(combined.branch_stats.phase(5), Some(doubled));
        assert_eq!(combined.branch_stats.phase(0), Some(spawned(2)));
        combined
            .absorb(ScheduledShardOutcome {
                branch_stats: snapshots(&[report(6, PhaseKind::Profiling, Some(spawned(3)))]),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            combined.branch_stats.run_summary().unwrap(),
            Some(BranchStats {
                children_spawned: 5,
                ..doubled
            })
        );
    }

    #[test]
    fn branch_counter_overflow_precedes_any_other_shard_mutation() {
        let max = snapshots(&[report(2, PhaseKind::Profiling, Some(spawned(u64::MAX)))]);
        let mut combined = ScheduledShardOutcome {
            branch_stats: max.clone(),
            ..Default::default()
        };
        let error = combined
            .absorb(ScheduledShardOutcome {
                branch_stats: snapshots(&[report(2, PhaseKind::Profiling, Some(spawned(1)))]),
                was_cancelled: true,
                has_warmup: true,
                ..Default::default()
            })
            .unwrap_err();
        assert!(error.to_string().contains("children_spawned overflow"));
        assert_eq!(combined.branch_stats, max);
        assert!(!combined.was_cancelled);
        assert!(!combined.has_warmup);
    }

    #[test]
    fn cross_phase_summary_overflow_fails_closed() {
        let snapshots = snapshots(&[
            report(1, PhaseKind::Profiling, Some(spawned(u64::MAX))),
            report(2, PhaseKind::Profiling, Some(spawned(1))),
        ]);
        assert!(
            snapshots
                .run_summary()
                .unwrap_err()
                .to_string()
                .contains("children_spawned overflow")
        );
    }
}
