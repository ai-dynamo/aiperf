// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-run abort identity and profiling credit-progress stall policy.

use std::collections::BTreeMap;
use std::fmt::{Display, Formatter};

use super::{PhaseKind, PhaseStats};

/// Failure identity carried through cancellation and partial-result finalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunAbortReason {
    /// The profiling failure ratio exceeded the authored threshold.
    FailedRequestThreshold,
    /// Profiling credits remained in flight without any completion.
    ProgressStall,
}

impl RunAbortReason {
    /// External `ProfileCancelAbort.reason` value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FailedRequestThreshold => "failed_request_threshold",
            Self::ProgressStall => "progress_stall",
        }
    }
}

/// A latched whole-run failure with its user-facing diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunAbort {
    /// Machine-readable abort identity.
    pub reason: RunAbortReason,
    /// Diagnostic retained in the failed result and partial artifacts.
    pub detail: String,
}

impl Display for RunAbort {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.detail)
    }
}

/// Oracle-compatible watchdog settings, independent of progress publication cadence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgressStallConfig {
    /// No-completion budget in monotonic nanoseconds; zero disables judging.
    pub timeout_ns: i64,
    /// Watchdog tick interval in monotonic nanoseconds.
    pub check_interval_ns: i64,
}

impl Default for ProgressStallConfig {
    fn default() -> Self {
        Self {
            timeout_ns: (super::config::DEFAULT_PROGRESS_STALL_TIMEOUT_SECONDS * 1_000_000_000.0)
                as i64,
            check_interval_ns: (super::config::DEFAULT_PROGRESS_STALL_CHECK_INTERVAL_SECONDS
                * 1_000_000_000.0) as i64,
        }
    }
}

/// Minimal credit snapshot supplied by local or distributed aggregate owners.
#[derive(Clone, Copy, Debug)]
pub struct ProgressStallSnapshot {
    /// Authored profiling phase index.
    pub phase_index: usize,
    /// Aggregate terminal successful and failed credits, excluding cancellations.
    pub requests_completed: u64,
    /// Aggregate outstanding credits.
    pub in_flight_requests: u64,
}

/// One progress source's monotonic streamed-response chunk count.
///
/// The count is compared per source, never summed: a restarted worker's drop
/// must not cancel out another worker's gain, and an offsetting pair of
/// changes must still read as activity. The oracle keys this by worker id;
/// native keys it by whatever stable source identity the owner has (the
/// process-wide counter locally, the worker-group id when distributed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamProgressSample {
    /// Stable identity of the reporting source.
    pub source_id: u64,
    /// Lifetime-monotonic chunks that source has received.
    pub chunks_received: u64,
}

struct PhaseStallState {
    total: u64,
    since_ns: i64,
}

/// Judges the worst profiling phase from the latest credit-side snapshots.
///
/// Owners call this on the watchdog cadence, never on each completion. Sharded
/// owners supply aggregate snapshots, so a completion on any shard resets the
/// same phase clock. A virtual-clock owner must not schedule this watchdog.
pub struct ProgressStallWatchdog {
    config: ProgressStallConfig,
    phases: BTreeMap<usize, PhaseStallState>,
    last_stream_chunks: BTreeMap<u64, u64>,
    triggered: bool,
}

impl ProgressStallWatchdog {
    /// Construct an unarmed, untriggered judge.
    pub fn new(config: ProgressStallConfig) -> Self {
        Self {
            config,
            phases: BTreeMap::new(),
            last_stream_chunks: BTreeMap::new(),
            triggered: false,
        }
    }

    /// Reset clocks on progress or zero in-flight credits, then judge the worst
    /// phase. Only started profiling phases with a published snapshot qualify.
    pub fn check(
        &mut self,
        now_ns: i64,
        snapshots: &[PhaseStats],
        stream_progress: &[StreamProgressSample],
    ) -> Option<RunAbort> {
        let snapshots = snapshots
            .iter()
            .filter(|stats| stats.kind == PhaseKind::Profiling && stats.start_ns.is_some())
            .map(|stats| ProgressStallSnapshot {
                phase_index: stats.phase_index,
                requests_completed: stats.requests_completed,
                in_flight_requests: stats.in_flight_requests,
            })
            .collect::<Vec<_>>();
        self.check_aggregate(now_ns, &snapshots, stream_progress)
    }

    /// Whether any source's streamed-chunk count changed since the previous
    /// tick, updating the retained per-source counts when it did.
    ///
    /// A first sighting at zero is not activity, and a source that stops
    /// reporting keeps its last value so it never reads as activity on its
    /// own. Any change, including a drop from a restarted source, means the
    /// run is not frozen.
    fn stream_activity(&mut self, current: &[StreamProgressSample]) -> bool {
        let unchanged = current.iter().all(|sample| {
            self.last_stream_chunks
                .get(&sample.source_id)
                .copied()
                .unwrap_or(0)
                == sample.chunks_received
        });
        if unchanged {
            return false;
        }
        self.last_stream_chunks = current
            .iter()
            .map(|sample| (sample.source_id, sample.chunks_received))
            .collect();
        true
    }

    /// Judge already-armed profiling aggregate snapshots. Callers establish the
    /// profiling start and first credit snapshot before including a phase.
    ///
    /// `stream_progress` is process-wide, not attributable to a request or a
    /// phase, so any change resets every phase's clock. A request stuck
    /// alongside one that is still streaming is therefore caught once that
    /// streaming stops, not before.
    pub fn check_aggregate(
        &mut self,
        now_ns: i64,
        snapshots: &[ProgressStallSnapshot],
        stream_progress: &[StreamProgressSample],
    ) -> Option<RunAbort> {
        if self.triggered || self.config.timeout_ns == 0 {
            return None;
        }
        let streaming = self.stream_activity(stream_progress);
        let mut worst: Option<(&ProgressStallSnapshot, i64)> = None;
        for stats in snapshots {
            let Some(previous) = self.phases.get_mut(&stats.phase_index) else {
                self.phases.insert(
                    stats.phase_index,
                    PhaseStallState {
                        total: stats.requests_completed,
                        since_ns: now_ns,
                    },
                );
                continue;
            };
            if streaming
                || stats.in_flight_requests == 0
                || stats.requests_completed != previous.total
            {
                previous.total = stats.requests_completed;
                previous.since_ns = now_ns;
                continue;
            }
            let stalled_ns = now_ns.saturating_sub(previous.since_ns);
            if worst.is_none_or(|(_, longest)| stalled_ns > longest) {
                worst = Some((stats, stalled_ns));
            }
        }
        let (stats, stalled_ns) = worst?;
        let stalled_s = stalled_ns as f64 / 1e9;
        let in_flight = grouped(stats.in_flight_requests);
        let total = grouped(stats.requests_completed);
        let label = format!(" in phase {}", stats.phase_index);
        if stalled_ns < self.config.timeout_ns {
            if stalled_ns >= self.config.check_interval_ns {
                let timeout_s = self.config.timeout_ns as f64 / 1e9;
                tracing::warn!(
                    phase_index = stats.phase_index,
                    in_flight_requests = stats.in_flight_requests,
                    requests_completed = stats.requests_completed,
                    stalled_seconds = stalled_s,
                    timeout_seconds = timeout_s,
                    "{in_flight} request(s) in flight{label} with no completion or streamed response data for {stalled_s:.0}s ({total} completed so far). Failing at {timeout_s:.0}s (AIPERF_RECORD_PROGRESS_STALL_TIMEOUT=0 to wait indefinitely)."
                );
            }
            return None;
        }
        self.triggered = true;
        Some(RunAbort {
            reason: RunAbortReason::ProgressStall,
            detail: format!(
                "Benchmark stalled: {in_flight} request(s) in flight{label} with no completion or streamed response data for {stalled_s:.0}s ({total} completed). A request was dispatched but never returned, so the phase can never report complete. Set AIPERF_RECORD_PROGRESS_STALL_TIMEOUT=0 to disable this check."
            ),
        })
    }
}

/// Oracle-compatible completion-stall settings.
///
/// The oracle's `RecordsManager._watch_for_record_stall` arms this only on a
/// Kubernetes run, only after all credits complete, and measures time since the
/// last record arrived rather than total elapsed time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionStallConfig {
    /// Zero-record-progress budget in monotonic nanoseconds; zero disables judging.
    pub timeout_ns: i64,
    /// Watchdog tick interval in monotonic nanoseconds.
    pub check_interval_ns: i64,
}

impl Default for CompletionStallConfig {
    fn default() -> Self {
        Self {
            timeout_ns: (super::config::DEFAULT_COMPLETION_STALL_TIMEOUT_SECONDS * 1_000_000_000.0)
                as i64,
            check_interval_ns: (super::config::DEFAULT_COMPLETION_STALL_CHECK_INTERVAL_SECONDS
                * 1_000_000_000.0) as i64,
        }
    }
}

/// One latched completion stall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionStall {
    /// Run-wide folded profiling records when the stall fired.
    pub records_folded: u64,
    /// Run-wide expected records, when every reporting group supplied it.
    pub expected_records: Option<u64>,
    /// Time since the last record progress.
    pub stalled_ns: i64,
}

/// Judges zero record progress after credits complete.
///
/// Mirrors the oracle's `_watch_for_record_stall` timer exactly: the clock
/// starts on the first armed observation, resets on ANY change in the run-wide
/// folded-record count, and fires once the unchanged count has persisted for
/// the timeout. Elapsed time alone never fires it, so a legitimately slow final
/// aggregation is not cut short. Owners call this on the watchdog cadence, never
/// on each record.
pub struct CompletionStallWatchdog {
    config: CompletionStallConfig,
    last_total: Option<u64>,
    since_ns: Option<i64>,
    triggered: bool,
}

impl CompletionStallWatchdog {
    /// Construct an unarmed, untriggered judge.
    pub fn new(config: CompletionStallConfig) -> Self {
        Self {
            config,
            last_total: None,
            since_ns: None,
            triggered: false,
        }
    }

    /// Judge at `now_ns`.
    ///
    /// `armed` is the "credits complete" gate (Kubernetes only, profiling not
    /// already complete). `records_folded` is the run-wide cumulative folded
    /// profiling-record count; `None` means the controller has no complete
    /// progress signal yet and leaves the clock untouched.
    pub fn check(
        &mut self,
        now_ns: i64,
        armed: bool,
        records_folded: Option<u64>,
        expected_records: Option<u64>,
    ) -> Option<CompletionStall> {
        if self.triggered || self.config.timeout_ns == 0 || !armed {
            return None;
        }
        let total = records_folded?;
        match self.last_total {
            None => {
                self.last_total = Some(total);
                self.since_ns = Some(now_ns);
                return None;
            }
            Some(previous) if previous != total => {
                self.last_total = Some(total);
                self.since_ns = Some(now_ns);
                return None;
            }
            Some(_) => {}
        }
        let since_ns = self.since_ns?;
        let stalled_ns = now_ns.saturating_sub(since_ns);
        if stalled_ns < self.config.timeout_ns {
            return None;
        }
        self.triggered = true;
        Some(CompletionStall {
            records_folded: total,
            expected_records,
            stalled_ns,
        })
    }
}

impl CompletionStall {
    /// The oracle's loud degraded-finalize diagnostic.
    pub fn detail(&self) -> String {
        let stalled_s = self.stalled_ns as f64 / 1e9;
        let total = grouped(self.records_folded);
        match self.expected_records {
            Some(expected) => format!(
                "Record aggregation stalled at {total} of {} records for {stalled_s:.0}s after all credits completed",
                grouped(expected)
            ),
            None => format!(
                "Record aggregation stalled at {total} records for {stalled_s:.0}s after all credits completed"
            ),
        }
    }
}

/// Thousands-separated count matching the oracle's `f"{value:,}"` log
/// grouping.
pub(crate) fn grouped(value: u64) -> String {
    let text = value.to_string();
    let mut result = String::with_capacity(text.len() + text.len() / 3);
    for (index, character) in text.chars().enumerate() {
        if index > 0 && (text.len() - index).is_multiple_of(3) {
            result.push(',');
        }
        result.push(character);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::{PhaseConfig, PhaseLifecycle, PhaseProgress, StopConfig};
    use std::rc::Rc;

    fn snapshot(kind: PhaseKind, index: usize) -> PhaseStats {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let config = PhaseConfig::new("phase", kind, StopConfig::default()).with_phase_index(index);
        let mut lifecycle = PhaseLifecycle::new(clock, &config);
        lifecycle.start().unwrap();
        let mut stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
        stats.requests_sent = 1;
        stats.in_flight_requests = 1;
        stats
    }

    fn watchdog() -> ProgressStallWatchdog {
        ProgressStallWatchdog::new(ProgressStallConfig {
            timeout_ns: 5_000_000_000,
            check_interval_ns: 1_000_000_000,
        })
    }

    #[test]
    fn stall_disabled_unstarted_and_warmup_never_arm() {
        let mut disabled = ProgressStallWatchdog::new(ProgressStallConfig {
            timeout_ns: 0,
            ..ProgressStallConfig::default()
        });
        let profiling = snapshot(PhaseKind::Profiling, 0);
        assert!(
            disabled
                .check(0, std::slice::from_ref(&profiling), &[])
                .is_none()
        );
        assert!(
            disabled
                .check(i64::MAX, std::slice::from_ref(&profiling), &[])
                .is_none()
        );
        let mut gate = watchdog();
        let mut unstarted = profiling;
        unstarted.start_ns = None;
        for now in [0, 10_000_000_000] {
            assert!(
                gate.check(
                    now,
                    &[unstarted.clone(), snapshot(PhaseKind::Warmup, 1)],
                    &[]
                )
                .is_none()
            );
        }
    }

    #[test]
    fn stall_resets_on_completion_and_zero_inflight_and_latches_once() {
        let mut gate = watchdog();
        let mut stats = snapshot(PhaseKind::Profiling, 0);
        assert!(gate.check(0, &[stats.clone()], &[]).is_none());
        stats.requests_completed = 1;
        assert!(gate.check(4_000_000_000, &[stats.clone()], &[]).is_none());
        stats.in_flight_requests = 0;
        assert!(gate.check(8_000_000_000, &[stats.clone()], &[]).is_none());
        stats.in_flight_requests = 1;
        assert!(gate.check(12_000_000_000, &[stats.clone()], &[]).is_none());
        let abort = gate.check(13_000_000_000, &[stats.clone()], &[]).unwrap();
        assert_eq!(abort.reason, RunAbortReason::ProgressStall);
        assert!(
            abort
                .detail
                .contains("no completion or streamed response data for 5s (1 completed)")
        );
        assert!(gate.check(20_000_000_000, &[stats], &[]).is_none());
    }

    #[test]
    fn successor_progress_does_not_mask_retained_force_completed_predecessor() {
        let mut gate = watchdog();
        let mut predecessor = snapshot(PhaseKind::Profiling, 0);
        predecessor.state = super::super::PhaseState::Complete;
        predecessor.forced_completion = true;
        let mut successor = snapshot(PhaseKind::Profiling, 1);
        assert!(
            gate.check(0, &[predecessor.clone(), successor.clone()], &[])
                .is_none()
        );
        successor.requests_completed = 5;
        let abort = gate
            .check(5_000_000_000, &[predecessor, successor], &[])
            .unwrap();
        assert!(abort.detail.contains("in phase 0"));
    }

    fn sample(source_id: u64, chunks_received: u64) -> StreamProgressSample {
        StreamProgressSample {
            source_id,
            chunks_received,
        }
    }

    #[test]
    fn streaming_activity_defers_the_stall_until_it_stops() {
        let mut gate = watchdog();
        let stats = snapshot(PhaseKind::Profiling, 0);
        assert!(
            gate.check(0, std::slice::from_ref(&stats), &[sample(0, 0)])
                .is_none()
        );
        // Streaming keeps resetting the clock well past the 5s budget.
        for (now, chunks) in [(4, 10), (8, 20), (12, 30), (16, 40)] {
            assert!(
                gate.check(
                    now * 1_000_000_000,
                    std::slice::from_ref(&stats),
                    &[sample(0, chunks)]
                )
                .is_none()
            );
        }
        // Once streaming stops, the stall fires one timeout later.
        assert!(
            gate.check(
                20_000_000_000,
                std::slice::from_ref(&stats),
                &[sample(0, 40)]
            )
            .is_none()
        );
        let abort = gate
            .check(21_000_000_000, &[stats], &[sample(0, 40)])
            .unwrap();
        assert_eq!(abort.reason, RunAbortReason::ProgressStall);
    }

    #[test]
    fn first_zero_sighting_and_silent_source_are_not_activity() {
        let mut gate = watchdog();
        let stats = snapshot(PhaseKind::Profiling, 0);
        // A source's first sighting at zero is not activity.
        assert!(
            gate.check(0, std::slice::from_ref(&stats), &[sample(0, 0)])
                .is_none()
        );
        // A source that stops reporting keeps its last value and never reads
        // as activity on its own.
        assert!(
            gate.check(4_000_000_000, std::slice::from_ref(&stats), &[])
                .is_none()
        );
        let abort = gate.check(5_000_000_000, &[stats], &[]).unwrap();
        assert_eq!(abort.reason, RunAbortReason::ProgressStall);
    }

    #[test]
    fn offsetting_and_dropping_source_counts_are_activity() {
        // (10,0) -> (5,5) has an equal sum but is still activity.
        let mut gate = watchdog();
        let stats = snapshot(PhaseKind::Profiling, 0);
        assert!(
            gate.check(
                0,
                std::slice::from_ref(&stats),
                &[sample(0, 10), sample(1, 0)]
            )
            .is_none()
        );
        assert!(
            gate.check(
                4_000_000_000,
                std::slice::from_ref(&stats),
                &[sample(0, 5), sample(1, 5)]
            )
            .is_none()
        );
        // A restarted source's counter drop is activity too.
        assert!(
            gate.check(
                8_000_000_000,
                std::slice::from_ref(&stats),
                &[sample(0, 1), sample(1, 5)]
            )
            .is_none()
        );
        // With no change since the last tick, the stall fires on the budget.
        let abort = gate
            .check(13_000_000_000, &[stats], &[sample(0, 1), sample(1, 5)])
            .unwrap();
        assert_eq!(abort.reason, RunAbortReason::ProgressStall);
    }

    #[test]
    fn streaming_does_not_mask_a_phase_that_never_started() {
        let mut gate = watchdog();
        let mut unstarted = snapshot(PhaseKind::Profiling, 0);
        unstarted.start_ns = None;
        for (now, chunks) in [(0, 0), (10, 5)] {
            assert!(
                gate.check(
                    now * 1_000_000_000,
                    &[unstarted.clone()],
                    &[sample(0, chunks)]
                )
                .is_none()
            );
        }
    }

    fn completion_watchdog() -> CompletionStallWatchdog {
        CompletionStallWatchdog::new(CompletionStallConfig {
            timeout_ns: 5_000_000_000,
            check_interval_ns: 1_000_000_000,
        })
    }

    #[test]
    fn completion_stall_disabled_at_zero_never_fires() {
        let mut disabled = CompletionStallWatchdog::new(CompletionStallConfig {
            timeout_ns: 0,
            ..CompletionStallConfig::default()
        });
        for now in [0, 10_000_000_000, i64::MAX] {
            assert!(disabled.check(now, true, Some(7), Some(9)).is_none());
        }
    }

    #[test]
    fn completion_stall_requires_arming() {
        let mut gate = completion_watchdog();
        // Unarmed observations never start or advance the clock.
        for now in [0, 10_000_000_000, 20_000_000_000] {
            assert!(gate.check(now, false, Some(7), Some(9)).is_none());
        }
        // Arming starts the clock at the first observation.
        assert!(gate.check(20_000_000_000, true, Some(7), Some(9)).is_none());
        assert!(
            gate.check(24_000_000_000, true, Some(7), Some(9)).is_none(),
            "less than the timeout must not fire"
        );
        let stall = gate.check(25_000_000_000, true, Some(7), Some(9)).unwrap();
        assert_eq!(stall.records_folded, 7);
        assert_eq!(stall.expected_records, Some(9));
        assert_eq!(stall.stalled_ns, 5_000_000_000);
        assert!(stall.detail().contains("7 of 9 records"));
        assert!(
            stall
                .detail()
                .contains("for 5s after all credits completed")
        );
        // Latched: a second call never re-fires.
        assert!(gate.check(60_000_000_000, true, Some(7), Some(9)).is_none());
    }

    #[test]
    fn completion_stall_clock_resets_on_any_record_progress() {
        let mut gate = completion_watchdog();
        assert!(gate.check(0, true, Some(7), None).is_none());
        // Progress at 4s resets the clock; the timeout is measured from there.
        assert!(gate.check(4_000_000_000, true, Some(8), None).is_none());
        assert!(gate.check(8_000_000_000, true, Some(8), None).is_none());
        let stall = gate.check(9_000_000_000, true, Some(8), None).unwrap();
        assert_eq!(stall.stalled_ns, 5_000_000_000);
        assert!(stall.detail().contains("8 records"));
        assert!(
            !stall.detail().contains(" of "),
            "unknown expected is omitted"
        );
    }

    #[test]
    fn completion_stall_without_a_progress_signal_never_fires() {
        let mut gate = completion_watchdog();
        for now in [0, 10_000_000_000, i64::MAX] {
            assert!(gate.check(now, true, None, None).is_none());
        }
    }
}
