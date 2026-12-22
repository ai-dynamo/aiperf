// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A non-blocking, coalescing hand-off from protocol readers to the render thread.
//!
//! Producers (the event reader and stderr capture) only take a short mutex to
//! replace the latest value of each stream; they never touch the terminal, so a
//! blocked TTY cannot stall protocol drainage. Logs, and the sweep lifecycle with adaptive windows (one
//! shared queue, so a window stays with its run), are the ordered streams;
//! both are bounded.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Mutex, PoisonError};

use crate::tui::adaptive::model::MeasurementWindow;
use crate::tui::eval::model::{EvalEvent, TrialRowLocation};
use crate::tui::model::{
    GpuBlock, LogRecord, MAX_MEMORY_GROUPS, MemoryFrame, MetricRow, PhaseKind, PhaseStats,
    WorkerRow, WorkerStatus,
};
use crate::tui::panels::logs::MAX_LOG_LINES;
use crate::tui::shell::Shell;
use crate::tui::sweep::model::SweepEvent;

/// Ordered history events kept at most between frames (a sweep emits a
/// handful per run; an adaptive phase one window per assessment period).
const MAX_HISTORY_EVENTS: usize = 4096;

/// One ordered history event: sweep lifecycle and adaptive windows share a
/// queue so a window always lands under the run that was current when it
/// arrived, even when a frame is late across a run boundary.
#[derive(Debug)]
enum HistoryEvent {
    Sweep(SweepEvent),
    Adaptive(Box<MeasurementWindow>),
    Eval(Box<EvalEvent>),
}

/// The identity an evaluation event coalesces on: a cumulative sample replaces
/// the one still queued for the same trial, and an image-progress sample
/// replaces the one still queued.
///
/// Only these two carry a key. Every other evaluation event is queued as its
/// own entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum EvalCoalesceKey {
    Activity(TrialRowLocation),
    Images,
}

fn eval_coalesce_key(event: &EvalEvent) -> Option<EvalCoalesceKey> {
    match event {
        EvalEvent::Activity(at, _) => Some(EvalCoalesceKey::Activity(*at)),
        EvalEvent::Images(_) => Some(EvalCoalesceKey::Images),
        _ => None,
    }
}

/// Everything received since the last frame; latest-wins per stream.
#[derive(Debug, Default)]
struct Pending {
    warmup: Option<(PhaseStats, i64)>,
    profiling: Option<(PhaseStats, i64)>,
    records: Option<(PhaseStats, i64)>,
    metrics: Option<Vec<MetricRow>>,
    workers: Vec<WorkerRow>,
    worker_summary: Option<Vec<WorkerStatus>>,
    telemetry: Option<Vec<GpuBlock>>,
    telemetry_unavailable: Option<String>,
    memory: BTreeMap<Option<u32>, MemoryFrame>,
    dropped_memory_reports: u64,
    logs: VecDeque<LogRecord>,
    is_cancel_requested: bool,
    is_run_finished: bool,
    history: VecDeque<HistoryEvent>,
    /// Where each coalescing key's queued event currently sits in `history`.
    ///
    /// At most one queued event carries a given key, so a cumulative sample
    /// finds its slot directly instead of scanning the whole queue. Slots are
    /// kept in step with the queue by [`Pending::push_history`], the only
    /// operation that shifts them.
    coalesce_slots: BTreeMap<EvalCoalesceKey, usize>,
    /// History events dropped by the bound since the last frame.
    dropped_history: usize,
}

impl Pending {
    /// Queue `event`. At the bound the oldest adaptive window (or coalescable
    /// evaluation sample) is dropped; sweep and evaluation lifecycle events
    /// never are (later ones index into the plan and the cells added before
    /// them), and they are few per run.
    fn push_history(&mut self, event: HistoryEvent) {
        if self.history.len() >= MAX_HISTORY_EVENTS {
            let oldest_window = self.history.iter().position(|event| match event {
                HistoryEvent::Adaptive(_) => true,
                HistoryEvent::Eval(event) => event.is_coalescable(),
                HistoryEvent::Sweep(_) => false,
            });
            if let Some(index) = oldest_window {
                self.history.remove(index);
                self.dropped_history += 1;
                // Removing an entry shifts every later slot down by one, and
                // retires the key of the entry that left.
                self.coalesce_slots.retain(|_, slot| *slot != index);
                for slot in self.coalesce_slots.values_mut() {
                    if *slot > index {
                        *slot -= 1;
                    }
                }
            }
        }
        if let HistoryEvent::Eval(queued) = &event
            && let Some(key) = eval_coalesce_key(queued)
        {
            self.coalesce_slots.insert(key, self.history.len());
        }
        self.history.push_back(event);
    }

    /// Queue one evaluation event, replacing the one still queued under the
    /// same coalescing key when there is one.
    ///
    /// A cumulative sample supersedes the queued one for the same trial (or
    /// the queued image progress) in place: it cannot precede that trial's
    /// start nor follow its finish (the host delivers in translation order),
    /// so order is kept and samples stay bounded by the live trials.
    fn push_eval(&mut self, event: EvalEvent) {
        if let Some(key) = eval_coalesce_key(&event)
            && let Some(&slot) = self.coalesce_slots.get(&key)
        {
            self.history[slot] = HistoryEvent::Eval(Box::new(event));
            return;
        }
        self.push_history(HistoryEvent::Eval(Box::new(event)));
    }

    /// Forget the previous run's latest values (a new run is starting).
    fn clear_run_streams(&mut self) {
        self.warmup = None;
        self.profiling = None;
        self.records = None;
        self.metrics = None;
        self.workers.clear();
        self.worker_summary = None;
        self.telemetry = None;
        self.telemetry_unavailable = None;
        self.memory.clear();
        self.dropped_memory_reports = 0;
        self.is_run_finished = false;
    }
}

/// Shared inbox between producers and the render thread.
#[derive(Debug, Default)]
pub struct Inbox {
    pending: Mutex<Pending>,
    closed: std::sync::atomic::AtomicBool,
}

impl Inbox {
    /// The render thread has exited; nothing will drain this inbox again.
    pub fn close(&self) {
        self.closed
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether the render thread has exited.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.closed.load(std::sync::atomic::Ordering::Acquire)
    }

    fn with(&self, f: impl FnOnce(&mut Pending)) {
        // A panicked producer must not take the dashboard down with it.
        let mut guard = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        // The closed check is INSIDE the pending lock, so a write is atomic
        // with publication: a producer resumed after the render thread's exit
        // (a presentation task that was in flight at release) cannot write a
        // finished trial's state into the inbox a later trial reuses.
        if self.closed.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        f(&mut guard);
    }

    /// Latest phase progress.
    pub fn phase(&self, kind: PhaseKind, stats: PhaseStats, now_ns: i64) {
        self.with(|p| match kind {
            PhaseKind::Warmup => p.warmup = Some((stats, now_ns)),
            PhaseKind::Profiling => p.profiling = Some((stats, now_ns)),
        });
    }

    /// Latest records progress.
    pub fn records(&self, stats: PhaseStats, now_ns: i64) {
        self.with(|p| p.records = Some((stats, now_ns)));
    }

    /// Latest metric rows.
    pub fn metrics(&self, rows: Vec<MetricRow>) {
        self.with(|p| p.metrics = Some(rows));
    }

    /// Latest worker rows (upserted by id on the render thread).
    pub fn workers(&self, rows: Vec<WorkerRow>, summary: Vec<WorkerStatus>) {
        self.with(|p| {
            for row in rows {
                match p.workers.iter_mut().find(|w| w.worker_id == row.worker_id) {
                    Some(slot) => *slot = row,
                    None => p.workers.push(row),
                }
            }
            p.worker_summary = Some(summary);
        });
    }

    /// Latest GPU telemetry.
    pub fn telemetry(&self, blocks: Vec<GpuBlock>) {
        self.with(|p| p.telemetry = Some(blocks));
    }

    /// Live telemetry could not be enabled.
    pub fn telemetry_unavailable(&self, reason: String) {
        self.with(|p| p.telemetry_unavailable = Some(reason));
    }

    /// Highest-revision whole inventory per group; local and remote scopes stay independent.
    pub fn memory_inventory(&self, frame: MemoryFrame) {
        self.with(|p| {
            let key = frame.worker_group_id;
            if p.memory
                .get(&key)
                .is_some_and(|current| current.revision > frame.revision)
            {
                return;
            }
            if p.memory.len() >= MAX_MEMORY_GROUPS && !p.memory.contains_key(&key) {
                p.dropped_memory_reports = p.dropped_memory_reports.saturating_add(1);
                return;
            }
            p.memory.insert(key, frame);
        });
    }

    /// One log record (bounded; the oldest drop first, as in the viewer).
    pub fn log(&self, record: LogRecord) {
        self.with(|p| {
            if p.logs.len() == MAX_LOG_LINES {
                p.logs.pop_front();
            }
            p.logs.push_back(record);
        });
    }

    /// A cancel was requested outside the dashboard (for example SIGINT).
    pub fn cancel_requested(&self) {
        self.with(|p| p.is_cancel_requested = true);
    }

    /// The benchmark finished cancelling or completing.
    pub fn run_finished(&self) {
        self.with(|p| p.is_run_finished = true);
    }

    /// A sweep lifecycle event (ordered). A starting run drops values still
    /// pending from the previous run; the run page does not show them.
    pub fn sweep(&self, event: SweepEvent) {
        self.with(|p| {
            if matches!(event, SweepEvent::RunStarted(_)) {
                p.clear_run_streams();
            }
            p.push_history(HistoryEvent::Sweep(event));
        });
    }

    /// One completed adaptive measurement window (ordered with the sweep
    /// lifecycle).
    pub fn adaptive_window(&self, window: MeasurementWindow) {
        self.with(|p| p.push_history(HistoryEvent::Adaptive(Box::new(window))));
    }

    /// One evaluation event (ordered). A cumulative sample replaces the one
    /// still queued for the same trial (or the queued image progress) in
    /// place: it supersedes it, and it cannot precede that trial's start
    /// nor follow its finish (the host delivers in translation order), so
    /// order is kept and samples stay bounded by the live trials.
    pub fn eval(&self, event: EvalEvent) {
        self.with(|p| p.push_eval(event));
    }

    /// Move everything pending into `shell`: history events in order first, then
    /// the run streams in arrival-independent, oracle order.
    pub fn drain_into(&self, shell: &mut Shell, mono: f64) {
        let pending = {
            let mut guard = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::take(&mut *guard)
        };
        for event in pending.history {
            match event {
                HistoryEvent::Sweep(event) => shell.on_sweep_event(event, mono),
                HistoryEvent::Adaptive(window) => shell.on_adaptive_window(*window),
                HistoryEvent::Eval(event) => shell.on_eval_event(*event, mono),
            }
        }
        if pending.dropped_history > 0 {
            shell.notify(
                Some("Display Fell Behind"),
                format!(
                    "{} sweep/adaptive/evaluation updates were dropped while the screen caught up",
                    pending.dropped_history
                ),
                crate::tui::chrome::toast::Severity::Warning,
                mono,
            );
        }
        let dashboard = shell.run_mut();
        if let Some((stats, now)) = pending.warmup {
            dashboard.on_phase_progress(PhaseKind::Warmup, stats, now);
        }
        if let Some((stats, now)) = pending.profiling {
            dashboard.on_phase_progress(PhaseKind::Profiling, stats, now);
        }
        if let Some((stats, now)) = pending.records {
            dashboard.on_records_progress(stats, now);
        }
        if let Some(rows) = pending.metrics {
            dashboard.on_realtime_metrics(rows);
        }
        for row in pending.workers {
            dashboard.on_worker_update(row);
        }
        if let Some(summary) = pending.worker_summary {
            dashboard.on_worker_status_summary(summary);
        }
        if let Some(blocks) = pending.telemetry {
            dashboard.on_gpu_telemetry(blocks);
        }
        if let Some(reason) = pending.telemetry_unavailable {
            dashboard.on_gpu_telemetry_unavailable(&reason);
        }
        for frame in pending.memory.into_values() {
            dashboard.on_memory_inventory(frame, mono);
        }
        dashboard.on_memory_reports_dropped(pending.dropped_memory_reports);
        for record in pending.logs {
            shell.on_log(record);
        }
        if pending.is_cancel_requested {
            shell.on_cancel_requested(mono);
        }
        if pending.is_run_finished {
            shell.run_mut().on_run_finished();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::adaptive::model::Verdict;
    use crate::tui::adaptive::state::tests::window;
    use crate::tui::sweep::model::RunStart;
    use crate::tui::sweep::state::tests::plan;

    fn memory(group: Option<u32>, revision: u64) -> MemoryFrame {
        MemoryFrame {
            worker_group_id: group,
            revision,
            point: crate::tui::model::MemoryInventoryPoint::Admission,
            observed_at_ns: 1_000_000_000,
            coverage: crate::tui::model::MemoryCoverage::default(),
            subjects: vec![],
            omitted_scopes: 0,
            detail_artifact: None,
        }
    }

    #[test]
    fn memory_frames_coalesce_within_group_and_clear_at_run_boundary() {
        let inbox = Inbox::default();
        inbox.memory_inventory(memory(None, 1));
        inbox.memory_inventory(memory(Some(0), 1));
        inbox.memory_inventory(memory(Some(1), 1));
        inbox.memory_inventory(memory(Some(0), 2));
        {
            let pending = inbox.pending.lock().expect("pending");
            assert_eq!(pending.memory.len(), 3);
            assert_eq!(pending.memory[&None].revision, 1);
            assert_eq!(pending.memory[&Some(0)].revision, 2);
            assert_eq!(pending.memory[&Some(1)].revision, 1);
        }
        inbox.sweep(SweepEvent::RunStarted(RunStart {
            cell: 0,
            trial: 0,
            is_realtime_dashboard_mode: false,
        }));
        assert!(inbox.pending.lock().expect("pending").memory.is_empty());
    }

    #[test]
    fn memory_inbox_ignores_stale_revisions_within_each_group() {
        let inbox = Inbox::default();
        for group in [None, Some(0), Some(1)] {
            inbox.memory_inventory(memory(group, 4));
            inbox.memory_inventory(memory(group, 2));
        }
        {
            let pending = inbox.pending.lock().expect("pending");
            assert_eq!(pending.memory.len(), 3);
            assert!(pending.memory.values().all(|frame| frame.revision == 4));
            assert_eq!(pending.dropped_memory_reports, 0);
        }
        // Equal revisions retain deterministic last-arrival behavior.
        let mut repeated = memory(Some(0), 4);
        repeated.observed_at_ns = 2_000_000_000;
        inbox.memory_inventory(repeated.clone());
        assert_eq!(
            inbox.pending.lock().expect("pending").memory[&Some(0)],
            repeated
        );
    }

    #[test]
    fn memory_group_bound_is_explicit_and_existing_groups_still_update() {
        let inbox = Inbox::default();
        for group in 0..u32::try_from(MAX_MEMORY_GROUPS).expect("small limit") {
            inbox.memory_inventory(memory(Some(group), 1));
        }
        inbox.memory_inventory(memory(None, 1));
        inbox.memory_inventory(memory(Some(0), 2));
        let pending = inbox.pending.lock().expect("pending");
        assert_eq!(pending.memory.len(), MAX_MEMORY_GROUPS);
        assert_eq!(pending.dropped_memory_reports, 1);
        assert_eq!(pending.memory[&Some(0)].revision, 2);
    }

    #[test]
    fn telemetry_mode_is_atomic_with_each_run_reset() {
        use crate::tui::app::Effect;
        use crate::tui::keymap::Key;

        let inbox = Inbox::default();
        let mut shell = Shell::new("t");
        inbox.sweep(SweepEvent::Plan(plan(3, 1)));
        for (cell, is_realtime_dashboard_mode, expected) in [
            (0, false, vec![Effect::EnableLiveGpuTelemetry]),
            (1, true, vec![]),
            (2, false, vec![Effect::EnableLiveGpuTelemetry]),
        ] {
            inbox.sweep(SweepEvent::RunStarted(RunStart {
                cell,
                trial: 0,
                is_realtime_dashboard_mode,
            }));
            inbox.drain_into(&mut shell, 0.0);
            assert_eq!(
                shell.run_mut().on_key(Key::Char('5'), 0.0),
                expected,
                "cell {cell}: mode must change atomically with the reset"
            );
        }
    }

    #[test]
    fn coalesced_run_starts_apply_only_the_latest_mode() {
        use crate::tui::app::Effect;
        use crate::tui::keymap::Key;

        let inbox = Inbox::default();
        let mut shell = Shell::new("t");
        inbox.sweep(SweepEvent::Plan(plan(2, 1)));
        for (first, second, expected) in [
            (true, false, vec![Effect::EnableLiveGpuTelemetry]),
            (false, true, vec![]),
        ] {
            for (cell, is_realtime_dashboard_mode) in [(0, first), (1, second)] {
                inbox.sweep(SweepEvent::RunStarted(RunStart {
                    cell,
                    trial: 0,
                    is_realtime_dashboard_mode,
                }));
            }
            inbox.drain_into(&mut shell, 0.0);
            assert_eq!(shell.run_mut().on_key(Key::Char('5'), 0.0), expected);
        }
    }

    fn queued_eval(inbox: &Inbox) -> Vec<EvalEvent> {
        let pending = inbox.pending.lock().expect("pending");
        pending
            .history
            .iter()
            .filter_map(|event| match event {
                HistoryEvent::Eval(event) => Some((**event).clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn eval_samples_coalesce_in_place_and_lifecycle_survives_the_bound() {
        use crate::tui::eval::model::{Activity, ImageProgress, TrialRowLocation, TrialStart};
        let inbox = Inbox::default();
        let a = TrialRowLocation {
            repetition_row_index: 0,
            trial_index: 0,
        };
        let b = TrialRowLocation {
            repetition_row_index: 1,
            trial_index: 0,
        };
        let start = |at| {
            EvalEvent::Started(TrialStart {
                at,
                is_verify_only: false,
                is_replayed: false,
            })
        };
        let calls = |n| Activity {
            calls: n,
            ..Activity::default()
        };
        inbox.eval(start(a));
        inbox.eval(EvalEvent::Activity(a, calls(1)));
        inbox.eval(start(b));
        inbox.eval(EvalEvent::Activity(b, calls(1)));
        inbox.eval(EvalEvent::Activity(a, calls(2)));
        // The later sample for `a` replaced the queued one, in its place.
        assert_eq!(
            queued_eval(&inbox),
            vec![
                start(a),
                EvalEvent::Activity(a, calls(2)),
                start(b),
                EvalEvent::Activity(b, calls(1)),
            ]
        );
        // At the bound, the oldest coalescable sample goes, never a start.
        let inbox = Inbox::default();
        inbox.eval(EvalEvent::Images(ImageProgress::default()));
        for trial in 0..MAX_HISTORY_EVENTS {
            inbox.eval(start(TrialRowLocation {
                repetition_row_index: trial,
                trial_index: 0,
            }));
        }
        let queued = queued_eval(&inbox);
        assert_eq!(queued.len(), MAX_HISTORY_EVENTS);
        assert!(
            queued
                .iter()
                .all(|event| matches!(event, EvalEvent::Started(_)))
        );
        assert_eq!(inbox.pending.lock().expect("pending").dropped_history, 1);
    }

    #[test]
    fn a_bound_drop_shifts_the_slots_of_the_samples_queued_behind_it() {
        use crate::tui::eval::model::{Activity, ImageProgress, TrialRowLocation};
        let mut pending = Pending::default();
        let a = TrialRowLocation {
            repetition_row_index: 0,
            trial_index: 0,
        };
        let b = TrialRowLocation {
            repetition_row_index: 1,
            trial_index: 0,
        };
        let calls = |n| Activity {
            calls: n,
            ..Activity::default()
        };
        // The images sample holds slot 0 and `a`'s sample slot 1, so the drop
        // below retires slot 0 and must decrement `a`'s slot to 0.
        pending.push_eval(EvalEvent::Images(ImageProgress::default()));
        pending.push_eval(EvalEvent::Activity(a, calls(1)));
        while pending.history.len() < MAX_HISTORY_EVENTS {
            pending.push_history(HistoryEvent::Sweep(SweepEvent::Cooldown(1.0)));
        }
        // Filling to the bound queued no further keyed sample, so both slots
        // still point where they were queued.
        assert_eq!(
            pending.coalesce_slots.get(&EvalCoalesceKey::Images),
            Some(&0)
        );
        assert_eq!(
            pending.coalesce_slots.get(&EvalCoalesceKey::Activity(a)),
            Some(&1)
        );

        // Crossing the bound drops the images sample at index 0 and shifts `a`
        // down one; the new sample takes the freed tail slot.
        pending.push_eval(EvalEvent::Activity(b, calls(1)));
        assert_eq!(pending.dropped_history, 1);
        assert_eq!(pending.coalesce_slots.get(&EvalCoalesceKey::Images), None);
        assert_eq!(
            pending.coalesce_slots.get(&EvalCoalesceKey::Activity(a)),
            Some(&0)
        );
        assert_eq!(
            pending.coalesce_slots.get(&EvalCoalesceKey::Activity(b)),
            Some(&(MAX_HISTORY_EVENTS - 1))
        );
        assert_eq!(pending.history.len(), MAX_HISTORY_EVENTS);

        // The shifted slot must actually resolve: a later sample for `a`
        // replaces the queued one in place. A stale (undecremented) index would
        // instead clobber the neighbour at 1 and leave the old sample at 0.
        pending.push_eval(EvalEvent::Activity(a, calls(2)));
        assert_eq!(pending.history.len(), MAX_HISTORY_EVENTS);
        let queued_first = match pending.history.front() {
            Some(HistoryEvent::Eval(event)) => (**event).clone(),
            other => panic!("expected a queued evaluation sample, got {other:?}"),
        };
        assert_eq!(queued_first, EvalEvent::Activity(a, calls(2)));
        assert!(matches!(
            pending.history.get(1),
            Some(HistoryEvent::Sweep(SweepEvent::Cooldown(_)))
        ));
    }

    #[test]
    fn windows_queued_across_a_run_boundary_stay_with_their_run() {
        let inbox = Inbox::default();
        let mut shell = Shell::new("t");
        inbox.sweep(SweepEvent::Plan(plan(2, 1)));
        inbox.sweep(SweepEvent::RunStarted(RunStart {
            cell: 0,
            trial: 0,
            is_realtime_dashboard_mode: false,
        }));
        inbox.adaptive_window(window(0, 1.0, Verdict::Pass, 40.0));
        inbox.sweep(SweepEvent::RunStarted(RunStart {
            cell: 1,
            trial: 0,
            is_realtime_dashboard_mode: false,
        }));
        inbox.adaptive_window(window(0, 4.0, Verdict::Pass, 50.0));
        // One late frame drains both runs at once.
        inbox.drain_into(&mut shell, 0.0);
        let state = shell.adaptive().expect("adaptive page").state();
        let titles: Vec<String> = state.phases.iter().map(|p| p.title()).collect();
        assert_eq!(state.phases.len(), 2, "{titles:?}");
        assert!(state.phases.iter().all(|phase| phase.windows.len() == 1));
        assert_eq!(state.phases[0].windows[0].control_value, 1.0);
    }

    #[test]
    fn the_history_bound_drops_windows_never_sweep_lifecycle() {
        let mut pending = Pending::default();
        for _ in 0..MAX_HISTORY_EVENTS {
            pending.push_history(HistoryEvent::Sweep(SweepEvent::Cooldown(1.0)));
        }
        pending.push_history(HistoryEvent::Sweep(SweepEvent::Finished));
        assert_eq!(pending.history.len(), MAX_HISTORY_EVENTS + 1);
        assert_eq!(pending.dropped_history, 0);
    }

    #[test]
    fn the_history_bound_never_drops_the_sweep_plan() {
        let mut pending = Pending::default();
        pending.push_history(HistoryEvent::Sweep(SweepEvent::Plan(plan(2, 1))));
        for _ in 0..MAX_HISTORY_EVENTS {
            pending.push_history(HistoryEvent::Adaptive(Box::new(window(
                0,
                1.0,
                Verdict::Pass,
                40.0,
            ))));
        }
        assert_eq!(pending.history.len(), MAX_HISTORY_EVENTS);
        assert_eq!(pending.dropped_history, 1);
        assert!(matches!(
            pending.history.front(),
            Some(HistoryEvent::Sweep(SweepEvent::Plan(_)))
        ));
    }
}
