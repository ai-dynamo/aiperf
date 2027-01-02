// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stderr-only eval presentation, off the scheduler and model-call paths.
//! A bounded nonblocking queue cannot delay admission. If presentation falls
//! behind, it explicitly becomes unavailable rather than showing stale counts.

use std::collections::{BTreeMap, VecDeque};
use std::io::{IsTerminal, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use aiperf_eval::model::wire::journal::EvalJournalEvent;
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::runs::journal::EvalJournalRecord;
use aiperf_eval::runs::scheduler::progress::{EvalRunProgress, ProgressSnapshot, ProgressState};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};

/// Eval stderr rendering policy (`--ui simple` or `--ui none`; quiet mode
/// selects None).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProgressMode {
    /// A live block on a TTY, periodic plain lines elsewhere.
    #[default]
    Simple,
    /// No progress output or presenter thread.
    None,
}

/// Preparation transitions supplied by the one-command orchestrator. These are
/// live-only presentation notifications, not journal events or scored work.
// Most phases are constructed only by the Unix-only shortcut pipeline.
#[cfg_attr(not(unix), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
pub enum ProgressPhase {
    /// Resolve the pinned dataset reference.
    Resolve,
    /// Acquire and verify task sources.
    Sources,
    /// Probe the endpoint outside scoring.
    Preflight,
    /// Prepare the selected images.
    Images,
    /// Run the reference solutions (task eligibility) before scoring.
    Eligibility,
    /// Assemble the report after execution.
    Report,
}

impl ProgressPhase {
    fn label(self) -> &'static str {
        match self {
            Self::Resolve => "resolve",
            Self::Sources => "sources",
            Self::Preflight => "preflight",
            Self::Images => "images",
            Self::Eligibility => "eligibility",
            Self::Report => "report",
        }
    }
}

enum Message {
    Replay(Option<Box<DisplayState>>),
    Journal {
        seq: u64,
        event: Box<EvalJournalEvent>,
    },
    Phase(ProgressPhase),
    SourcesProgress {
        completed: usize,
        total: usize,
    },
    /// The journal's own reduced counters, carried by the engine child's
    /// `progress` frame.
    ///
    /// The parent drives the engine across a process boundary, so the durable
    /// counters reach this presenter as a wire frame rather than through the
    /// in-process `EvalRunProgress` callback. The frame is the journal's reduced
    /// view, so rendering it is not a reconstruction of a fact the wire dropped.
    Wire(Box<ProgressSnapshot>),
    RunDir(std::path::PathBuf),
    Finish,
}

struct Observer {
    sender: SyncSender<Message>,
    unavailable: Arc<AtomicBool>,
}

impl Observer {
    fn send(&self, message: Message) {
        if !self.unavailable.load(Ordering::Relaxed) && self.sender.try_send(message).is_err() {
            self.unavailable.store(true, Ordering::Release);
        }
    }

    fn sources_progress(&self, completed: usize, total: usize) {
        self.send(Message::SourcesProgress { completed, total });
    }
}

/// Bridges source-acquisition progress into the presentation queue.
struct SourcesObserver {
    observer: Arc<Observer>,
}

impl aiperf_eval::source::AcquisitionProgress for SourcesObserver {
    fn progressed(&self, completed: usize, total: usize) {
        self.observer.sources_progress(completed, total);
    }
}

impl EvalRunProgress for Observer {
    fn is_enabled(&self) -> bool {
        !self.unavailable.load(Ordering::Acquire)
    }
    fn replay(
        &self,
        repetitions: &[RepetitionKey],
        concurrency: usize,
        history: &[Vec<EvalJournalRecord>],
        records: &[EvalJournalRecord],
    ) {
        if self.unavailable.load(Ordering::Acquire) {
            return;
        }
        self.send(replay_seed(repetitions, concurrency, history, records));
    }

    fn appended(&self, seq: u64, event: EvalJournalEvent) {
        self.send(Message::Journal {
            seq,
            event: Box::new(event),
        });
    }
}

/// Owns the presentation thread. Keep it alive through run/resume/regrade;
/// dropping it requests a drain outside trial measurement, with a bounded
/// join so a blocked stderr reader cannot hold execution completion.
pub struct EvalProgressPresenter {
    observer: Option<Arc<Observer>>,
    worker: Option<JoinHandle<()>>,
}

impl EvalProgressPresenter {
    /// Start an optional presenter. Failure to create its thread is an ordinary
    /// command error, never a silent loss of requested presentation.
    pub fn new(mode: ProgressMode, quiet: bool) -> std::io::Result<Self> {
        if quiet || mode == ProgressMode::None {
            return Ok(Self {
                observer: None,
                worker: None,
            });
        }
        let is_tty = mode == ProgressMode::Simple && std::io::stderr().is_terminal();
        let (sender, receiver) = mpsc::sync_channel(256);
        let unavailable = Arc::new(AtomicBool::new(false));
        let observer = Arc::new(Observer {
            sender,
            unavailable: unavailable.clone(),
        });
        let worker = std::thread::Builder::new()
            .name("eval-progress".to_owned())
            .spawn(move || present(receiver, unavailable, is_tty))?;
        Ok(Self {
            observer: Some(observer),
            worker: Some(worker),
        })
    }

    /// Attach this observer to the suite's runtime-only services.
    pub fn observer(&self) -> Option<Arc<dyn EvalRunProgress>> {
        self.observer
            .as_ref()
            .map(|observer| observer.clone() as Arc<dyn EvalRunProgress>)
    }

    /// The source-acquisition observer, when presentation is active.
    pub fn sources(&self) -> Option<Arc<dyn aiperf_eval::source::AcquisitionProgress>> {
        self.observer.as_ref().map(|observer| {
            Arc::new(SourcesObserver {
                observer: observer.clone(),
            }) as Arc<dyn aiperf_eval::source::AcquisitionProgress>
        })
    }

    /// Bind runnable recovery guidance to the directory owned by this command.
    pub fn run_dir(&self, run_dir: &std::path::Path) {
        if let Some(observer) = &self.observer {
            observer.send(Message::RunDir(run_dir.to_owned()));
        }
    }

    /// Display a live-only preparation transition on stderr.
    pub fn phase(&self, phase: ProgressPhase) {
        if let Some(observer) = &self.observer {
            observer.send(Message::Phase(phase));
        }
    }

    /// Fold one `EvalRunEventV2` observation the engine child emitted.
    ///
    /// Only the facts this presenter renders are consumed: the journal's own
    /// reduced counters (`progress`), the preparation phase entry, and the
    /// cumulative source counts. Everything else is the view's to ignore — the
    /// simple presentation has no trial, stage or activity line to feed, and
    /// inventing one from a frame it does not render would be a fabricated
    /// display.
    pub fn observe_wire(&self, event: &aiperf_eval::model::wire::eval_run::event::EvalRunEventV2) {
        use aiperf_eval::model::wire::eval_run::event::EvalRunEventV2;
        let Some(observer) = &self.observer else {
            return;
        };
        match event {
            EvalRunEventV2::Progress(frame) => {
                observer.send(Message::Wire(Box::new(wire_snapshot(frame))));
            }
            EvalRunEventV2::Phase(frame) => {
                // `trials` and `report` have no live-only preparation line here:
                // the parent renders its own report step, and the trial line
                // comes from `progress`.
                let phase = match frame.phase {
                    aiperf_eval::model::wire::eval_run::event::EvalRunPrepPhaseV2::Resolve => {
                        ProgressPhase::Resolve
                    }
                    aiperf_eval::model::wire::eval_run::event::EvalRunPrepPhaseV2::Sources => {
                        ProgressPhase::Sources
                    }
                    aiperf_eval::model::wire::eval_run::event::EvalRunPrepPhaseV2::Preflight => {
                        ProgressPhase::Preflight
                    }
                    aiperf_eval::model::wire::eval_run::event::EvalRunPrepPhaseV2::Images => {
                        ProgressPhase::Images
                    }
                    aiperf_eval::model::wire::eval_run::event::EvalRunPrepPhaseV2::Eligibility => {
                        ProgressPhase::Eligibility
                    }
                    aiperf_eval::model::wire::eval_run::event::EvalRunPrepPhaseV2::Trials
                    | aiperf_eval::model::wire::eval_run::event::EvalRunPrepPhaseV2::Report => {
                        return;
                    }
                };
                observer.send(Message::Phase(phase));
            }
            EvalRunEventV2::SourcesProgress(frame) => {
                observer.send(Message::SourcesProgress {
                    completed: frame.completed as usize,
                    total: frame.total as usize,
                });
            }
            _ => {}
        }
    }
}

impl Drop for EvalProgressPresenter {
    fn drop(&mut self) {
        if let Some(observer) = self.observer.take()
            && observer.sender.try_send(Message::Finish).is_err()
        {
            observer.unavailable.store(true, Ordering::Release);
        }
        if let Some(worker) = self.worker.take() {
            // A non-reading stderr pipe must not hold the suite's completion.
            // Normal presentation drains first; stalled output is detached.
            let deadline = Instant::now() + Duration::from_millis(500);
            while !worker.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            if worker.is_finished() {
                let _ = worker.join();
            }
        }
    }
}

struct DisplayState {
    state: Option<ProgressState>,
    next_seq: u64,
    concurrency: usize,
    peak_active: usize,
    started: BTreeMap<TrialKey, Instant>,
    durations: VecDeque<Duration>,
    is_regrade: bool,
}

impl DisplayState {
    fn new() -> Self {
        Self {
            state: None,
            next_seq: 0,
            concurrency: 1,
            peak_active: 1,
            started: BTreeMap::new(),
            durations: VecDeque::new(),
            is_regrade: false,
        }
    }

    fn replay(
        &mut self,
        repetitions: &[RepetitionKey],
        concurrency: usize,
        history: &[Vec<EvalJournalRecord>],
        records: &[EvalJournalRecord],
    ) -> bool {
        let mut state = ProgressState::new(repetitions);
        for generation in history
            .iter()
            .map(Vec::as_slice)
            .chain(std::iter::once(records))
        {
            for (seq, record) in generation.iter().enumerate() {
                if record.seq != seq as u64 || state.apply(&record.event).is_err() {
                    return false;
                }
            }
        }
        self.state = Some(state);
        self.is_regrade = !history.is_empty();
        self.next_seq = records.len() as u64;
        self.concurrency = concurrency.max(1);
        self.started.clear();
        self.durations.clear();
        self.peak_active = 1;
        true
    }

    fn append(&mut self, seq: u64, event: &EvalJournalEvent, received: Instant) -> bool {
        let Some(state) = &mut self.state else {
            return false;
        };
        if seq != self.next_seq || state.apply(event).is_err() {
            return false;
        }
        self.next_seq += 1;
        match event {
            EvalJournalEvent::TrialStarted { key, .. } => {
                self.started.insert(key.clone(), received);
            }
            EvalJournalEvent::TrialFinished { key, .. } => {
                if let Some(started) = self.started.remove(key) {
                    self.durations
                        .push_back(received.saturating_duration_since(started));
                    if self.durations.len() > 31 {
                        self.durations.pop_front();
                    }
                }
            }
            _ => {}
        }
        // Replayed starts may be interrupted; only this pass's live starts
        // establish observed concurrency for the estimate.
        self.peak_active = self.peak_active.max(self.started.len());
        true
    }

    fn line(&self) -> Option<String> {
        let snapshot = self.state.as_ref()?.snapshot();
        // Previously recorded grades do not reveal the regrade queue. Do not derive an
        // optimistic ETA from the smaller active/never-finished subset.
        let eta = if self.is_regrade {
            None
        } else {
            eta(
                &self.durations,
                snapshot.pending_repetitions + snapshot.active_trials,
                self.concurrency.min(self.peak_active),
            )
        };
        let mut line = status_line(&snapshot, eta);
        if self.is_regrade {
            line.push_str(" · regrade: retained grades; queued verification work not counted; ETA unavailable");
        }
        Some(line)
    }
}

fn replay_seed(
    repetitions: &[RepetitionKey],
    concurrency: usize,
    history: &[Vec<EvalJournalRecord>],
    records: &[EvalJournalRecord],
) -> Message {
    let mut display = DisplayState::new();
    // Reduce borrowed history before admission; the queue retains only trial
    // state, never another copy of journal generations or record payloads.
    if display.replay(repetitions, concurrency, history, records) {
        Message::Replay(Some(Box::new(display)))
    } else {
        Message::Replay(None)
    }
}

fn eta(durations: &VecDeque<Duration>, remaining: usize, concurrency: usize) -> Option<Duration> {
    if durations.len() < 3 || remaining == 0 {
        return None;
    }
    let mut sorted: Vec<_> = durations.iter().copied().collect();
    sorted.sort_unstable();
    let middle = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1].as_secs_f64() + sorted[middle].as_secs_f64()) / 2.0
    } else {
        sorted[middle].as_secs_f64()
    };
    let seconds = median * remaining as f64 / concurrency.max(1) as f64;
    Duration::try_from_secs_f64(seconds).ok()
}

fn status_line(snapshot: &ProgressSnapshot, eta: Option<Duration>) -> String {
    let counts = snapshot.counts;
    let mut line = format!(
        "[progress] {}/{} finished repetitions · {} pending repetitions · {} active trials (journaled; may be interrupted) · {} passed · {} scored · {} excluded · {} unscored · {} infra · {} harness · {} not run · {} retry trials",
        snapshot.finished_repetitions,
        counts.repetitions,
        snapshot.pending_repetitions,
        snapshot.active_trials,
        counts.passed,
        counts.scored,
        counts.excluded,
        counts.unscored,
        counts.infrastructure_failed,
        counts.harness_fault,
        counts.not_run,
        snapshot.retry_trials,
    );
    if let Some(eta) = eta {
        line.push_str(&format!(
            " · ETA ~{}s (estimate; observed concurrency, long tails/pauses unknown)",
            eta.as_secs()
                .saturating_add(u64::from(eta.subsec_nanos() != 0))
                .max(1)
        ));
    }
    if let Some(complete) = snapshot.complete {
        line.push_str(if complete {
            " · closed: complete"
        } else {
            " · closed: incomplete"
        });
    }
    line
}

/// Single-quote a path for pasting back into a shell command.
fn shell_quote(path: &std::path::Path) -> String {
    format!("'{}'", path.to_string_lossy().replace('\'', "'\\''"))
}

/// The shell-quoted command that continues the suite in `run_dir`.
pub(super) fn resume_command(run_dir: &std::path::Path) -> String {
    format!("use aiperf eval resume -- {}", shell_quote(run_dir))
}

/// The recovery guidance for a suite whose journal closed with work
/// outstanding: `eval resume` only re-assembles and re-reports a closed
/// journal, so the outstanding trials need a new run (or more
/// infrastructure retries), not a resume.
pub(super) fn closed_incomplete_guidance() -> String {
    "start a new run to retry it (resume only re-reports a closed job)".to_owned()
}

/// The unavailable warning for `reason`, binding `aiperf eval status` to the
/// run directory once it is known (the `DIR` placeholder stands in before
/// `RunDir` arrives).
fn unavailable_warning(reason: &str, run_dir: Option<&std::path::Path>) -> String {
    let target = run_dir.map_or_else(|| "DIR".to_owned(), shell_quote);
    format!("[progress] unavailable ({reason}); use aiperf eval status {target}")
}

fn backlog_warning(run_dir: Option<&std::path::Path>) -> String {
    unavailable_warning("presentation backlog", run_dir)
}

fn state_warning(run_dir: Option<&std::path::Path>) -> String {
    unavailable_warning("journal state mismatch", run_dir)
}

fn phase_line(phase: ProgressPhase) -> String {
    format!("[{}] started (live-only)", phase.label())
}

/// The trial line's state, from the engine child's own reduced counters.
///
/// The frame is the journal's reduced view, so this is a projection of an
/// authoritative fact rather than a reconstruction: every counter the line
/// renders is carried, and the ETA stays absent because the wire carries no
/// observed trial durations.
fn wire_snapshot(
    frame: &aiperf_eval::model::wire::eval_run::event::EvalRunProgressV2,
) -> ProgressSnapshot {
    ProgressSnapshot {
        counts: aiperf_eval::runs::scheduler::EvalRunCounts {
            repetitions: frame.counts.repetitions as usize,
            scored: frame.counts.scored as usize,
            passed: frame.counts.passed as usize,
            excluded: frame.counts.excluded as usize,
            unscored: frame.counts.unscored as usize,
            infrastructure_failed: frame.counts.infrastructure_failed as usize,
            harness_fault: frame.counts.harness_fault as usize,
            not_run: frame.counts.not_run as usize,
        },
        pending_repetitions: frame.pending_repetitions as usize,
        active_trials: frame.active_trials as usize,
        finished_repetitions: frame.finished_repetitions as usize,
        retry_trials: frame.retry_trials as usize,
        complete: frame.complete,
    }
}

fn persistent_line(bar: Option<&ProgressBar>, writer: &mut impl Write, line: &str) {
    let write = || {
        let _ = writeln!(writer, "{line}");
    };
    if let Some(bar) = bar {
        bar.suspend(write);
    } else {
        let mut write = write;
        write();
    }
}

#[derive(Debug, PartialEq, Eq)]
enum RenderLine {
    Live(String),
    Persistent(String),
}

struct Renderer {
    display: DisplayState,
    is_tty: bool,
    last_output: Instant,
    is_finished: bool,
    has_closed_output: bool,
    run_dir: Option<std::path::PathBuf>,
    /// Latest source-acquisition counts as `(completed, total)`.
    sources: Option<(usize, usize)>,
    /// The current preparation phase and when it started, while the suite
    /// plan has not yet replayed (the trial line cannot render without one).
    phase: Option<(ProgressPhase, Instant)>,
    /// The engine child's own reduced counters, when the parent drives the
    /// engine across the process boundary.
    ///
    /// Present means the trial line renders from the wire's `progress`
    /// frame — the journal's own reduced view — rather than from a replayed
    /// journal prefix, which a child-driven session never sends.
    wire: Option<ProgressSnapshot>,
}

impl Renderer {
    fn new(is_tty: bool, now: Instant) -> Self {
        Self {
            display: DisplayState::new(),
            is_tty,
            last_output: now,
            is_finished: false,
            has_closed_output: false,
            run_dir: None,
            sources: None,
            phase: None,
            wire: None,
        }
    }

    /// The trial line: the engine child's own reduced counters when the parent
    /// drives the engine across the process boundary, otherwise the replayed
    /// journal prefix.
    fn line(&self) -> Option<String> {
        match &self.wire {
            // The wire carries no observed trial durations, so the ETA is
            // absent rather than estimated from a fact that never arrived.
            Some(snapshot) => Some(status_line(snapshot, None)),
            None => self.display.line(),
        }
    }

    /// Whether the suite has closed, from whichever source is authoritative for
    /// this session.
    fn complete(&self) -> Option<Option<bool>> {
        match &self.wire {
            Some(snapshot) => Some(snapshot.complete),
            None => self
                .display
                .state
                .as_ref()
                .map(|state| state.snapshot().complete),
        }
    }

    // All diagnostic time is supplied by the renderer thread, never the suite.
    fn step(
        &mut self,
        message: Option<Message>,
        now: Instant,
        unavailable: bool,
    ) -> Vec<RenderLine> {
        if self.is_finished {
            return Vec::new();
        }
        if unavailable {
            self.is_finished = true;
            return vec![RenderLine::Persistent(backlog_warning(
                self.run_dir.as_deref(),
            ))];
        }
        let mut force = false;
        let mut closed = false;
        let valid = match message {
            Some(Message::Replay(display)) => {
                force = true;
                self.has_closed_output = false;
                if let Some(display) = display {
                    self.display = *display;
                    true
                } else {
                    false
                }
            }
            Some(Message::Journal { seq, event }) => {
                closed = matches!(*event, EvalJournalEvent::Closed { .. });
                force = closed;
                self.display.append(seq, &event, now)
            }
            Some(Message::Phase(phase)) => {
                self.phase = Some((phase, now));
                self.last_output = now;
                return vec![RenderLine::Live(phase_line(phase))];
            }
            Some(Message::SourcesProgress { completed, total }) => {
                self.sources = Some((completed, total));
                // A non-TTY prints every Live line; throttle acquisition to
                // completion and each 25-package mark.
                if completed == total || completed % 25 == 0 {
                    self.last_output = now;
                    return vec![RenderLine::Live(format!(
                        "[sources] {completed}/{total} packages acquired"
                    ))];
                }
                return Vec::new();
            }
            Some(Message::Wire(snapshot)) => {
                force = true;
                closed = snapshot.complete.is_some();
                self.wire = Some(*snapshot);
                true
            }
            Some(Message::RunDir(run_dir)) => {
                self.run_dir = Some(run_dir);
                return Vec::new();
            }
            Some(Message::Finish) => {
                self.is_finished = true;
                let complete = self.complete();
                let Some(mut line) = self.line() else {
                    return Vec::new();
                };
                match complete {
                    // The journal never closed: the suite can be resumed.
                    Some(None) => {
                        line.push_str(" · not closed");
                        if let Some(run_dir) = &self.run_dir {
                            line.push_str(&format!("; {}", resume_command(run_dir)));
                        }
                        return vec![RenderLine::Persistent(line)];
                    }
                    // Closed with work outstanding (aborted admission, …):
                    // resume only re-assembles and re-reports a closed
                    // journal, so the hint is a new run, not `eval resume`.
                    Some(Some(false)) => {
                        line.push_str(&format!("; {}", closed_incomplete_guidance()));
                        return vec![RenderLine::Persistent(line)];
                    }
                    _ => {}
                }
                return Vec::new();
            }
            None if self.has_closed_output => return Vec::new(),
            None => true,
        };
        if !valid {
            self.is_finished = true;
            return vec![RenderLine::Persistent(state_warning(
                self.run_dir.as_deref(),
            ))];
        }
        let interval = if self.is_tty {
            Duration::from_millis(250)
        } else {
            Duration::from_secs(60)
        };
        if force || now.saturating_duration_since(self.last_output) >= interval {
            if let Some(line) = self.line() {
                self.last_output = now;
                closed |= self.complete().is_some_and(|complete| complete.is_some());
                self.has_closed_output = closed;
                return vec![if closed {
                    RenderLine::Persistent(line)
                } else {
                    RenderLine::Live(line)
                }];
            }
            // Pre-plan phases journal nothing, so the trial line cannot
            // render yet; without a heartbeat a non-TTY log sits silent
            // through long preparation. A TTY's bar ticks on its own.
            if !self.is_tty
                && let Some((phase, started)) = self.phase
            {
                self.last_output = now;
                return vec![RenderLine::Live(format!(
                    "[{}] in progress (live-only; {}s elapsed)",
                    phase.label(),
                    now.saturating_duration_since(started).as_secs()
                ))];
            }
        }
        Vec::new()
    }
}

fn present(receiver: Receiver<Message>, unavailable: Arc<AtomicBool>, is_tty: bool) {
    let bar = is_tty.then(|| {
        let bar = ProgressBar::with_draw_target(None, ProgressDrawTarget::stderr());
        if let Ok(style) = ProgressStyle::with_template("{spinner} {msg}") {
            bar.set_style(style);
        }
        // Long phases can leave the message static for minutes; the steady
        // tick keeps the spinner moving so the line visibly lives.
        bar.enable_steady_tick(Duration::from_millis(250));
        bar
    });
    let mut renderer = Renderer::new(is_tty, Instant::now());
    while !renderer.is_finished {
        let message = match receiver.recv_timeout(Duration::from_millis(250)) {
            Ok(message) => Some(message),
            Err(mpsc::RecvTimeoutError::Disconnected) => Some(Message::Finish),
            Err(mpsc::RecvTimeoutError::Timeout) => None,
        };
        for line in renderer.step(message, Instant::now(), unavailable.load(Ordering::Acquire)) {
            match line {
                RenderLine::Live(line) if bar.is_some() => {
                    if let Some(bar) = &bar {
                        bar.set_message(line);
                    }
                }
                RenderLine::Live(line) | RenderLine::Persistent(line) => {
                    persistent_line(bar.as_ref(), &mut std::io::stderr().lock(), &line);
                }
            }
        }
    }
    if let Some(bar) = bar {
        bar.finish_and_clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_eval::runs::scheduler::EvalRunCounts;

    /// The child's own reduced counters render the same trial line the
    /// in-process journal prefix produced, so moving the engine behind the
    /// process boundary does not change what the operator reads.
    #[test]
    fn the_wire_counters_render_the_same_trial_line() {
        use aiperf_eval::model::wire::eval_run::event::{
            EVAL_RUN_PROTOCOL_VERSION, EvalRunCountsV2, EvalRunEventKindV2, EvalRunProgressV2,
        };
        let frame = EvalRunProgressV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::Progress,
            sequence: 4,
            eval_run_id: "run-d".to_owned(),
            generation: 0,
            observed_at_ns: 0,
            journal_seq: None,
            revision: None,
            counts: EvalRunCountsV2 {
                repetitions: 5,
                scored: 1,
                passed: 1,
                ..EvalRunCountsV2::default()
            },
            pending_repetitions: 3,
            active_trials: 1,
            finished_repetitions: 1,
            retry_trials: 0,
            complete: None,
        };
        assert_eq!(
            serde_json::to_value(&frame).unwrap(),
            serde_json::json!({
                "protocol_version": EVAL_RUN_PROTOCOL_VERSION,
                "event": "progress",
                "sequence": 4,
                "eval_run_id": "run-d",
                "generation": 0,
                "observed_at_ns": 0,
                "counts": {
                    "repetitions": 5, "scored": 1, "passed": 1, "excluded": 0,
                    "unscored": 0, "infrastructure_failed": 0, "harness_fault": 0, "not_run": 0
                },
                "pending_repetitions": 3,
                "active_trials": 1,
                "finished_repetitions": 1,
                "retry_trials": 0
            })
        );
        let snapshot = wire_snapshot(&frame);
        assert_eq!(
            status_line(&snapshot, None),
            "[progress] 1/5 finished repetitions · 3 pending repetitions · 1 active trials (journaled; may be interrupted) · 1 passed · 1 scored · 0 excluded · 0 unscored · 0 infra · 0 harness · 0 not run · 0 retry trials"
        );
    }

    #[test]
    fn non_tty_golden_keeps_pending_out_of_infra_and_eta_honest() {
        let snapshot = ProgressSnapshot {
            counts: EvalRunCounts {
                repetitions: 5,
                scored: 1,
                passed: 1,
                ..EvalRunCounts::default()
            },
            pending_repetitions: 3,
            active_trials: 1,
            finished_repetitions: 1,
            retry_trials: 0,
            complete: None,
        };
        assert_eq!(
            status_line(&snapshot, None),
            "[progress] 1/5 finished repetitions · 3 pending repetitions · 1 active trials (journaled; may be interrupted) · 1 passed · 1 scored · 0 excluded · 0 unscored · 0 infra · 0 harness · 0 not run · 0 retry trials"
        );
        assert!(
            status_line(&snapshot, Some(Duration::from_secs(12)))
                .ends_with("ETA ~12s (estimate; observed concurrency, long tails/pauses unknown)")
        );
        let mut times = VecDeque::from([Duration::from_secs(1), Duration::from_secs(100)]);
        assert_eq!(eta(&times, 4, 2), None);
        times.push_back(Duration::from_secs(6));
        assert_eq!(eta(&times, 4, 2), Some(Duration::from_secs(12)));
        assert_eq!(eta(&times, 0, 2), None);
    }

    fn replay_fixture() -> (Vec<RepetitionKey>, Vec<EvalJournalRecord>) {
        (
            vec![RepetitionKey {
                endpoint_profile_id: "p".into(),
                task_id: "t".into(),
                repetition_index: 0,
            }],
            vec![EvalJournalRecord {
                seq: 0,
                at_ns: 0,
                event: EvalJournalEvent::Opened {
                    schema: aiperf_eval::model::wire::journal::JOURNAL_SCHEMA.into(),
                    generation: 0,
                    plan_digest: "d".repeat(64),
                    comparability_key: "c".repeat(64),
                    aiperf: "fixture".into(),
                },
            }],
        )
    }

    fn replay_message() -> Message {
        let (trials, records) = replay_fixture();
        replay_seed(&trials, 1, &[], &records)
    }

    #[test]
    fn observer_replay_queues_reduced_trial_state_not_history() {
        let (trials, mut records) = replay_fixture();
        if let EvalJournalEvent::Opened { aiperf, .. } = &mut records[0].event {
            *aiperf = "large diagnostic payload".repeat(4096);
        }
        let (sender, receiver) = mpsc::sync_channel(1);
        let observer = Observer {
            sender,
            unavailable: Arc::new(AtomicBool::new(false)),
        };
        observer.replay(&trials, 4, &[], &records);
        records.clear();
        let Message::Replay(Some(display)) = receiver.recv().unwrap() else {
            panic!("expected reduced replay state");
        };
        assert_eq!(display.next_seq, 1);
        assert_eq!(display.concurrency, 4);
        assert_eq!(
            display
                .state
                .as_ref()
                .unwrap()
                .snapshot()
                .pending_repetitions,
            1
        );
        assert!(display.started.is_empty());
        assert!(display.durations.is_empty());
        assert!(!observer.unavailable.load(Ordering::Acquire));
    }

    #[tokio::test(start_paused = true)]
    async fn renderer_pins_throttle_transitions_interruption_and_unavailability() {
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        let mut renderer = Renderer::new(false, now);
        assert_eq!(
            renderer.step(Some(Message::Phase(ProgressPhase::Sources)), now, false),
            vec![RenderLine::Live("[sources] started (live-only)".into())]
        );
        assert_eq!(renderer.step(Some(replay_message()), now, false), vec![RenderLine::Live("[progress] 0/1 finished repetitions · 1 pending repetitions · 0 active trials (journaled; may be interrupted) · 0 passed · 0 scored · 0 excluded · 0 unscored · 0 infra · 0 harness · 0 not run · 0 retry trials".into())]);
        let key = TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "p".into(),
                task_id: "t".into(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        assert!(
            renderer
                .step(
                    Some(Message::Journal {
                        seq: 1,
                        event: Box::new(EvalJournalEvent::TrialStarted {
                            key,
                            verify_only: false
                        })
                    }),
                    now + Duration::from_secs(1),
                    false
                )
                .is_empty()
        );
        assert!(
            renderer
                .step(None, now + Duration::from_secs(59), false)
                .is_empty()
        );
        let periodic = renderer.step(None, now + Duration::from_secs(60), false);
        assert_eq!(periodic.len(), 1);
        assert!(
            matches!(&periodic[0], RenderLine::Live(line) if line.contains("0 pending repetitions · 1 active trials") && !line.contains("ETA"))
        );
        assert!(
            renderer
                .step(
                    Some(Message::RunDir(std::path::PathBuf::from("-jobs/a b'c"))),
                    now,
                    false
                )
                .is_empty()
        );
        let final_line = renderer.step(Some(Message::Finish), now + Duration::from_secs(61), false);
        assert!(
            matches!(&final_line[0], RenderLine::Persistent(line) if line.ends_with("not closed; use aiperf eval resume -- '-jobs/a b'\\''c'"))
        );
        assert!(renderer.is_finished);
        for is_tty in [false, true] {
            let mut closed = Renderer::new(is_tty, now);
            closed.step(Some(replay_message()), now, false);
            let lines = closed.step(
                Some(Message::Journal {
                    seq: 1,
                    event: Box::new(EvalJournalEvent::Closed { complete: false }),
                }),
                now,
                false,
            );
            assert!(
                matches!(&lines[0], RenderLine::Persistent(line) if line.ends_with("closed: incomplete"))
            );
            assert!(
                closed
                    .step(None, now + Duration::from_secs(60), false)
                    .is_empty()
            );
            assert!(
                closed
                    .step(None, now + Duration::from_secs(120), false)
                    .is_empty()
            );
            assert!(
                closed
                    .step(Some(Message::Phase(ProgressPhase::Report)), now, false)
                    .len()
                    == 1
            );
            assert!(
                closed
                    .step(None, now + Duration::from_secs(180), false)
                    .is_empty()
            );
            // A closed-incomplete finish repeats the state with the new-run
            // guidance; resume only re-reports a closed journal, so the line
            // never names `eval resume` and needs no run directory.
            let finish = closed.step(Some(Message::Finish), now, false);
            assert!(
                matches!(&finish[0], RenderLine::Persistent(line)
                    if line.contains("closed: incomplete")
                        && !line.contains("eval resume")
                        && line.ends_with("; start a new run to retry it (resume only re-reports a closed job)")),
                "{finish:?}"
            );
            let mut invalid = Renderer::new(is_tty, now);
            invalid.step(Some(replay_message()), now, false);
            assert_eq!(
                invalid.step(
                    Some(Message::Journal {
                        seq: 99,
                        event: Box::new(EvalJournalEvent::Closed { complete: true })
                    }),
                    now,
                    false
                ),
                vec![RenderLine::Persistent(state_warning(None))]
            );
            assert!(invalid.is_finished);
            let mut backlog = Renderer::new(is_tty, now);
            assert_eq!(
                backlog.step(None, now, true),
                vec![RenderLine::Persistent(backlog_warning(None))]
            );
            assert!(backlog.is_finished);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn warnings_bind_the_run_directory_once_it_is_known() {
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        // Before `RunDir` arrives the placeholder stands in.
        assert!(
            backlog_warning(None).ends_with("use aiperf eval status DIR"),
            "{}",
            backlog_warning(None)
        );
        assert!(
            state_warning(None).ends_with("use aiperf eval status DIR"),
            "{}",
            state_warning(None)
        );
        let mut early = Renderer::new(false, now);
        assert_eq!(
            early.step(None, now, true),
            vec![RenderLine::Persistent(backlog_warning(None))]
        );
        // After `RunDir` the backlog warning names the directory, quoted for
        // pasting the way `resume_command` quotes it.
        let mut renderer = Renderer::new(false, now);
        assert!(
            renderer
                .step(
                    Some(Message::RunDir(std::path::PathBuf::from("jobs/a b'c"))),
                    now,
                    false
                )
                .is_empty()
        );
        assert_eq!(
            renderer.step(None, now, true),
            vec![RenderLine::Persistent(
                "[progress] unavailable (presentation backlog); use aiperf eval status 'jobs/a b'\\''c'"
                    .to_owned()
            )]
        );
        // The state warning binds the directory the same way.
        let mut mismatched = Renderer::new(false, now);
        mismatched.step(
            Some(Message::RunDir(std::path::PathBuf::from("jobs/x"))),
            now,
            false,
        );
        mismatched.step(Some(replay_message()), now, false);
        assert_eq!(
            mismatched.step(
                Some(Message::Journal {
                    seq: 99,
                    event: Box::new(EvalJournalEvent::Closed { complete: true })
                }),
                now,
                false
            ),
            vec![RenderLine::Persistent(
                "[progress] unavailable (journal state mismatch); use aiperf eval status 'jobs/x'"
                    .to_owned()
            )]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn closed_incomplete_finish_line_points_at_a_new_run_not_resume() {
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        let mut renderer = Renderer::new(false, now);
        renderer.step(Some(replay_message()), now, false);
        renderer.step(
            Some(Message::RunDir(std::path::PathBuf::from("jobs/run 1"))),
            now,
            false,
        );
        let closed = renderer.step(
            Some(Message::Journal {
                seq: 1,
                event: Box::new(EvalJournalEvent::Closed { complete: false }),
            }),
            now,
            false,
        );
        assert!(
            matches!(&closed[0], RenderLine::Persistent(line) if line.ends_with("closed: incomplete"))
        );
        // Resume only re-assembles and re-reports a closed journal, so the
        // finish line must not name `eval resume`; the recovery is a new run.
        let finish = renderer.step(Some(Message::Finish), now, false);
        assert!(
            matches!(&finish[0], RenderLine::Persistent(line)
                if line.contains("closed: incomplete")
                    && !line.contains("eval resume")
                    && line.ends_with("; start a new run to retry it (resume only re-reports a closed job)")),
            "{finish:?}"
        );
        assert!(renderer.is_finished);
        // The guidance needs no run directory.
        let mut anonymous = Renderer::new(false, now);
        anonymous.step(Some(replay_message()), now, false);
        anonymous.step(
            Some(Message::Journal {
                seq: 1,
                event: Box::new(EvalJournalEvent::Closed { complete: false }),
            }),
            now,
            false,
        );
        let anonymous_finish = anonymous.step(Some(Message::Finish), now, false);
        assert!(
            matches!(&anonymous_finish[0], RenderLine::Persistent(line)
                if line.ends_with("; start a new run to retry it (resume only re-reports a closed job)")),
            "{anonymous_finish:?}"
        );
        // A complete close keeps the quiet finish.
        let mut done = Renderer::new(false, now);
        done.step(Some(replay_message()), now, false);
        done.step(
            Some(Message::RunDir(std::path::PathBuf::from("jobs/run 1"))),
            now,
            false,
        );
        done.step(
            Some(Message::Journal {
                seq: 1,
                event: Box::new(EvalJournalEvent::Closed { complete: true }),
            }),
            now,
            false,
        );
        assert!(done.step(Some(Message::Finish), now, false).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn interrupted_finish_line_carries_the_resume_command() {
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        let mut renderer = Renderer::new(false, now);
        renderer.step(Some(replay_message()), now, false);
        renderer.step(
            Some(Message::RunDir(std::path::PathBuf::from("jobs/run 1"))),
            now,
            false,
        );
        // The journal never closed: the suite can be resumed, and the finish
        // line names the resume command.
        let finish = renderer.step(Some(Message::Finish), now, false);
        assert!(
            matches!(&finish[0], RenderLine::Persistent(line)
                if line.ends_with("not closed; use aiperf eval resume -- 'jobs/run 1'")),
            "{finish:?}"
        );
        assert!(renderer.is_finished);
    }

    #[tokio::test(start_paused = true)]
    async fn non_tty_preparation_phases_heartbeat_on_the_periodic_cadence() {
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        let mut renderer = Renderer::new(false, now);
        assert_eq!(
            renderer.step(Some(Message::Phase(ProgressPhase::Sources)), now, false),
            vec![RenderLine::Live("[sources] started (live-only)".into())]
        );
        // No journal yet: the trial line cannot render, but the 60s cadence
        // still shows life with the phase's elapsed time.
        assert!(
            renderer
                .step(None, now + Duration::from_secs(59), false)
                .is_empty()
        );
        assert_eq!(
            renderer.step(None, now + Duration::from_secs(60), false),
            vec![RenderLine::Live(
                "[sources] in progress (live-only; 60s elapsed)".into()
            )]
        );
        assert_eq!(
            renderer.step(None, now + Duration::from_secs(125), false),
            vec![RenderLine::Live(
                "[sources] in progress (live-only; 125s elapsed)".into()
            )]
        );
        // A TTY's bar ticks on its own; no heartbeat lines there.
        let mut tty = Renderer::new(true, now);
        tty.step(Some(Message::Phase(ProgressPhase::Images)), now, false);
        assert!(
            tty.step(None, now + Duration::from_secs(3600), false)
                .is_empty()
        );
        // Before any phase there is nothing to heart-beat about.
        let mut quiet = Renderer::new(false, now);
        assert!(
            quiet
                .step(None, now + Duration::from_secs(3600), false)
                .is_empty()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn regrade_eta_is_suppressed_when_retained_grades_do_not_reveal_queued_work() {
        use aiperf_eval::model::report::classification::TrialClassification;
        use aiperf_eval::model::report::vocabulary::Authority;
        use aiperf_eval::model::wire::journal::JOURNAL_SCHEMA;
        use aiperf_eval::model::wire::trial::identity::RunRelativePath;
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        let trials: Vec<_> = (0..6)
            .map(|index| RepetitionKey {
                endpoint_profile_id: "p".into(),
                task_id: format!("t{index}"),
                repetition_index: 0,
            })
            .collect();
        let opened = |generation| EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.into(),
            generation,
            plan_digest: "d".repeat(64),
            comparability_key: "c".repeat(64),
            aiperf: "fixture".into(),
        };
        let start = |trial: &RepetitionKey, verify_only| EvalJournalEvent::TrialStarted {
            key: TrialKey {
                repetition: trial.clone(),
                trial_index: 0,
            },
            verify_only,
        };
        let finish = |trial: &RepetitionKey| EvalJournalEvent::TrialFinished {
            key: TrialKey {
                repetition: trial.clone(),
                trial_index: 0,
            },
            classification: TrialClassification::Scored {
                passed: true,
                authority: Authority::AiperfVerified,
            },
            reward: Some(1.0),
            record: RunRelativePath::new("trials/p/t/verification.json").unwrap(),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: true,
            session_retire_errors: 0,
        };
        let mut events = vec![opened(0)];
        for trial in &trials {
            events.push(start(trial, false));
            events.push(finish(trial));
        }
        events.push(EvalJournalEvent::Closed { complete: true });
        let history: Vec<_> = events
            .into_iter()
            .enumerate()
            .map(|(seq, event)| EvalJournalRecord {
                seq: seq as u64,
                at_ns: 0,
                event,
            })
            .collect();
        let current = vec![EvalJournalRecord {
            seq: 0,
            at_ns: 0,
            event: opened(1),
        }];
        let mut display = DisplayState::new();
        assert!(display.replay(&trials, 1, &[history], &current));
        for (index, trial) in trials[..3].iter().enumerate() {
            assert!(display.append(
                (index * 2 + 1) as u64,
                &start(trial, true),
                now + Duration::from_secs(index as u64 * 2)
            ));
            assert!(display.append(
                (index * 2 + 2) as u64,
                &finish(trial),
                now + Duration::from_secs(index as u64 * 2 + 1)
            ));
        }
        assert!(display.append(7, &start(&trials[3], true), now + Duration::from_secs(6)));
        assert_eq!(display.durations.len(), 3);
        let line = display.line().unwrap();
        assert!(!line.contains("ETA ~"));
        assert!(line.ends_with(
            "regrade: retained grades; queued verification work not counted; ETA unavailable"
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn replayed_interrupted_starts_do_not_inflate_observed_concurrency() {
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        let (mut trials, mut records) = replay_fixture();
        let first = trials[0].clone();
        for name in ["u", "v"] {
            let mut trial = first.clone();
            trial.task_id = name.into();
            trials.push(trial);
        }
        for trial in &trials {
            records.push(EvalJournalRecord {
                seq: records.len() as u64,
                at_ns: 0,
                event: EvalJournalEvent::TrialStarted {
                    key: TrialKey {
                        repetition: trial.clone(),
                        trial_index: 0,
                    },
                    verify_only: false,
                },
            });
        }
        let mut display = DisplayState::new();
        assert!(display.replay(&trials, 4, &[], &records));
        assert!(display.append(
            4,
            &EvalJournalEvent::TrialStarted {
                key: TrialKey {
                    repetition: first,
                    trial_index: 1
                },
                verify_only: false
            },
            now
        ));
        assert_eq!(display.state.as_ref().unwrap().snapshot().active_trials, 3);
        assert_eq!(
            display.peak_active, 1,
            "interrupted journal starts are not live concurrency evidence"
        );
    }

    #[test]
    fn presenter_drop_detaches_a_stalled_writer_instead_of_waiting_for_it() {
        let (sender, _receiver) = mpsc::sync_channel(1);
        let (release, wait) = mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            let _ = wait.recv();
        });
        let presenter = EvalProgressPresenter {
            observer: Some(Arc::new(Observer {
                sender,
                unavailable: Arc::new(AtomicBool::new(false)),
            })),
            worker: Some(worker),
        };
        drop(presenter);
        release.send(()).unwrap(); // Impossible until drop returns if join blocked.
    }

    #[test]
    fn phase_and_persistent_tty_fallback_goldens() {
        assert_eq!(
            phase_line(ProgressPhase::Sources),
            "[sources] started (live-only)"
        );
        let bar = ProgressBar::hidden();
        let mut output = Vec::new();
        persistent_line(Some(&bar), &mut output, &backlog_warning(None));
        persistent_line(Some(&bar), &mut output, &state_warning(None));
        bar.finish_and_clear();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            "[progress] unavailable (presentation backlog); use aiperf eval status DIR\n[progress] unavailable (journal state mismatch); use aiperf eval status DIR\n"
        );
    }

    #[test]
    fn quiet_and_none_have_no_observer_or_thread() {
        for (mode, quiet) in [(ProgressMode::None, false), (ProgressMode::Simple, true)] {
            let presenter = EvalProgressPresenter::new(mode, quiet).unwrap();
            assert!(presenter.observer().is_none());
            assert!(presenter.worker.is_none());
        }
    }

    #[test]
    fn full_queue_disables_presentation_without_blocking() {
        let (sender, _receiver) = mpsc::sync_channel(1);
        let observer = Observer {
            sender,
            unavailable: Arc::new(AtomicBool::new(false)),
        };
        observer.send(Message::Phase(ProgressPhase::Sources));
        observer.send(Message::Phase(ProgressPhase::Images));
        assert!(observer.unavailable.load(Ordering::Acquire));
    }

    #[tokio::test(start_paused = true)]
    async fn sources_progress_lines_are_throttled_until_complete() {
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        let mut renderer = Renderer::new(false, now);
        assert_eq!(
            renderer.step(
                Some(Message::SourcesProgress {
                    completed: 0,
                    total: 100
                }),
                now,
                false
            ),
            vec![RenderLine::Live("[sources] 0/100 packages acquired".into())]
        );
        for completed in [1, 24] {
            assert!(
                renderer
                    .step(
                        Some(Message::SourcesProgress {
                            completed,
                            total: 100
                        }),
                        now,
                        false
                    )
                    .is_empty(),
                "completed={completed} must not render"
            );
        }
        assert_eq!(renderer.sources, Some((24, 100)));
        assert_eq!(
            renderer.step(
                Some(Message::SourcesProgress {
                    completed: 25,
                    total: 100
                }),
                now,
                false
            ),
            vec![RenderLine::Live(
                "[sources] 25/100 packages acquired".into()
            )]
        );
        assert!(
            renderer
                .step(
                    Some(Message::SourcesProgress {
                        completed: 99,
                        total: 100
                    }),
                    now,
                    false
                )
                .is_empty()
        );
        assert_eq!(renderer.sources, Some((99, 100)));
        assert_eq!(
            renderer.step(
                Some(Message::SourcesProgress {
                    completed: 100,
                    total: 100
                }),
                now,
                false
            ),
            vec![RenderLine::Live(
                "[sources] 100/100 packages acquired".into()
            )]
        );
    }

    #[test]
    fn sources_observer_forwards_into_the_presentation_queue() {
        let (sender, receiver) = mpsc::sync_channel(4);
        let sources = SourcesObserver {
            observer: Arc::new(Observer {
                sender,
                unavailable: Arc::new(AtomicBool::new(false)),
            }),
        };
        aiperf_eval::source::AcquisitionProgress::progressed(&sources, 7, 731);
        let Message::SourcesProgress { completed, total } = receiver.recv().unwrap() else {
            panic!("expected sources progress");
        };
        assert_eq!((completed, total), (7, 731));
    }
}

#[cfg(test)]
mod resumed_retry_tests {
    use super::*;
    use aiperf_core::model::agent::stop::AgentStopReason;
    use aiperf_core::model::agent::stop::InfrastructureCause;
    use aiperf_eval::model::report::classification::TrialClassification;
    use aiperf_eval::model::wire::journal::JOURNAL_SCHEMA;
    use aiperf_eval::model::wire::retry::RetryCause;
    use aiperf_eval::model::wire::trial::identity::RunRelativePath;

    /// A resumed pass replays an interrupted verify-only retry start, then
    /// durably appends the start that supersedes it.
    #[tokio::test(start_paused = true)]
    async fn presenter_survives_a_resumed_retry_start() {
        let trial = RepetitionKey {
            endpoint_profile_id: "p".into(),
            task_id: "t".into(),
            repetition_index: 0,
        };
        let key = TrialKey {
            repetition: trial.clone(),
            trial_index: 0,
        };
        let events = vec![
            EvalJournalEvent::Opened {
                schema: JOURNAL_SCHEMA.into(),
                generation: 0,
                plan_digest: "d".repeat(64),
                comparability_key: "c".repeat(64),
                aiperf: "probe".into(),
            },
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::TrialFinished {
                key: key.clone(),
                classification: TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::ContainerLost,
                    trials: 1,
                },
                reward: None,
                record: RunRelativePath::new("trials/p/t/verification.json").unwrap(),
                trajectory_sha256: None,
                stop: Some(AgentStopReason::Submitted),
                frozen_patch: true,
                session_retire_errors: 0,
            },
            EvalJournalEvent::TrialRetry {
                key: key.clone(),
                cause: RetryCause::Infrastructure {
                    cause: InfrastructureCause::ContainerLost,
                },
                verify_only: true,
            },
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: true,
            },
        ];
        let records: Vec<_> = events
            .into_iter()
            .enumerate()
            .map(|(seq, event)| EvalJournalRecord {
                seq: seq as u64,
                at_ns: 0,
                event,
            })
            .collect();
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        let mut renderer = Renderer::new(false, now);
        let _ = renderer.step(Some(replay_seed(&[trial], 1, &[], &records)), now, false);
        let appended = renderer.step(
            Some(Message::Journal {
                seq: records.len() as u64,
                event: Box::new(EvalJournalEvent::TrialStarted {
                    key,
                    verify_only: true,
                }),
            }),
            now,
            false,
        );
        assert!(
            !appended.contains(&RenderLine::Persistent(state_warning(None))),
            "the presenter abandons a valid resumed journal: {appended:?}"
        );
    }
}
